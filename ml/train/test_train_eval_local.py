"""Local CPU dry-run unit tests for Stage 03 (ml/train/, ml/eval/, YAML configs, colab_runner.ipynb)."""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import chordacraft_core
import numpy as np
import pandas as pd
import torch
import yaml

from ml.eval.audit_gate import (
    compute_musical_stats,
    evaluate_harmonia_gate,
    measure_4bar_memorization,
    measure_chord_adherence,
    measure_density_spearman,
    measure_drum_fill_accuracy,
    measure_fim_continuity,
    measure_syntax_validity,
)
from ml.eval.markov_baseline import MarkovBaseline
from ml.eval.run_harmonia_eval import run_decoding_ablation
from ml.train.auto_launcher import build_launch_command
from ml.train.dataset import GrooveShardDataset, HarmoniaShardDataset
from ml.train.kaggle_dispatch import _read_stage_mode
from ml.train.model import build_model, count_parameters
from ml.train.run_harmonia_chained import main as chained_main
from ml.train.train import build_arg_parser, train_main


def _make_sample_harmonia_piece(key_root: int = 0, density: int = 2, n_bars: int = 8, notes_per_bar: int = 4) -> dict:
    bars = []
    for b in range(n_bars):
        notes = []
        for i in range(notes_per_bar):
            pos = min(44, i * 6)
            pitch = [48, 60, 64, 67][i % 4] + key_root
            notes.append({"pos": pos, "pitch": min(100, pitch), "velocity": 72, "duration_ticks": 12})
        bars.append({"chords": [{"pos": 0, "root": key_root % 12, "quality": "maj"}], "notes": notes})
    return {
        "header": {
            "task": "Continue",
            "key_root": key_root % 12,
            "key_is_minor": False,
            "density": density,
            "time_sig_str": "4/4",
            "tempo_bpm": 110,
        },
        "bars": bars,
        "fim_prefix_bars": [],
        "fim_suffix_bars": [],
    }


def _make_sample_groove_piece(fill_bar_idx: int = 3) -> dict:
    bars = []
    for b in range(4):
        bars.append(
            {
                "is_fill": b == fill_bar_idx,
                "hits": [
                    {"pos": 0, "gm_pitch": 36, "velocity": 100},
                    {"pos": 24, "gm_pitch": 38, "velocity": 84},
                    {"pos": 48, "gm_pitch": 42, "velocity": 68},
                ],
            }
        )
    return {
        "header": {
            "style_idx": 1,
            "tempo_bpm": 104,
            "time_sig_str": "4/4",
            "is_fill_mode": False,
            "bars_count": 4,
        },
        "bars": bars,
    }


def _build_synthetic_shards(shards_dir: Path) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    train_hashes: set[int] = set()

    for split, count in (("train", 16), ("val", 4), ("test", 4)):
        offset = 0
        with open(shards_dir / f"harmonia_{split}.bin", "wb") as fh:
            for i in range(count):
                piece = _make_sample_harmonia_piece(key_root=i % 12, density=(i % 4) + 1, n_bars=8)
                toks = chordacraft_core.encode_harmonia_json(json.dumps(piece))
                arr = np.asarray(toks, dtype="<u2")
                fh.write(arr.tobytes())
                if split == "train":
                    train_hashes.update(chordacraft_core.compute_4bar_ngram_hashes(toks))
                rows.append(
                    {
                        "split": split,
                        "path": f"data/0/{split}_{i}.json",
                        "group_key": f"g_{split}_{i}",
                        "offset": offset,
                        "length": len(toks),
                        "num_bars": 8,
                        "total_notes": 32,
                        "notes_per_bar": 4.0 + (i % 4) * 3.0,
                        "density": (i % 4) + 1,
                        "time_sig": "4/4",
                        "tempo_bpm": 110,
                        "key_root": i % 12,
                        "key_is_minor": False,
                        "xml_key_agreed": (i % 2 == 0),
                        "is_rated_dedup": (i < 4),
                        "sampling_weight": 2.5 if i < 4 else 0.75,
                    }
                )
                offset += len(toks)

    pd.DataFrame(rows).to_parquet(shards_dir / "index.parquet", index=False)
    (shards_dir / "train_4bar_hashes.bin").write_bytes(
        np.asarray(sorted(train_hashes), dtype="<u8").tobytes()
    )

    for split, count in (("train", 8), ("val", 2), ("test", 2)):
        with open(shards_dir / f"groove_{split}.bin", "wb") as fh:
            for i in range(count):
                g_toks = chordacraft_core.encode_groove_json(json.dumps(_make_sample_groove_piece(fill_bar_idx=3)))
                fh.write(np.asarray(g_toks, dtype="<u2").tobytes())


def test_models_and_configs() -> None:
    hm = build_model("harmonia")
    gm = build_model("groove")
    h_params = count_parameters(hm)
    g_params = count_parameters(gm)
    assert 24_000_000 <= h_params <= 27_500_000, f"Unexpected Harmonia params: {h_params}"
    assert 3_000_000 <= g_params <= 3_800_000, f"Unexpected Groove params: {g_params}"
    assert hm.config.vocab_size == 383 and gm.config.vocab_size == 196
    assert hm.config.tie_word_embeddings is True and gm.config.tie_word_embeddings is True
    assert hm.config._attn_implementation == "sdpa"
    print(f"[test] Harmonia params={h_params:,} | Groove params={g_params:,}")

    cfg_dir = Path("ml/train/configs")
    for name in ("harmonia_s1.yaml", "harmonia_s2_fim.yaml", "harmonia_s3_polish.yaml", "groove.yaml"):
        data = yaml.safe_load((cfg_dir / name).read_text(encoding="utf-8"))
        assert "model" in data and "lr" in data

    # Verify auto_launcher effective batch = 64 on Kaggle T4x2 vs Colab T4
    cmd_k, meta_k = build_launch_command(cfg_dir / "harmonia_s1.yaml", gpu_count=2)
    cmd_c, meta_c = build_launch_command(cfg_dir / "harmonia_s1.yaml", gpu_count=1)
    assert meta_k["effective_batch"] == 64 and meta_k["grad_accum"] == 2 and meta_k["max_wall_minutes"] == 675
    assert meta_c["effective_batch"] == 64 and meta_c["grad_accum"] == 4 and meta_c["max_wall_minutes"] == 210
    assert "torch.distributed.run" in cmd_k and "--nproc_per_node=2" in cmd_k
    _, meta_g = build_launch_command(cfg_dir / "groove.yaml", gpu_count=1)
    assert meta_g["effective_batch"] == 64 and meta_g["per_device_batch"] == 32 and meta_g["grad_accum"] == 2
    print("[test] Models, 4 YAMLs, and auto_launcher DDP/Colab checks OK")


def test_datasets_training_sanity_and_eval() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        shards_dir = tmp_dir / "shards"
        _build_synthetic_shards(shards_dir)

        # Dataset checks: CONT, FIM, polish_top20, Groove jitter
        h_ds_fim = HarmoniaShardDataset(shards_dir, split="train", seq_len=256, fim_prob=1.0, augment=True)
        item_fim = h_ds_fim[0]
        assert item_fim["input_ids"].shape == (256,)
        assert int(item_fim["input_ids"][1]) == chordacraft_core.harmonia_token_to_id("TASK_FIM")

        h_ds_s3 = HarmoniaShardDataset(shards_dir, split="train", seq_len=256, subset_mode="polish_top20")
        assert len(h_ds_s3) < 16 and len(h_ds_s3) >= 4

        g_ds = GrooveShardDataset(shards_dir, split="train", seq_len=128, velocity_jitter_pct=0.08, augment=True)
        g_item = g_ds[0]
        assert g_item["input_ids"].shape == (128,)

        # Local CPU dry-run: 2-step training loop + TensorBoard + metrics.jsonl + audit_report.json
        train_out = tmp_dir / "train_out"
        args = build_arg_parser().parse_args(
            [
                "--config", "ml/train/configs/harmonia_s1.yaml",
                "--shards_dir", str(shards_dir),
                "--out_dir", str(train_out),
                "--model_override", "tiny_harmonia",
                "--seq_len_override", "128",
                "--per_device_batch", "2",
                "--grad_accum", "2",
                "--max_steps", "2",
                "--num_workers", "0",
                "--no_hf_push",
                "--skip_audio_audit",
            ]
        )
        assert train_main(args) == 0
        assert (train_out / "latest_ckpt" / "model.safetensors").exists()
        assert (train_out / "metrics.jsonl").exists()
        assert (train_out / "audit_report.json").exists()
        assert any((train_out / "runs").iterdir())

        # Local CPU dry-run: Sanity Check (1-batch overfit + Save/Wipe/Resume equivalence)
        sanity_out = tmp_dir / "sanity_out"
        s_args = build_arg_parser().parse_args(
            [
                "--config", "ml/train/configs/harmonia_s1.yaml",
                "--shards_dir", str(shards_dir),
                "--out_dir", str(sanity_out),
                "--model_override", "tiny_harmonia",
                "--seq_len_override", "64",
                "--per_device_batch", "2",
                "--sanity_check",
                "--sanity_max_steps", "180",
                "--no_hf_push",
            ]
        )
        assert train_main(s_args) == 0
        s_rep = json.loads((sanity_out / "sanity_report.json").read_text(encoding="utf-8"))
        assert s_rep["sanity_passed"] is True, s_rep
        assert s_rep["overfit_1batch"]["final_loss"] < 0.05
        assert s_rep["save_wipe_resume"]["max_abs_diff"] < 1e-4

        # Eval checks: Markov baseline + locked audit_gate.py
        mk = MarkovBaseline(vocab_size=383, order=4)
        train_arr = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
        val_arr = np.memmap(shards_dir / "harmonia_val.bin", dtype="<u2", mode="r")
        mk.fit(train_arr)
        _, mk_ppl = mk.eval_nll_ppl(val_arr)
        assert mk_ppl > 1.0

        # Synthetic sequences for Bab 7.1 metrics (each bar has full C-E-G triad >= 3 notes)
        seqs_by_d = [
            chordacraft_core.encode_harmonia_json(
                json.dumps(_make_sample_harmonia_piece(key_root=0, density=d, n_bars=4, notes_per_bar=d * 3))
            )
            for d in (1, 2, 3, 4)
        ]
        assert measure_syntax_validity(seqs_by_d, "harmonia") == 100.0
        assert measure_chord_adherence(seqs_by_d) >= 85.0
        assert measure_density_spearman([1, 2, 3, 4], seqs_by_d) >= 0.99
        # Novel piece (key_root=0, 7 notes/bar) shouldn't match train 4-bar hashes,
        # while matching C-major pitch-class distribution better than off-key markov_dummy
        novel = chordacraft_core.encode_harmonia_json(
            json.dumps(_make_sample_harmonia_piece(key_root=0, density=3, n_bars=5, notes_per_bar=7))
        )
        markov_dummy = chordacraft_core.encode_harmonia_json(
            json.dumps(_make_sample_harmonia_piece(key_root=11, density=3, n_bars=5, notes_per_bar=5))
        )
        assert measure_4bar_memorization([novel], shards_dir / "train_4bar_hashes.bin") == 0.0

        g_seq = chordacraft_core.encode_groove_json(json.dumps(_make_sample_groove_piece(fill_bar_idx=3)))
        assert measure_drum_fill_accuracy([g_seq], [3]) == 100.0
        assert measure_fim_continuity([_make_sample_harmonia_piece()], [_make_sample_harmonia_piece()])["jump_ratio"] == 1.0

        gate_rep = evaluate_harmonia_gate(
            operation="O3_local_test",
            git_commit="test",
            platform="local_cpu",
            gpu_count=0,
            compute_used_minutes=0.1,
            tokens_seen=1000,
            avg_tokens_per_sec=500.0,
            peak_vram_gb_per_gpu=0.0,
            val_ppl=2.5,
            markov_val_ppl=max(5.0, mk_ppl),
            generated_unconstrained=[novel],
            generated_forced_chords=seqs_by_d,
            density_requests=[1, 2, 3, 4],
            density_outputs=seqs_by_d,
            test_reference_sequences=seqs_by_d,
            markov_sequences=[markov_dummy],
            train_4bar_hashes_bin=shards_dir / "train_4bar_hashes.bin",
        )
        assert gate_rep["gate_passed"] is True, gate_rep
        print(f"[test] Dry-run training, sanity (resume_diff={s_rep['save_wipe_resume']['max_abs_diff']:.2e}), & audit_gate OK")


def test_colab_notebook_syntax() -> None:
    nb_path = Path("notebooks/colab_runner.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 5
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src, filename=f"colab_runner_cell_{idx}.py")
    print(f"[test] notebooks/colab_runner.ipynb valid nbformat-v4 ({len(nb['cells'])} cells)")


def test_chained_harmonia_pipeline_local() -> None:
    assert _read_stage_mode(None) in ("04_harmonia_chained", "04_5_harmonia_reeval")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        shards_dir = root / "shards"
        _build_synthetic_shards(shards_dir)

        # 1. Verify train sequence packing > single piece vs val unpacked
        ds_pack = HarmoniaShardDataset(shards_dir, split="train", seq_len=512, fim_prob=0.3, augment=False, pack_sequences=True)
        ds_nopack = HarmoniaShardDataset(shards_dir, split="train", seq_len=512, fim_prob=0.3, augment=False, pack_sequences=False)
        ds_val = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=True)
        assert int(ds_pack[0]["attention_mask"].sum()) > int(ds_nopack[0]["attention_mask"].sum())
        assert ds_val.pack_sequences is False

        # 2. Full chained S1 -> S2 -> S3 -> Eval on tiny_harmonia CPU
        work_dir = root / "chained_work"
        rc = chained_main([
            "--shards_dir", str(shards_dir),
            "--work_dir", str(work_dir),
            "--stages", "s1,s2,s3,eval",
            "--model_override", "tiny_harmonia",
            "--seq_len_override", "128",
            "--max_steps_override", "3",
            "--no_hf_push",
        ])
        assert rc == 0
        state_path = work_dir / "harmonia_pipeline_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for k in ("s1", "s2", "s3", "eval"):
            assert state["stages"][k]["status"] == "done", state
        assert (work_dir / "s1_snapshots_3.zip").exists()
        assert (work_dir / "s2_snapshots_3.zip").exists()
        assert (work_dir / "harmonia_samples_10.zip").exists()
        final_rep = json.loads((work_dir / "audit_report.json").read_text(encoding="utf-8"))
        assert final_rep["audio_render"]["requested"] >= 4
        assert final_rep["operation"] == "O4D_harmonia_final_gate"

        # 3. Idempotent re-run skips all done stages cleanly
        rc2 = chained_main([
            "--shards_dir", str(shards_dir),
            "--work_dir", str(work_dir),
            "--stages", "s1,s2,s3,eval",
            "--model_override", "tiny_harmonia",
            "--seq_len_override", "128",
            "--max_steps_override", "3",
            "--no_hf_push",
        ])
        assert rc2 == 0

        # 4. Simulated wall-clock pause mid-S2 resumes full-state to step 5 and runs S3 + Eval
        state["stages"]["s2"]["status"] = "wall_clock_clean_exit"
        state["stages"]["s3"] = {"status": "pending"}
        state["stages"]["eval"] = {"status": "pending"}
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        rc3 = chained_main([
            "--shards_dir", str(shards_dir),
            "--work_dir", str(work_dir),
            "--stages", "s1,s2,s3,eval",
            "--model_override", "tiny_harmonia",
            "--seq_len_override", "128",
            "--max_steps_override", "5",
            "--no_hf_push",
        ])
        assert rc3 == 0
        state_resumed = json.loads(state_path.read_text(encoding="utf-8"))
        assert state_resumed["stages"]["s2"]["status"] == "done"
        assert state_resumed["stages"]["s2"]["step"] == 5
        assert state_resumed["stages"]["s3"]["status"] == "done"
        assert state_resumed["stages"]["eval"]["status"] == "done"
        print("[test] Chained Harmonia S1->S2->S3->Eval + Packing + Auto-Resume OK")


def test_stage04_5_ablation_local() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        shards_dir = root / "shards"
        _build_synthetic_shards(shards_dir)
        s_args = build_arg_parser().parse_args([
            "--config", "ml/train/configs/harmonia_s3_polish.yaml",
            "--shards_dir", str(shards_dir),
            "--out_dir", str(root / "tiny_train"),
            "--model_override", "tiny_harmonia",
            "--seq_len_override", "128",
            "--per_device_batch", "4",
            "--grad_accum", "1",
            "--max_steps", "3",
            "--num_workers", "0",
            "--skip_audio_audit",
            "--no_hf_push",
        ])
        assert train_main(s_args) == 0

        # Verify PyGrammarSampler + Humanizer MIDI directly
        c_maj_id = chordacraft_core.harmonia_token_to_id("Chord_C:maj")
        gs = chordacraft_core.PyGrammarSampler(
            target_bars=2,
            is_fim=False,
            chord_plan=[(0, 0, c_maj_id), (1, 0, c_maj_id)],
            chord_guidance_lambda=1.8,
            temperature=0.75,
            top_p=0.90,
            repetition_penalty=1.12,
            seed=42,
        )
        seq = [1, 4, 10, 35, 38, 52]
        gs.feed_prefix(seq)
        for _ in range(80):
            if gs.is_finished():
                break
            seq.append(int(gs.step([0.0] * 383)))
        h_bytes = bytes(chordacraft_core.harmonia_tokens_to_humanized_midi_bytes(seq, seed=1008, max_jitter_ms=8.0))
        assert h_bytes.startswith(b"MThd")

        # Run full Mode A vs Mode B ablation on tiny_harmonia CPU
        abl_dir = root / "ablation_out"
        rep = run_decoding_ablation(
            shards_dir=shards_dir,
            ckpt_dir=root / "tiny_train/latest_ckpt",
            out_dir=abl_dir,
            hf_repo=None,
            model_override="tiny_harmonia",
            no_hf_push=True,
            n_unconstrained=4,
            n_forced=4,
            per_density=2,
            n_audio=2,
        )
        assert (abl_dir / "harmonia_ablation_decoding.json").exists()
        assert (abl_dir / "ablation_samples_mode_b/sample_08_fixed_modeB.mid").exists()
        assert rep["mode_b_constrained"]["metrics"]["syntax_validity_pct"] == 100.0
        print("[test] Stage 04.5 Mode A vs Mode B ablation + PyGrammarSampler + sample_08_fixed_modeB OK")


def test_stage05_onnx_export_and_parity_local() -> None:
    from safetensors.torch import save_model
    from ml.export.export_onnx import export_model_suite, load_trained_llama
    from ml.export.verify_onnx_parity import _make_ort_session, measure_prefill_and_kv_parity

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ckpt_dir = Path(tmp) / "tiny_ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(2026)
        init_model = load_trained_llama("tiny_harmonia", ckpt_dir=None)
        save_model(init_model, str(ckpt_dir / "model.safetensors"))

        out_dir = Path(tmp) / "onnx_out"
        suite = export_model_suite("tiny_harmonia", ckpt_dir, out_dir, exclude_lm_head_int8=True)
        assert not list(out_dir.glob("*.data")), "No external .onnx.data allowed"
        pt_model = load_trained_llama("tiny_harmonia", ckpt_dir=ckpt_dir)
        dummy_seqs = [[1, 4, 10, 35, 38, 52, 381, 60] * 6]

        for key in ("fp32", "fp16", "int8"):
            fpath = out_dir / suite["variants"][key]["filename"]
            assert fpath.exists() and fpath.stat().st_size > 10_000
            sess = _make_ort_session(fpath, intra_threads=2)
            par = measure_prefill_and_kv_parity(
                pt_model,
                sess,
                dummy_seqs,
                num_layers=2,
                num_kv_heads=2,
                head_dim=32,
                prefill_len=16,
                decode_steps=8,
            )
            if key == "fp32":
                assert par["overall_max_abs_logit_diff"] < 1e-4, par
                assert par["overall_top1_agreement_pct"] == 100.0, par
            elif key == "fp16":
                assert par["overall_top1_agreement_pct"] >= 99.0, par
        print("[test] Stage 05 single-file KV-cache ONNX export (FP32/FP16/INT8) & ORT parity OK")


if __name__ == "__main__":
    test_models_and_configs()
    test_datasets_training_sanity_and_eval()
    test_chained_harmonia_pipeline_local()
    test_stage04_5_ablation_local()
    test_stage05_onnx_export_and_parity_local()
    test_colab_notebook_syntax()
    print("STAGE03_LOCAL_DRY_RUN_ALL_PASSED")
