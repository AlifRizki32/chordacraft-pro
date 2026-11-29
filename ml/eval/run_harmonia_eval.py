"""Stage 04B/C/D Snapshot Renderer & Full Locked Harmonia Quality Gate Evaluator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_model
from torch.utils.data import DataLoader

from ml.eval.audit_gate import (
    evaluate_harmonia_gate,
    measure_fim_continuity,
)
from ml.eval.markov_baseline import MarkovBaseline
from ml.eval.render_wav import find_soundfont, render_midi_to_wav
from ml.train.dataset import HarmoniaShardDataset
from ml.train.model import build_model, load_vocab_meta
from ml.train.train import evaluate_validation, get_git_commit


@torch.no_grad()
def fast_harmonia_sample(
    model: torch.nn.Module,
    prompt_tokens: list[int],
    device: torch.device,
    max_new_tokens: int = 256,
    temperature: float = 0.90,
    top_p: float = 0.92,
    stop_tokens: tuple[int, ...] = (2, 9),
    min_tokens_before_stop: int = 0,
    ban_tokens: tuple[int, ...] = (0,),
) -> list[int]:
    """FP16-accelerated autoregressive top-p sampler returning full token sequence."""
    was_training = model.training
    model.eval()
    seq = list(prompt_tokens)
    max_ctx = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)
    use_amp = device.type == "cuda"

    for step_idx in range(max_new_tokens):
        ctx = seq[-max_ctx:]
        inp = torch.tensor([ctx], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, -1, :].float()
        for b in ban_tokens:
            logits[b] = float("-inf")
        if step_idx < min_tokens_before_stop:
            for st in stop_tokens:
                logits[st] = float("-inf")

        logits = logits / max(1e-4, temperature)
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cdf > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        next_pos = torch.multinomial(sorted_probs, num_samples=1)
        next_tok = int(sorted_idx[next_pos].item())
        seq.append(next_tok)
        if next_tok in stop_tokens:
            break

    if was_training:
        model.train()
    return seq


def _collect_harmonia_test_sequences(shards_dir: Path, limit: int = 80) -> list[list[int]]:
    bin_path = shards_dir / "harmonia_test.bin"
    if not bin_path.exists():
        bin_path = shards_dir / "harmonia_val.bin"
    arr = np.memmap(bin_path, dtype="<u2", mode="r")
    raw = np.asarray(arr)
    bos_positions = np.flatnonzero(raw == 1)
    seqs: list[list[int]] = []
    for i, start in enumerate(bos_positions):
        end = int(bos_positions[i + 1]) if i + 1 < len(bos_positions) else len(raw)
        s = raw[int(start) : min(end, int(start) + 512)].astype(np.int64).tolist()
        if len(s) >= 16:
            seqs.append(s)
        if len(seqs) >= limit:
            break
    del arr
    return seqs


def load_markov_baselines(
    shards_dir: Path,
    hf_repo: str | None,
    hf_token: str | None,
    cache_dir: Path,
) -> dict[str, Any]:
    """Loads baselines/markov_4gram_baselines.json from HF Hub, falling back to quick local fit."""
    local_json = cache_dir / "markov_4gram_baselines.json"
    if hf_repo and hf_token:
        try:
            dl = hf_hub_download(
                repo_id=hf_repo,
                filename="baselines/markov_4gram_baselines.json",
                repo_type="model",
                token=hf_token,
            )
            data = json.loads(Path(dl).read_text(encoding="utf-8"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            local_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data
        except Exception as exc:
            print(f"[eval] Could not fetch HF Markov baselines ({exc}); computing fallback", flush=True)

    meta = load_vocab_meta()
    h_vocab = len(meta["harmonia_tokens"])
    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    h_val = np.memmap(shards_dir / "harmonia_val.bin", dtype="<u2", mode="r")
    mk = MarkovBaseline(vocab_size=h_vocab, order=4).fit(h_train, max_tokens=1_000_000)
    val_nll, val_ppl = mk.eval_nll_ppl(h_val, max_tokens=200_000)
    del h_train, h_val
    return {"harmonia": {"val_nll": round(val_nll, 5), "val_ppl": round(val_ppl, 4)}}


def _load_harmonia_from_ckpt(ckpt_dir: Path, device: torch.device, model_override: str | None = None) -> torch.nn.Module:
    model = build_model(model_override or "harmonia").to(device)
    load_model(model, str(ckpt_dir / "model.safetensors"), strict=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    model.eval()
    return model


def _export_midi_and_optional_wav(
    sequences: list[list[int]],
    out_dir: Path,
    render_wav: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    mid_ok = 0
    wav_ok = 0
    fs_ok = bool(shutil.which("fluidsynth") and find_soundfont()) if render_wav else False

    for idx, seq in enumerate(sequences, start=1):
        stem = f"sample_{idx:02d}"
        mid_path = out_dir / f"{stem}.mid"
        wav_path = out_dir / f"{stem}.wav"
        rendered_wav = False
        try:
            midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_midi_bytes(seq))
            mid_path.write_bytes(midi_bytes)
            mid_ok += 1
            if fs_ok:
                try:
                    rendered_wav = render_midi_to_wav(mid_path, wav_path)
                    if rendered_wav:
                        wav_ok += 1
                except Exception:
                    rendered_wav = False
            manifest.append(
                {
                    "sample_id": stem,
                    "token_count": len(seq),
                    "decoded_ok": True,
                    "midi_file": mid_path.name,
                    "wav_file": wav_path.name if rendered_wav else None,
                }
            )
        except Exception as exc:
            manifest.append({"sample_id": stem, "token_count": len(seq), "decoded_ok": False, "error": str(exc)})

    (out_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "requested": len(sequences),
        "midi_valid": mid_ok,
        "wav_rendered": wav_ok,
        "fluidsynth_available": fs_ok,
        "out_dir": str(out_dir),
    }


def render_quick_midi_snapshots(
    ckpt_dir: Path,
    shards_dir: Path,
    out_dir: Path,
    device: torch.device,
    num_samples: int = 3,
    hf_repo: str | None = None,
    hf_subdir: str | None = None,
    hf_token: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Generates quick 3-sample MIDI (+ optional WAV) snapshots at end of S1/S2 & uploads to HF Hub."""
    model = _load_harmonia_from_ckpt(ckpt_dir, device, model_override=model_override)
    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=False)
    seqs: list[list[int]] = []
    for i in range(min(num_samples, len(val_ds))):
        raw = [t for t in val_ds[i]["input_ids"].tolist() if t != 0]
        prompt = raw[:24]
        gen = fast_harmonia_sample(model, prompt, device=device, max_new_tokens=160, stop_tokens=(2, 9))
        seqs.append(gen)

    info = _export_midi_and_optional_wav(seqs, out_dir, render_wav=True)
    if hf_repo and hf_subdir and hf_token:
        try:
            HfApi(token=hf_token).upload_folder(
                folder_path=str(out_dir),
                path_in_repo=hf_subdir,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Audit snapshots: {hf_subdir}",
            )
            info["hf_uploaded"] = hf_subdir
        except Exception as exc:
            info["hf_upload_warning"] = str(exc)
    return info


def generate_forced_chord_samples(
    model: torch.nn.Module,
    device: torch.device,
    num_samples: int = 20,
    max_bar_tokens: int = 44,
) -> list[list[int]]:
    """Generates 4-bar chord-conditioned Harmonia sequences for locked measure_chord_adherence()."""
    meta = load_vocab_meta()
    tokens = meta["harmonia_tokens"]
    tok = {t: i for i, t in enumerate(tokens)}
    bar_id = tok["Bar"]
    pos0_id = tok["Pos_0"]
    eos_id = tok["EOS"]
    pad_id = tok["PAD"]
    # Ban PAD, EOS/MASK/FIM tokens during interior bar sampling; only stop cleanly on next Bar
    ban = (pad_id, tok["BOS"], eos_id, tok["MASK"], tok["TASK_CONT"], tok["TASK_FIM"], tok["FIM_PRE"], tok["FIM_SUF"], tok["FIM_MID"], tok["EOM"])

    progressions = [
        ("Key_C:maj", ["Chord_C:maj", "Chord_G:maj", "Chord_A:min", "Chord_F:maj"]),
        ("Key_G:maj", ["Chord_G:maj", "Chord_D:maj", "Chord_E:min", "Chord_C:maj"]),
        ("Key_F:maj", ["Chord_F:maj", "Chord_C:maj", "Chord_D:min", "Chord_A#:maj"]),
        ("Key_A:min", ["Chord_A:min", "Chord_F:maj", "Chord_C:maj", "Chord_G:maj"]),
        ("Key_D:maj", ["Chord_D:maj", "Chord_A:maj", "Chord_B:min", "Chord_G:maj"]),
    ]

    tempo_tok = "Tempo_120" if "Tempo_120" in tok else next(t for t in tokens if t.startswith("Tempo_"))
    outputs: list[list[int]] = []
    for i in range(num_samples):
        key_tok, chords = progressions[i % len(progressions)]
        seq = [tok["BOS"], tok["TASK_CONT"], tok[key_tok], tok["Density_2"], tok["TimeSig_4/4"], tok[tempo_tok]]
        for ch_tok in chords:
            seq.extend([bar_id, pos0_id, tok[ch_tok]])
            sampled = fast_harmonia_sample(
                model,
                seq,
                device=device,
                max_new_tokens=max_bar_tokens,
                temperature=0.85,
                top_p=0.90,
                stop_tokens=(bar_id,),
                min_tokens_before_stop=12,
                ban_tokens=ban,
            )
            if sampled[-1] == bar_id:
                sampled = sampled[:-1]
            seq = sampled
        seq.append(eos_id)
        outputs.append(seq)
    return outputs


def generate_density_sweep_samples(
    model: torch.nn.Module,
    shards_dir: Path,
    device: torch.device,
    per_density: int = 6,
) -> tuple[list[int], list[list[int]]]:
    """Generates Density_1..4 sweep sequences for locked measure_density_spearman()."""
    meta = load_vocab_meta()
    tokens = meta["harmonia_tokens"]
    tok = {t: i for i, t in enumerate(tokens)}
    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=False)
    base_headers: list[list[int]] = []
    for i in range(min(per_density, len(val_ds))):
        raw = [t for t in val_ds[i]["input_ids"].tolist() if t != 0]
        base_headers.append(raw[:7])
    tempo_tok = "Tempo_120" if "Tempo_120" in tok else next(t for t in tokens if t.startswith("Tempo_"))
    while len(base_headers) < per_density:
        base_headers.append([tok["BOS"], tok["TASK_CONT"], tok["Key_C:maj"], tok["Density_2"], tok["TimeSig_4/4"], tok[tempo_tok], tok["Bar"]])

    requests: list[int] = []
    outputs: list[list[int]] = []
    for d in (1, 2, 3, 4):
        d_id = tok[f"Density_{d}"]
        for hdr in base_headers:
            prompt = list(hdr)
            prompt[1] = tok["TASK_CONT"]
            prompt[3] = d_id
            gen = fast_harmonia_sample(model, prompt, device=device, max_new_tokens=180, temperature=0.88, top_p=0.92)
            requests.append(d)
            outputs.append(gen)
    return requests, outputs


def evaluate_harmonia_final(
    *,
    shards_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    hf_repo: str | None = "Jamaludinnnnm/chordacraft-checkpoints",
    hf_subdir_fallback: str = "harmonia_s3_polish/best",
    hf_token: str | None = None,
    device: torch.device | None = None,
    total_compute_minutes: float = 0.0,
    total_tokens_seen: int = 0,
    avg_tokens_per_sec: float = 0.0,
    peak_vram_gb_per_gpu: float = 0.0,
    model_override: str | None = None,
    no_hf_push: bool = False,
) -> dict[str, Any]:
    """Runs full Bab 7.1 locked evaluation + 10-sample Harmonia audio/MIDI export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if ckpt_dir is None or not (ckpt_dir / "model.safetensors").exists():
        if not hf_repo:
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_dir} and no hf_repo provided")
        dl_root = out_dir / "pulled_eval_ckpt"
        dl_root.mkdir(parents=True, exist_ok=True)
        chosen_subdir = hf_subdir_fallback
        snapshot_download(
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=f"{chosen_subdir}/*",
            local_dir=str(dl_root),
            token=hf_token,
        )
        if not (dl_root / chosen_subdir / "model.safetensors").exists() and chosen_subdir.endswith("/best"):
            chosen_subdir = chosen_subdir[:-5] + "/latest"
            snapshot_download(
                repo_id=hf_repo,
                repo_type="model",
                allow_patterns=f"{chosen_subdir}/*",
                local_dir=str(dl_root),
                token=hf_token,
            )
        ckpt_dir = dl_root / chosen_subdir

    model = _load_harmonia_from_ckpt(ckpt_dir, device, model_override=model_override)
    seq_len = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)

    val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=seq_len, fim_prob=0.0, augment=False, pack_sequences=False)
    val_loader = DataLoader(val_ds, batch_size=8 if device.type == "cpu" else 16, shuffle=False, num_workers=0)
    val_loss, val_ppl = evaluate_validation(model, val_loader, device, use_amp=(device.type == "cuda"), max_batches=48)

    baselines = load_markov_baselines(shards_dir, hf_repo=hf_repo, hf_token=hf_token, cache_dir=out_dir)
    markov_val_ppl = float(baselines["harmonia"]["val_ppl"])

    # Unconstrained generation (30 sequences)
    unconstrained_seqs: list[list[int]] = []
    for i in range(min(30, max(10, len(val_ds)))):
        raw = [t for t in val_ds[i % len(val_ds)]["input_ids"].tolist() if t != 0]
        prompt = raw[:20]
        gen = fast_harmonia_sample(model, prompt, device=device, max_new_tokens=220, temperature=0.90, top_p=0.92)
        unconstrained_seqs.append(gen)

    # Forced chord progression adherence (20 4-bar sequences)
    forced_chord_seqs = generate_forced_chord_samples(model, device=device, num_samples=20)

    # Density Spearman sweep (Density_1..4)
    density_reqs, density_outs = generate_density_sweep_samples(model, shards_dir, device=device, per_density=6)

    # Markov sequences & Test reference sequences for KL divergence
    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    mk_sampler = MarkovBaseline(vocab_size=len(load_vocab_meta()["harmonia_tokens"]), order=4).fit(h_train, max_tokens=1_000_000)
    del h_train

    test_refs = _collect_harmonia_test_sequences(shards_dir, limit=80)
    markov_seqs: list[list[int]] = []
    for i in range(min(30, len(test_refs))):
        markov_seqs.append(mk_sampler.sample(test_refs[i][:16], max_new_tokens=180, eos_id=2, seed=100 + i))

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    platform_name = "kaggle_t4x2_ddp" if gpu_count >= 2 else ("kaggle_t4" if Path("/kaggle/working").exists() else "local_cpu")

    gate_report = evaluate_harmonia_gate(
        operation="O4D_harmonia_final_gate",
        git_commit=get_git_commit(),
        platform=platform_name,
        gpu_count=gpu_count,
        compute_used_minutes=total_compute_minutes,
        tokens_seen=total_tokens_seen,
        avg_tokens_per_sec=avg_tokens_per_sec,
        peak_vram_gb_per_gpu=peak_vram_gb_per_gpu,
        val_ppl=val_ppl,
        markov_val_ppl=markov_val_ppl,
        generated_unconstrained=unconstrained_seqs,
        generated_forced_chords=forced_chord_seqs,
        density_requests=density_reqs,
        density_outputs=density_outs,
        test_reference_sequences=test_refs,
        markov_sequences=markov_seqs,
        train_4bar_hashes_bin=shards_dir / "train_4bar_hashes.bin",
        audio_samples_glob="audit_out/harmonia_samples/*.mid",
    )

    # Bonus FIM continuity metric using FIM-prompted val slices
    fim_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=1.0, augment=False, pack_sequences=False)
    fim_pieces: list[dict[str, Any]] = []
    ref_pieces: list[dict[str, Any]] = []
    for i in range(min(10, len(fim_ds))):
        raw_fim = [t for t in fim_ds[i]["input_ids"].tolist() if t != 0]
        # Prompt up to FIM_MID token and sample middle infill
        if 8 in raw_fim:
            mid_idx = raw_fim.index(8) + 1
            fim_gen = fast_harmonia_sample(model, raw_fim[:mid_idx], device=device, max_new_tokens=140, stop_tokens=(9, 2))
            if fim_gen[-1] != 9:
                fim_gen.append(9)
            try:
                fim_pieces.append(json.loads(chordacraft_core.decode_harmonia_json(fim_gen)))
            except Exception:
                pass
        try:
            ref_pieces.append(json.loads(chordacraft_core.decode_harmonia_json(test_refs[i % len(test_refs)])))
        except Exception:
            pass
    gate_report["fim_continuity"] = measure_fim_continuity(fim_pieces, ref_pieces)
    gate_report["checkpoint_evaluated"] = str(ckpt_dir)

    # Render 10 Harmonia .mid (+ optional .wav if FluidSynth present)
    samples_dir = out_dir / "audit_out" / "harmonia_samples"
    audio_info = _export_midi_and_optional_wav(unconstrained_seqs[:10], samples_dir, render_wav=True)
    gate_report["audio_render"] = audio_info

    (out_dir / "audit_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")

    if not no_hf_push and hf_repo and hf_token:
        try:
            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(out_dir / "audit_report.json"),
                path_in_repo="harmonia_s3_polish/eval/audit_report.json",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04D: upload final locked Harmonia audit_report.json",
            )
            api.upload_folder(
                folder_path=str(samples_dir),
                path_in_repo="harmonia_s3_polish/eval/harmonia_samples",
                repo_id=hf_repo,
                repo_type="model",
                commit_message="Stage 04D: upload 10 Harmonia audit samples",
            )
        except Exception as exc:
            print(f"[eval] Non-fatal HF upload warning: {exc}", flush=True)

    return gate_report


def main() -> int:
    p = argparse.ArgumentParser(description="Harmonia Stage 04 Final Locked Quality Gate Evaluator")
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--hf_checkpoint_repo", type=str, default="Jamaludinnnnm/chordacraft-checkpoints")
    p.add_argument("--hf_subdir", type=str, default="harmonia_s3_polish/best")
    p.add_argument("--model_override", type=str, default=None)
    p.add_argument("--no_hf_push", action="store_true")
    args = p.parse_args()

    hf_token = None if args.no_hf_push else (os.environ.get("HF_TOKEN", "").strip() or None)
    rep = evaluate_harmonia_final(
        shards_dir=Path(args.shards_dir),
        ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
        out_dir=Path(args.out_dir),
        hf_repo=args.hf_checkpoint_repo if not args.no_hf_push else None,
        hf_subdir_fallback=args.hf_subdir,
        hf_token=hf_token,
        model_override=args.model_override,
        no_hf_push=args.no_hf_push,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
