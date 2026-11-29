"""Stage 04A Orchestrator Helpers: Markov 4-gram Baselines (Harmonia + Groove) & Locked Groove Audit Gate."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
import torch
from huggingface_hub import HfApi
from safetensors.torch import load_model
from torch.utils.data import DataLoader

from ml.eval.audit_gate import (
    THRESHOLDS,
    measure_drum_fill_accuracy,
    measure_syntax_validity,
)
from ml.eval.markov_baseline import MarkovBaseline
from ml.eval.render_wav import autoregressive_sample, render_eval_samples
from ml.train.dataset import GrooveShardDataset
from ml.train.model import build_model, load_vocab_meta
from ml.train.train import evaluate_validation, get_git_commit


def compute_markov_baselines(
    shards_dir: Path,
    out_dir: Path,
    hf_repo: str | None = None,
    hf_token: str | None = None,
    harmonia_max_train_tokens: int = 8_000_000,
    harmonia_max_eval_tokens: int = 500_000,
) -> dict[str, Any]:
    """Fits 4-gram Markov baselines on Harmonia & Groove shards and uploads to HF baselines/."""
    t0 = time.perf_counter()
    meta = load_vocab_meta()
    h_vocab = len(meta["harmonia_tokens"])
    g_vocab = len(meta["groove_tokens"])

    # 1. Harmonia 4-gram Markov
    h_train = np.memmap(shards_dir / "harmonia_train.bin", dtype="<u2", mode="r")
    h_val = np.memmap(shards_dir / "harmonia_val.bin", dtype="<u2", mode="r")
    h_test = np.memmap(shards_dir / "harmonia_test.bin", dtype="<u2", mode="r")

    mk_h = MarkovBaseline(vocab_size=h_vocab, order=4)
    mk_h.fit(h_train, max_tokens=harmonia_max_train_tokens)
    h_val_nll, h_val_ppl = mk_h.eval_nll_ppl(h_val, max_tokens=harmonia_max_eval_tokens)
    h_test_nll, h_test_ppl = mk_h.eval_nll_ppl(h_test, max_tokens=harmonia_max_eval_tokens)
    del h_train, h_val, h_test

    # 2. Groove 4-gram Markov (full train/val/test since Groove is ~1M tokens total)
    g_train = np.memmap(shards_dir / "groove_train.bin", dtype="<u2", mode="r")
    g_val = np.memmap(shards_dir / "groove_val.bin", dtype="<u2", mode="r")
    g_test = np.memmap(shards_dir / "groove_test.bin", dtype="<u2", mode="r")

    mk_g = MarkovBaseline(vocab_size=g_vocab, order=4)
    mk_g.fit(g_train, max_tokens=len(g_train))
    g_val_nll, g_val_ppl = mk_g.eval_nll_ppl(g_val, max_tokens=len(g_val))
    g_test_nll, g_test_ppl = mk_g.eval_nll_ppl(g_test, max_tokens=len(g_test))
    del g_train, g_val, g_test

    baselines = {
        "schema_version": "1.0.0",
        "git_commit": get_git_commit(),
        "order": 4,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "harmonia": {
            "vocab_size": h_vocab,
            "train_tokens_used": harmonia_max_train_tokens,
            "val_nll": round(h_val_nll, 5),
            "val_ppl": round(h_val_ppl, 4),
            "test_nll": round(h_test_nll, 5),
            "test_ppl": round(h_test_ppl, 4),
            "unique_contexts": len(mk_h.counts),
        },
        "groove": {
            "vocab_size": g_vocab,
            "val_nll": round(g_val_nll, 5),
            "val_ppl": round(g_val_ppl, 4),
            "test_nll": round(g_test_nll, 5),
            "test_ppl": round(g_test_ppl, 4),
            "unique_contexts": len(mk_g.counts),
        },
    }

    baselines_dir = out_dir / "baselines"
    baselines_dir.mkdir(parents=True, exist_ok=True)
    out_file = baselines_dir / "markov_4gram_baselines.json"
    out_file.write_text(json.dumps(baselines, indent=2), encoding="utf-8")

    if hf_repo and hf_token:
        api = HfApi(token=hf_token)
        api.upload_file(
            path_or_fileobj=str(out_file),
            path_in_repo="baselines/markov_4gram_baselines.json",
            repo_id=hf_repo,
            repo_type="model",
            commit_message="Stage 04A: upload Harmonia & Groove 4-gram Markov baselines",
        )
    return baselines


def _build_groove_fill_prompts(
    shards_dir: Path,
    num_prompts: int = 30,
) -> tuple[list[list[int]], list[int]]:
    """Builds Groove prompts ending at Bar_FILL on bar index 3 (or last available bar) to test fill accuracy."""
    meta = load_vocab_meta()
    g_tokens = meta["groove_tokens"]
    bos_id = g_tokens.index("BOS")
    bar_id = g_tokens.index("Bar")
    bar_fill_id = g_tokens.index("Bar_FILL")

    val_mem = np.memmap(shards_dir / "groove_val.bin", dtype="<u2", mode="r")
    arr = np.asarray(val_mem)
    bos_pos = np.flatnonzero(arr == bos_id)

    prompts: list[list[int]] = []
    targets: list[int] = []
    for i, start in enumerate(bos_pos):
        end = int(bos_pos[i + 1]) if i + 1 < len(bos_pos) else len(arr)
        seq = arr[int(start) : end].astype(np.int64).tolist()
        bar_positions = [idx for idx, t in enumerate(seq) if t in (bar_id, bar_fill_id)]
        if len(bar_positions) < 4:
            continue
        # Keep header + first 3 bars (indices 0,1,2), then force Bar_FILL for bar index 3
        prefix = seq[: bar_positions[3]] + [bar_fill_id]
        prompts.append(prefix)
        targets.append(3)
        if len(prompts) >= num_prompts:
            break
    del val_mem

    # Fallback if val split has few >=4-bar pieces
    if not prompts:
        prompts = [[bos_id, g_tokens.index("TimeSig_4_4"), g_tokens.index("Tempo_120"), bar_id, 4, 11, 6, bar_fill_id]]
        targets = [1]
    return prompts, targets


def evaluate_stage04a_groove(
    shards_dir: Path,
    train_out_dir: Path,
    baselines: dict[str, Any],
    device: torch.device,
    num_syntax_samples: int = 30,
    num_fill_samples: int = 30,
    num_wav_samples: int = 10,
) -> dict[str, Any]:
    """Runs locked Bab 7.1 Groove quality gate + renders 10 FluidSynth Groove WAVs."""
    ckpt_dir = train_out_dir / "best_ckpt"
    if not (ckpt_dir / "model.safetensors").exists():
        ckpt_dir = train_out_dir / "latest_ckpt"

    model = build_model("groove").to(device)
    load_model(model, str(ckpt_dir / "model.safetensors"), strict=True)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    model.eval()

    # Exact validation loss/PPL on groove_val.bin
    val_ds = GrooveShardDataset(shards_dir, split="val", seq_len=1024, velocity_jitter_pct=0.0, augment=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    val_loss, val_ppl = evaluate_validation(model, val_loader, device, use_amp=(device.type == "cuda"), max_batches=100)

    # Generate unconstrained samples for syntax validity >= 98%
    meta = load_vocab_meta()
    g_tokens = meta["groove_tokens"]
    eos_id = g_tokens.index("EOS")

    unconstrained_seqs: list[list[int]] = []
    for i in range(min(num_syntax_samples, len(val_ds))):
        raw = val_ds[i]["input_ids"].tolist()
        valid_raw = [t for t in raw if t != 0]
        prompt = valid_raw[:16]
        gen = autoregressive_sample(
            model,
            prompt,
            device=device,
            max_new_tokens=192,
            temperature=0.90,
            top_p=0.92,
            eos_id=eos_id,
            eom_id=eos_id,
        )
        unconstrained_seqs.append(gen)

    syntax_pct = measure_syntax_validity(unconstrained_seqs, model_type="groove")

    # Generate Bar_FILL samples for Drum Fill Accuracy >= 90%
    fill_prompts, fill_targets = _build_groove_fill_prompts(shards_dir, num_prompts=num_fill_samples)
    fill_seqs: list[list[int]] = []
    for pr in fill_prompts:
        gen = autoregressive_sample(
            model,
            pr,
            device=device,
            max_new_tokens=128,
            temperature=0.90,
            top_p=0.92,
            eos_id=eos_id,
            eom_id=eos_id,
        )
        fill_seqs.append(gen)

    fill_acc_pct = measure_drum_fill_accuracy(fill_seqs, fill_targets)

    # Render 10 Groove MIDI + WAV samples via FluidSynth
    wav_dir = train_out_dir / "audit_out" / "groove_samples"
    wav_info = render_eval_samples(
        model=model,
        model_type="groove",
        shards_dir=shards_dir,
        out_dir=wav_dir,
        device=device,
        num_samples=num_wav_samples,
        max_new_tokens=256,
    )

    # Merge with train_out_dir/audit_report.json telemetry
    train_report: dict[str, Any] = {}
    train_rep_path = train_out_dir / "audit_report.json"
    if train_rep_path.exists():
        train_report = json.loads(train_rep_path.read_text(encoding="utf-8"))

    markov_g_ppl = float(baselines["groove"]["val_ppl"])
    checks = {
        "ppl_beats_markov": bool(val_ppl < markov_g_ppl),
        "syntax_valid_ge_98": bool(syntax_pct >= THRESHOLDS["syntax_validity_pct_min"]),
        "drum_fill_accuracy_ge_90": bool(fill_acc_pct >= THRESHOLDS["drum_fill_accuracy_pct_min"]),
    }
    gate_passed = all(checks.values())

    final_report = {
        "operation": "O4A_groove_and_markov",
        "git_commit": get_git_commit(),
        "platform": train_report.get("platform", "kaggle_t4x2"),
        "gpu_count_detected": train_report.get("gpu_count_detected", torch.cuda.device_count() if torch.cuda.is_available() else 0),
        "status": "completed_clean" if gate_passed else "gate_failed",
        "compute_used_minutes": train_report.get("compute_used_minutes", 0.0),
        "tokens_seen": train_report.get("tokens_seen", 0),
        "avg_tokens_per_sec": train_report.get("avg_tokens_per_sec", 0.0),
        "step50_tokens_per_sec": train_report.get("step50_tokens_per_sec"),
        "peak_vram_gb_per_gpu": train_report.get("peak_vram_gb_per_gpu", 0.0),
        "sdpa_backend": train_report.get("sdpa_backend", "unknown"),
        "adamw_fused": train_report.get("adamw_fused", False),
        "dataloader_workers": train_report.get("dataloader_workers", 0),
        "checkpoint_evaluated": ckpt_dir.name,
        "metrics": {
            "val_loss": round(val_loss, 5),
            "val_ppl": round(val_ppl, 4),
            "markov_val_ppl": round(markov_g_ppl, 4),
            "harmonia_markov_val_ppl": baselines["harmonia"]["val_ppl"],
            "harmonia_markov_test_ppl": baselines["harmonia"]["test_ppl"],
            "groove_markov_test_ppl": baselines["groove"]["test_ppl"],
            "syntax_validity_pct": syntax_pct,
            "drum_fill_accuracy_pct": fill_acc_pct,
        },
        "gate_checks": checks,
        "audio_render": wav_info,
        "audio_samples": "audit_out/groove_samples/*.wav",
        "gate_passed": gate_passed,
    }

    (train_out_dir / "audit_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    return final_report


def main() -> int:
    p = argparse.ArgumentParser(description="Stage 04A Markov Baselines + Locked Groove Audit Gate")
    p.add_argument("--shards_dir", type=str, required=True)
    p.add_argument("--train_out_dir", type=str, required=True)
    p.add_argument("--hf_checkpoint_repo", type=str, default="Jamaludinnnnm/chordacraft-checkpoints")
    p.add_argument("--no_hf_push", action="store_true")
    args = p.parse_args()

    shards_dir = Path(args.shards_dir)
    out_dir = Path(args.train_out_dir)
    hf_token = None if args.no_hf_push else (os.environ.get("HF_TOKEN", "").strip() or None)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    baselines = compute_markov_baselines(
        shards_dir=shards_dir,
        out_dir=out_dir,
        hf_repo=args.hf_checkpoint_repo if not args.no_hf_push else None,
        hf_token=hf_token,
    )
    print("[stage04a] Markov baselines:", json.dumps(baselines, indent=2), flush=True)

    rep = evaluate_stage04a_groove(
        shards_dir=shards_dir,
        train_out_dir=out_dir,
        baselines=baselines,
        device=device,
    )
    print("[stage04a] Groove audit_report.json:", json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
