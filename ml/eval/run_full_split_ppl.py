"""Full-Split Token-Weighted Perplexity Evaluation for Harmonia (1,394 val / 1,382 test) & Groove (238 val / 202 test)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_model

from ml.train.dataset import GrooveShardDataset, HarmoniaShardDataset
from ml.train.model import DEFAULT_VOCAB_PATH, build_model

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHARDS_DIR = REPO_ROOT / "raw_data" / "kaggle_shards_upload"
DEFAULT_HARMONIA_CKPT = REPO_ROOT / "raw_data" / "stage04_harmonia_out" / "harmonia_s3_out" / "best_ckpt"
DEFAULT_GROOVE_CKPT = REPO_ROOT / "raw_data" / "stage04a_groove_ckpt" / "groove_v1" / "best"
DEFAULT_MARKOV_JSON = REPO_ROOT / "docs" / "paper" / "03_eval_reports" / "markov_4gram_baselines.json"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "paper" / "03_eval_reports" / "full_split_ppl_report.json"


@torch.no_grad()
def _token_weighted_batch_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor | None,
    pad_id: int = 0,
) -> tuple[float, int]:
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    shift_logits = out.logits[:, :-1, :].float().contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss_sum = float(
        F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=pad_id,
            reduction="sum",
        ).item()
    )
    valid_targets = int((shift_labels != pad_id).sum().item())
    return loss_sum, valid_targets


@torch.no_grad()
def verify_dynamic_padding_equivalence(model: torch.nn.Module, ds: HarmoniaShardDataset) -> float:
    """Proves length-trimmed dynamic batches produce identical causal logits/loss to full seq_len=2048 batches."""
    full_ids = torch.stack([ds[i]["input_ids"] for i in range(8)])
    full_mask = torch.stack([ds[i]["attention_mask"] for i in range(8)])
    sum_full, tok_full = _token_weighted_batch_loss(model, full_ids, full_mask)

    max_len = int(full_mask.sum(dim=1).max().item())
    dyn_ids = full_ids[:, :max_len]
    dyn_mask = full_mask[:, :max_len]
    sum_dyn, tok_dyn = _token_weighted_batch_loss(model, dyn_ids, None if bool(dyn_mask.all()) else dyn_mask)

    assert tok_full == tok_dyn, f"Target token count mismatch: {tok_full} != {tok_dyn}"
    diff = abs((sum_full / tok_full) - (sum_dyn / tok_dyn))
    assert diff < 1e-4, f"Dynamic padding equivalence failed: diff={diff}"
    return diff


@torch.no_grad()
def evaluate_full_split(
    model: torch.nn.Module,
    dataset: HarmoniaShardDataset | GrooveShardDataset,
    *,
    name: str,
    batch_size: int = 8,
    pad_id: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Extract unpadded lengths & raw sequences sorted by length to minimize wasted PAD compute
    items: list[tuple[int, torch.Tensor]] = []
    for i in range(len(dataset)):
        sample = dataset[i]
        ids = sample["input_ids"]
        mask = sample["attention_mask"]
        true_len = int(mask.sum().item())
        items.append((true_len, ids[:true_len]))
    items.sort(key=lambda x: x[0])

    total_nll_sum = 0.0
    total_target_tokens = 0
    total_seqs = len(items)
    total_batches = math.ceil(total_seqs / batch_size)

    for b_idx in range(total_batches):
        chunk = items[b_idx * batch_size : (b_idx + 1) * batch_size]
        max_len = max(length for length, _ in chunk)
        b_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        b_mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for row_i, (length, seq) in enumerate(chunk):
            b_ids[row_i, :length] = seq
            b_mask[row_i, :length] = 1
        attn_arg = None if bool(b_mask.all()) else b_mask
        nll_sum, valid_toks = _token_weighted_batch_loss(model, b_ids, attn_arg, pad_id=pad_id)
        total_nll_sum += nll_sum
        total_target_tokens += valid_toks
        if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_batches:
            running_nll = total_nll_sum / max(1, total_target_tokens)
            print(
                f"[full-ppl:{name}] batch {b_idx + 1}/{total_batches} "
                f"({min(total_seqs, (b_idx + 1) * batch_size)}/{total_seqs} seqs, {total_target_tokens:,} tok) "
                f"nll={running_nll:.5f} ppl={math.exp(running_nll):.4f} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    mean_nll = total_nll_sum / max(1, total_target_tokens)
    ppl = math.exp(min(20.0, mean_nll))
    return {
        "num_sequences": total_seqs,
        "total_target_tokens": total_target_tokens,
        "token_weighted_nll": round(mean_nll, 5),
        "token_weighted_ppl": round(ppl, 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate exact full-split Val & Test PPL for Harmonia & Groove.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--shards_dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    markov = json.loads(DEFAULT_MARKOV_JSON.read_text(encoding="utf-8"))

    # 1. Harmonia full Val (1,394) & Test (1,382)
    h_model = build_model("harmonia", vocab_path=DEFAULT_VOCAB_PATH)
    load_model(h_model, str(DEFAULT_HARMONIA_CKPT / "model.safetensors"), strict=True)
    if hasattr(h_model, "tie_weights"):
        h_model.tie_weights()
    h_model.eval()

    h_val_ds = HarmoniaShardDataset(args.shards_dir, split="val", seq_len=2048, fim_prob=0.0, augment=False, pack_sequences=False)
    h_test_ds = HarmoniaShardDataset(args.shards_dir, split="test", seq_len=2048, fim_prob=0.0, augment=False, pack_sequences=False)
    dyn_equiv_diff = verify_dynamic_padding_equivalence(h_model, h_val_ds)
    print(f"[full-ppl] Dynamic-padding equivalence verified (max mean NLL diff={dyn_equiv_diff:.2e})", flush=True)

    h_val_res = evaluate_full_split(h_model, h_val_ds, name="harmonia_val", batch_size=args.batch_size)
    h_test_res = evaluate_full_split(h_model, h_test_ds, name="harmonia_test", batch_size=args.batch_size)
    del h_model

    # 2. Groove full Val (238) & Test (202)
    g_model = build_model("groove", vocab_path=DEFAULT_VOCAB_PATH)
    load_model(g_model, str(DEFAULT_GROOVE_CKPT / "model.safetensors"), strict=True)
    if hasattr(g_model, "tie_weights"):
        g_model.tie_weights()
    g_model.eval()

    g_val_ds = GrooveShardDataset(args.shards_dir, split="val", seq_len=1024, augment=False)
    g_test_ds = GrooveShardDataset(args.shards_dir, split="test", seq_len=1024, augment=False)
    g_val_res = evaluate_full_split(g_model, g_val_ds, name="groove_val", batch_size=args.batch_size)
    g_test_res = evaluate_full_split(g_model, g_test_ds, name="groove_test", batch_size=args.batch_size)

    mk_h_val = float(markov["harmonia"]["val_ppl"])
    mk_h_test = float(markov["harmonia"]["test_ppl"])
    mk_g_val = float(markov["groove"]["val_ppl"])
    mk_g_test = float(markov["groove"]["test_ppl"])

    payload = {
        "schema_version": "1.0.0",
        "operation": "full_split_token_weighted_ppl",
        "precision": "pytorch_fp32",
        "cpu_threads": args.threads,
        "dynamic_padding_equivalence_diff": float(f"{dyn_equiv_diff:.3e}"),
        "harmonia": {
            "checkpoint": str(DEFAULT_HARMONIA_CKPT.relative_to(REPO_ROOT)).replace("\\", "/"),
            "val": {**h_val_res, "markov_4gram_ppl": mk_h_val, "ratio_vs_markov": round(mk_h_val / h_val_res["token_weighted_ppl"], 2)},
            "test": {**h_test_res, "markov_4gram_ppl": mk_h_test, "ratio_vs_markov": round(mk_h_test / h_test_res["token_weighted_ppl"], 2)},
        },
        "groove": {
            "checkpoint": str(DEFAULT_GROOVE_CKPT.relative_to(REPO_ROOT)).replace("\\", "/"),
            "val": {**g_val_res, "markov_4gram_ppl": mk_g_val, "ratio_vs_markov": round(mk_g_val / g_val_res["token_weighted_ppl"], 2)},
            "test": {**g_test_res, "markov_4gram_ppl": mk_g_test, "ratio_vs_markov": round(mk_g_test / g_test_res["token_weighted_ppl"], 2)},
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
