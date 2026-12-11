"""Uncapped 8-Bar Groove ONNX Benchmark using Rust PyGrooveSampler (eliminating Stage 05 360-token cap)."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import time
from pathlib import Path
from typing import Any

import chordacraft_core
import mido
import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_model

from ml.train.model import DEFAULT_VOCAB_PATH, build_model, load_vocab_meta

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GROOVE_CKPT = REPO_ROOT / "raw_data" / "stage04a_groove_ckpt" / "groove_v1" / "best"
DEFAULT_ONNX_DIR = REPO_ROOT / "raw_data" / "onnx_export"
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "groove_rust_8bar_benchmark.json"

GROOVE_PROMPTS: list[tuple[str, int]] = [
    ("Style_pop", 100),
    ("Style_rock", 101),
    ("Style_jazz", 102),
    ("Style_funk", 103),
    ("Style_pop", 104),
]


def _empty_kv_feed(batch: int, num_layers: int, num_kv_heads: int, head_dim: int) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        z = np.zeros((batch, num_kv_heads, 0, head_dim), dtype=np.float32)
        feed[f"past_key_values.{i}.key"] = z
        feed[f"past_key_values.{i}.value"] = z
    return feed


def _step_kv_feed(ort_outputs: list[np.ndarray], num_layers: int) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        feed[f"past_key_values.{i}.key"] = ort_outputs[1 + 2 * i]
        feed[f"past_key_values.{i}.value"] = ort_outputs[2 + 2 * i]
    return feed


def _build_prompt_ids(style_tok: str, gtok_map: dict[str, int]) -> list[int]:
    return [
        gtok_map["BOS"],
        gtok_map[style_tok],
        gtok_map["Tempo_110"],
        gtok_map["TimeSig_4/4"],
        gtok_map["FILL"],
        gtok_map["Bars_8"],
    ]


@torch.no_grad()
def _bench_variant(
    *,
    variant_name: str,
    pt_model: torch.nn.Module | None,
    onnx_path: Path | None,
    gtok_map: dict[str, int],
    max_new_tokens: int,
    threads: int,
) -> dict[str, Any]:
    num_layers = 4
    num_kv_heads = 4
    head_dim = 64

    sess: ort.InferenceSession | None = None
    if onnx_path is not None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    # Warmup 1 prefill call
    warm_pr = _build_prompt_ids("Style_pop", gtok_map)
    if pt_model is not None:
        _ = pt_model(input_ids=torch.tensor([warm_pr], dtype=torch.long), use_cache=True)
    else:
        assert sess is not None
        wf = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
        wf["input_ids"] = np.asarray([warm_pr], dtype=np.int64)
        wf["position_ids"] = np.arange(len(warm_pr), dtype=np.int64)[None, :]
        _ = sess.run(None, wf)

    ttft_ms_list: list[float] = []
    tps_list: list[float] = []
    wall_sec_list: list[float] = []
    gen_tokens_list: list[int] = []
    completed_8bar = 0
    fill_bar_last = 0
    valid_midi = 0

    for style_tok, seed in GROOVE_PROMPTS:
        pr = _build_prompt_ids(style_tok, gtok_map)
        sampler = chordacraft_core.PyGrooveSampler(
            target_bars=8,
            fill_bar=7,
            time_sig_str="4/4",
            max_hits_per_pos=5,
            temperature=0.80,
            top_p=0.92,
            seed=seed,
        )
        sampler.feed_prefix(pr)
        seq = list(pr)

        t0 = time.perf_counter()
        if pt_model is not None:
            inp = torch.tensor([seq], dtype=torch.long)
            pos = torch.arange(len(seq), dtype=torch.long).unsqueeze(0)
            out = pt_model(input_ids=inp, position_ids=pos, use_cache=True)
            pkv = out.past_key_values
            logits_1d = out.logits[0, -1].float().numpy().tolist()
        else:
            assert sess is not None
            feed = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
            feed["input_ids"] = np.asarray([seq], dtype=np.int64)
            feed["position_ids"] = np.arange(len(seq), dtype=np.int64)[None, :]
            ort_out = sess.run(None, feed)
            kv_feed = _step_kv_feed(ort_out, num_layers)
            logits_1d = ort_out[0][0, -1].astype(np.float32).tolist()

        first_tok = int(sampler.step(logits_1d))
        ttft_ms_list.append((time.perf_counter() - t0) * 1000.0)
        seq.append(first_tok)

        t_dec0 = time.perf_counter()
        dec_steps = 0
        next_tok = first_tok
        abs_pos = len(pr)
        while not sampler.is_finished() and (1 + dec_steps) < max_new_tokens:
            if pt_model is not None:
                s_out = pt_model(
                    input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                    position_ids=torch.tensor([[abs_pos]], dtype=torch.long),
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = s_out.past_key_values
                step_logits = s_out.logits[0, 0].float().numpy().tolist()
            else:
                assert sess is not None
                kv_feed["input_ids"] = np.array([[next_tok]], dtype=np.int64)
                kv_feed["position_ids"] = np.array([[abs_pos]], dtype=np.int64)
                s_ort = sess.run(None, kv_feed)
                kv_feed = _step_kv_feed(s_ort, num_layers)
                step_logits = s_ort[0][0, 0].astype(np.float32).tolist()

            next_tok = int(sampler.step(step_logits))
            seq.append(next_tok)
            abs_pos += 1
            dec_steps += 1

        t_end = time.perf_counter()
        dec_sec = max(1e-6, t_end - t_dec0)
        total_wall_sec = t_end - t0
        wall_sec_list.append(total_wall_sec)
        if dec_steps > 0:
            tps_list.append(dec_steps / dec_sec)
        gen_tokens_list.append(1 + dec_steps)

        if sampler.is_finished():
            piece = json.loads(chordacraft_core.decode_groove_json(seq))
            bars = piece.get("bars", [])
            if len(bars) == 8:
                completed_8bar += 1
                if bars[7].get("is_fill", False):
                    fill_bar_last += 1

        try:
            midi_bytes = bytes(chordacraft_core.groove_tokens_to_midi_bytes(seq))
            mf = mido.MidiFile(file=io.BytesIO(midi_bytes))
            if len(mf.tracks) >= 1 and len(midi_bytes) > 32:
                valid_midi += 1
        except Exception:
            pass

    size_path = onnx_path if onnx_path is not None else (DEFAULT_GROOVE_CKPT / "model.safetensors")
    size_bytes = size_path.stat().st_size
    return {
        "variant": variant_name,
        "filename": size_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "num_runs": len(GROOVE_PROMPTS),
        "sampler": "Rust PyGrooveSampler (target_bars=8, fill_bar=7, T=0.80, top_p=0.92, uncapped max_new_tokens=1024)",
        "completed_8bar_pct": round(100.0 * completed_8bar / len(GROOVE_PROMPTS), 2),
        "fill_bar_last_pct": round(100.0 * fill_bar_last / len(GROOVE_PROMPTS), 2),
        "midi_valid_pct": round(100.0 * valid_midi / len(GROOVE_PROMPTS), 2),
        "avg_generated_tokens_8bar": round(statistics.mean(gen_tokens_list), 1),
        "min_generated_tokens": min(gen_tokens_list),
        "max_generated_tokens": max(gen_tokens_list),
        "ttft_ms_mean": round(statistics.mean(ttft_ms_list), 2),
        "ttft_ms_p50": round(statistics.median(ttft_ms_list), 2),
        "decode_tokens_per_sec": round(statistics.mean(tps_list), 2),
        "total_wall_sec_mean": round(statistics.mean(wall_sec_list), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark uncapped 8-bar Groove generation via Rust PyGrooveSampler.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    meta = load_vocab_meta(DEFAULT_VOCAB_PATH)
    gtok_map = {t: i for i, t in enumerate(meta["groove_tokens"])}

    pt_model = build_model("groove", vocab_path=DEFAULT_VOCAB_PATH)
    load_model(pt_model, str(DEFAULT_GROOVE_CKPT / "model.safetensors"), strict=True)
    if hasattr(pt_model, "tie_weights"):
        pt_model.tie_weights()
    pt_model.eval()

    results: dict[str, Any] = {}
    results["pytorch_fp32"] = _bench_variant(
        variant_name="pytorch_fp32",
        pt_model=pt_model,
        onnx_path=None,
        gtok_map=gtok_map,
        max_new_tokens=args.max_new_tokens,
        threads=args.threads,
    )
    for var_key, fname in (
        ("onnx_fp32", "groove-fp32.onnx"),
        ("onnx_fp16", "groove-fp16.onnx"),
        ("onnx_int8", "groove-int8.onnx"),
    ):
        results[var_key] = _bench_variant(
            variant_name=var_key,
            pt_model=None,
            onnx_path=DEFAULT_ONNX_DIR / fname,
            gtok_map=gtok_map,
            max_new_tokens=args.max_new_tokens,
            threads=args.threads,
        )

    base_tps = float(results["pytorch_fp32"]["decode_tokens_per_sec"])
    for key, val in results.items():
        val["speedup_vs_pytorch_fp32"] = round(float(val["decode_tokens_per_sec"]) / max(1e-6, base_tps), 2)

    payload = {
        "schema_version": "1.0.0",
        "operation": "groove_8bar_rust_pygroovesampler_benchmark",
        "ort_version": ort.__version__,
        "cpu_threads_used": args.threads,
        "max_new_tokens_cap": args.max_new_tokens,
        "prompts": [{"style": st, "seed": sd} for st, sd in GROOVE_PROMPTS],
        "groove": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
