"""Stage 05: Full Numerical Parity, Val PPL Degradation, & 8-Bar Grammar Latency Benchmark.

Compares PyTorch FP32 vs ONNX FP32 vs ONNX FP16 vs ONNX INT8 (CPUExecutionProvider simulating WASM)
for both Harmonia and Groove, with automatic selective/hybrid INT8 fallback if Top-1 < 95% or ΔPPL >= 2%.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import statistics
import time
import warnings
from pathlib import Path
from typing import Any

import chordacraft_core
import mido
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType

from ml.export.export_onnx import (
    DEFAULT_EXPORT_DIR,
    DEFAULT_GROOVE_CKPT,
    DEFAULT_HARMONIA_CKPT,
    REPO_ROOT,
    ensure_local_checkpoint,
    export_all_production_models,
    load_trained_llama,
    quantize_fp32_to_int8_onnx,
    sha256_file,
)
from ml.train.dataset import GrooveShardDataset, HarmoniaShardDataset
from ml.train.model import load_vocab_meta
from ml.train.train import get_git_commit

warnings.filterwarnings("ignore", message=".*past_key_values.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*past_key_values.*")

DEFAULT_SHARDS_DIR = REPO_ROOT / "raw_data" / "kaggle_shards_upload"
DEFAULT_PAPER_OUT = REPO_ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "onnx_parity_benchmark.json"


def _make_ort_session(onnx_path: Path, intra_threads: int | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads or max(1, min(4, os.cpu_count() or 4))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _empty_kv_feed(batch_size: int, num_layers: int, num_kv_heads: int, head_dim: int) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    z = np.zeros((batch_size, num_kv_heads, 0, head_dim), dtype=np.float32)
    for i in range(num_layers):
        feed[f"past_key_values.{i}.key"] = z
        feed[f"past_key_values.{i}.value"] = z
    return feed


def _step_kv_feed_from_outputs(ort_outputs: list[np.ndarray], num_layers: int) -> dict[str, np.ndarray]:
    feed: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        feed[f"past_key_values.{i}.key"] = ort_outputs[1 + 2 * i]
        feed[f"past_key_values.{i}.value"] = ort_outputs[2 + 2 * i]
    return feed


@torch.no_grad()
def measure_prefill_and_kv_parity(
    pt_model: torch.nn.Module,
    sess: ort.InferenceSession,
    prompt_sequences: list[list[int]],
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    prefill_len: int = 48,
    decode_steps: int = 32,
) -> dict[str, float]:
    """Measures max/mean abs logit diff & Top-1 agreement across prefill and teacher-forced KV-cache decode."""
    pt_model.eval()
    prefill_max_diff = 0.0
    prefill_abs_diffs: list[float] = []
    prefill_agree = 0
    prefill_total = 0

    decode_max_diff = 0.0
    decode_abs_diffs: list[float] = []
    decode_agree = 0
    decode_total = 0

    for seq in prompt_sequences:
        if len(seq) < prefill_len + decode_steps:
            continue
        prefill_ids = seq[:prefill_len]
        cont_ids = seq[prefill_len : prefill_len + decode_steps]

        # 1. Prefill comparison
        pt_in = torch.tensor([prefill_ids], dtype=torch.long)
        pt_pos = torch.arange(prefill_len, dtype=torch.long).unsqueeze(0)
        pt_out = pt_model(input_ids=pt_in, position_ids=pt_pos, use_cache=True)
        pt_logits = pt_out.logits[0].float().numpy()  # [P, V]
        pt_pkv = pt_out.past_key_values

        ort_feed = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
        ort_feed["input_ids"] = np.asarray([prefill_ids], dtype=np.int64)
        ort_feed["position_ids"] = np.arange(prefill_len, dtype=np.int64)[None, :]
        ort_out = sess.run(None, ort_feed)
        ort_logits = ort_out[0][0].astype(np.float32)  # [P, V]

        diff = np.abs(pt_logits - ort_logits)
        prefill_max_diff = max(prefill_max_diff, float(diff.max()))
        prefill_abs_diffs.append(float(diff.mean()))
        pt_top1 = np.argmax(pt_logits, axis=-1)
        ort_top1 = np.argmax(ort_logits, axis=-1)
        prefill_agree += int(np.sum(pt_top1 == ort_top1))
        prefill_total += int(prefill_len)

        # 2. Multi-step KV-cache decode comparison (teacher-forced tokens so cache states stay aligned)
        kv_feed = _step_kv_feed_from_outputs(ort_out, num_layers)
        for step_idx, tok_id in enumerate(cont_ids):
            cur_pos = prefill_len + step_idx
            pt_step = pt_model(
                input_ids=torch.tensor([[tok_id]], dtype=torch.long),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long),
                past_key_values=pt_pkv,
                use_cache=True,
            )
            pt_pkv = pt_step.past_key_values
            pt_step_logits = pt_step.logits[0, 0].float().numpy()

            kv_feed["input_ids"] = np.array([[tok_id]], dtype=np.int64)
            kv_feed["position_ids"] = np.array([[cur_pos]], dtype=np.int64)
            ort_step = sess.run(None, kv_feed)
            ort_step_logits = ort_step[0][0, 0].astype(np.float32)
            kv_feed = _step_kv_feed_from_outputs(ort_step, num_layers)

            s_diff = np.abs(pt_step_logits - ort_step_logits)
            decode_max_diff = max(decode_max_diff, float(s_diff.max()))
            decode_abs_diffs.append(float(s_diff.mean()))
            if int(np.argmax(pt_step_logits)) == int(np.argmax(ort_step_logits)):
                decode_agree += 1
            decode_total += 1

    overall_agree = 100.0 * (prefill_agree + decode_agree) / max(1, prefill_total + decode_total)
    return {
        "prefill_max_abs_logit_diff": round(prefill_max_diff, 6),
        "prefill_mean_abs_logit_diff": round(float(np.mean(prefill_abs_diffs)) if prefill_abs_diffs else 0.0, 6),
        "prefill_top1_agreement_pct": round(100.0 * prefill_agree / max(1, prefill_total), 3),
        "decode_kv_max_abs_logit_diff": round(decode_max_diff, 6),
        "decode_kv_mean_abs_logit_diff": round(float(np.mean(decode_abs_diffs)) if decode_abs_diffs else 0.0, 6),
        "decode_kv_top1_agreement_pct": round(100.0 * decode_agree / max(1, decode_total), 3),
        "overall_max_abs_logit_diff": round(max(prefill_max_diff, decode_max_diff), 6),
        "overall_top1_agreement_pct": round(overall_agree, 3),
        "positions_compared": int(prefill_total + decode_total),
    }


@torch.no_grad()
def compute_pytorch_val_ppl(
    pt_model: torch.nn.Module,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    pt_model.eval()
    total_nll = 0.0
    total_tokens = 0
    for inp_np, mask_np in val_batches:
        inp = torch.from_numpy(inp_np)
        mask = torch.from_numpy(mask_np)
        logits = pt_model(input_ids=inp, use_cache=False).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inp[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous()
        shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
        valid = int((shift_labels != -100).sum().item())
        if valid == 0:
            continue
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += valid
    mean_nll = total_nll / max(1, total_tokens)
    return mean_nll, math.exp(min(20.0, mean_nll))


def compute_ort_val_ppl(
    sess: ort.InferenceSession,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[float, float]:
    total_nll = 0.0
    total_tokens = 0
    for inp_np, mask_np in val_batches:
        bsz, seq_len = inp_np.shape
        feed = _empty_kv_feed(bsz, num_layers, num_kv_heads, head_dim)
        feed["input_ids"] = inp_np
        feed["position_ids"] = np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, :], (bsz, seq_len)).copy()
        logits_np = sess.run(["logits"], feed)[0].astype(np.float32)

        logits = torch.from_numpy(logits_np)
        labels = torch.from_numpy(inp_np)
        mask = torch.from_numpy(mask_np)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous().masked_fill(mask[:, 1:].contiguous() == 0, -100)
        valid = int((shift_labels != -100).sum().item())
        if valid == 0:
            continue
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tokens += valid
    mean_nll = total_nll / max(1, total_tokens)
    return mean_nll, math.exp(min(20.0, mean_nll))


@torch.no_grad()
def benchmark_harmonia_8bar_pytorch(
    pt_model: torch.nn.Module,
    prompts: list[list[int]],
    *,
    max_new_tokens: int = 420,
) -> dict[str, Any]:
    pt_model.eval()
    ttft_ms_list: list[float] = []
    tps_list: list[float] = []
    valid_midi = 0
    total_gen_tokens = 0

    # Warmup
    _ = pt_model(input_ids=torch.tensor([prompts[0]], dtype=torch.long), use_cache=True)

    for run_idx, pr in enumerate(prompts):
        gs = chordacraft_core.PyGrammarSampler(
            target_bars=8,
            is_fim=False,
            max_polyphony=8,
            chord_guidance_lambda=1.8,
            temperature=0.75,
            top_p=0.90,
            repetition_penalty=1.12,
            seed=700 + run_idx,
        )
        seq = list(pr)
        gs.feed_prefix(seq)

        t0 = time.perf_counter()
        inp = torch.tensor([seq], dtype=torch.long)
        pos = torch.arange(len(seq), dtype=torch.long).unsqueeze(0)
        out = pt_model(input_ids=inp, position_ids=pos, use_cache=True)
        pkv = out.past_key_values
        first_tok = int(gs.step(out.logits[0, -1].float().tolist()))
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms_list.append(ttft_ms)
        seq.append(first_tok)

        t_dec0 = time.perf_counter()
        dec_steps = 0
        next_tok = first_tok
        cur_pos = len(pr)
        while not gs.is_finished() and dec_steps < max_new_tokens - 1:
            step_out = pt_model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                position_ids=torch.tensor([[cur_pos]], dtype=torch.long),
                past_key_values=pkv,
                use_cache=True,
            )
            pkv = step_out.past_key_values
            next_tok = int(gs.step(step_out.logits[0, 0].float().tolist()))
            seq.append(next_tok)
            cur_pos += 1
            dec_steps += 1
        dec_sec = max(1e-6, time.perf_counter() - t_dec0)
        if dec_steps > 0:
            tps_list.append(dec_steps / dec_sec)
        total_gen_tokens += 1 + dec_steps

        if not gs.is_finished():
            # Trim incomplete tail safely
            meta = load_vocab_meta()
            toks = meta["harmonia_tokens"]
            dur_ids = {i for i, t in enumerate(toks) if t.startswith("Dur_")}
            bar_id = toks.index("Bar")
            cut = len(seq)
            while cut > len(pr) and seq[cut - 1] not in dur_ids and seq[cut - 1] != bar_id:
                cut -= 1
            if cut > len(pr) and seq[cut - 1] == bar_id and bar_id in seq[: cut - 1]:
                cut -= 1
            seq = seq[:cut] + [toks.index("EOS")]

        try:
            midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_humanized_midi_bytes(seq, seed=900 + run_idx))
            mf = mido.MidiFile(file=io.BytesIO(midi_bytes))
            if len(mf.tracks) >= 1 and len(midi_bytes) > 32:
                valid_midi += 1
        except Exception:
            pass

    return {
        "ttft_ms_mean": round(statistics.mean(ttft_ms_list), 2),
        "ttft_ms_p50": round(statistics.median(ttft_ms_list), 2),
        "decode_tokens_per_sec": round(statistics.mean(tps_list), 2) if tps_list else 0.0,
        "avg_generated_tokens_8bar": round(total_gen_tokens / max(1, len(prompts)), 1),
        "midi_valid_pct": round(100.0 * valid_midi / max(1, len(prompts)), 2),
    }


def benchmark_harmonia_8bar_ort(
    sess: ort.InferenceSession,
    prompts: list[list[int]],
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    max_new_tokens: int = 420,
) -> dict[str, Any]:
    ttft_ms_list: list[float] = []
    tps_list: list[float] = []
    valid_midi = 0
    total_gen_tokens = 0

    # Warmup
    w_feed = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
    w_feed["input_ids"] = np.asarray([prompts[0]], dtype=np.int64)
    w_feed["position_ids"] = np.arange(len(prompts[0]), dtype=np.int64)[None, :]
    _ = sess.run(None, w_feed)

    for run_idx, pr in enumerate(prompts):
        gs = chordacraft_core.PyGrammarSampler(
            target_bars=8,
            is_fim=False,
            max_polyphony=8,
            chord_guidance_lambda=1.8,
            temperature=0.75,
            top_p=0.90,
            repetition_penalty=1.12,
            seed=700 + run_idx,
        )
        seq = list(pr)
        gs.feed_prefix(seq)

        t0 = time.perf_counter()
        feed = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
        feed["input_ids"] = np.asarray([seq], dtype=np.int64)
        feed["position_ids"] = np.arange(len(seq), dtype=np.int64)[None, :]
        ort_out = sess.run(None, feed)
        first_tok = int(gs.step(ort_out[0][0, -1].astype(np.float32).tolist()))
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms_list.append(ttft_ms)
        seq.append(first_tok)

        kv_feed = _step_kv_feed_from_outputs(ort_out, num_layers)
        t_dec0 = time.perf_counter()
        dec_steps = 0
        next_tok = first_tok
        cur_pos = len(pr)
        while not gs.is_finished() and dec_steps < max_new_tokens - 1:
            kv_feed["input_ids"] = np.array([[next_tok]], dtype=np.int64)
            kv_feed["position_ids"] = np.array([[cur_pos]], dtype=np.int64)
            step_out = sess.run(None, kv_feed)
            kv_feed = _step_kv_feed_from_outputs(step_out, num_layers)
            next_tok = int(gs.step(step_out[0][0, 0].astype(np.float32).tolist()))
            seq.append(next_tok)
            cur_pos += 1
            dec_steps += 1
        dec_sec = max(1e-6, time.perf_counter() - t_dec0)
        if dec_steps > 0:
            tps_list.append(dec_steps / dec_sec)
        total_gen_tokens += 1 + dec_steps

        if not gs.is_finished():
            meta = load_vocab_meta()
            toks = meta["harmonia_tokens"]
            dur_ids = {i for i, t in enumerate(toks) if t.startswith("Dur_")}
            bar_id = toks.index("Bar")
            cut = len(seq)
            while cut > len(pr) and seq[cut - 1] not in dur_ids and seq[cut - 1] != bar_id:
                cut -= 1
            if cut > len(pr) and seq[cut - 1] == bar_id and bar_id in seq[: cut - 1]:
                cut -= 1
            seq = seq[:cut] + [toks.index("EOS")]

        try:
            midi_bytes = bytes(chordacraft_core.harmonia_tokens_to_humanized_midi_bytes(seq, seed=900 + run_idx))
            mf = mido.MidiFile(file=io.BytesIO(midi_bytes))
            if len(mf.tracks) >= 1 and len(midi_bytes) > 32:
                valid_midi += 1
        except Exception:
            pass

    return {
        "ttft_ms_mean": round(statistics.mean(ttft_ms_list), 2),
        "ttft_ms_p50": round(statistics.median(ttft_ms_list), 2),
        "decode_tokens_per_sec": round(statistics.mean(tps_list), 2) if tps_list else 0.0,
        "avg_generated_tokens_8bar": round(total_gen_tokens / max(1, len(prompts)), 1),
        "midi_valid_pct": round(100.0 * valid_midi / max(1, len(prompts)), 2),
    }


def _sample_groove_next_token(
    logits_1d: np.ndarray,
    *,
    phase: str,
    bars_started: int,
    target_bars: int,
    cur_pos: int,
    pos_ids: dict[int, int],
    hit_ids: set[int],
    vel_ids: set[int],
    bar_ids: tuple[int, int],
    eos_id: int,
    rng: np.random.Generator,
    temperature: float = 0.80,
) -> tuple[int, str, int, int]:
    """Lightweight deterministic Groove state-machine mask guaranteeing valid 8-bar drum sequences."""
    masked = np.full_like(logits_1d, -1e9, dtype=np.float32)
    bar_norm_id, bar_fill_id = bar_ids

    if phase == "expect_bar":
        if bars_started < target_bars:
            b_id = bar_fill_id if (bars_started == target_bars - 1) else bar_norm_id
            masked[b_id] = logits_1d[b_id]
        else:
            masked[eos_id] = 0.0
    elif phase == "after_bar":
        for p, pid in pos_ids.items():
            masked[pid] = logits_1d[pid]
    elif phase == "after_pos":
        for hid in hit_ids:
            masked[hid] = logits_1d[hid]
    elif phase == "after_hit":
        for vid in vel_ids:
            masked[vid] = logits_1d[vid]
    elif phase == "after_vel":
        for hid in hit_ids:
            masked[hid] = logits_1d[hid]
        for p, pid in pos_ids.items():
            if p > cur_pos:
                masked[pid] = logits_1d[pid]
        if bars_started < target_bars:
            b_id = bar_fill_id if (bars_started == target_bars - 1) else bar_norm_id
            masked[b_id] = logits_1d[b_id]
        else:
            # Marginalize Bar_NORMAL + EOS so final drum bar ends cleanly
            m = max(float(logits_1d[bar_norm_id]), float(logits_1d[eos_id]))
            masked[eos_id] = m + math.log(math.exp(float(logits_1d[bar_norm_id]) - m) + math.exp(float(logits_1d[eos_id]) - m))

    scaled = masked / max(1e-4, temperature)
    finite = np.isfinite(scaled)
    max_v = float(np.max(scaled[finite]))
    probs = np.zeros_like(scaled, dtype=np.float64)
    probs[finite] = np.exp(scaled[finite] - max_v)
    probs /= probs.sum()
    tok = int(rng.choice(len(probs), p=probs))

    if tok in bar_ids:
        return tok, "after_bar", bars_started + 1, 0
    if tok == eos_id:
        return tok, "done", bars_started, cur_pos
    for p, pid in pos_ids.items():
        if tok == pid:
            return tok, "after_pos", bars_started, p
    if tok in hit_ids:
        return tok, "after_hit", bars_started, cur_pos
    return tok, "after_vel", bars_started, cur_pos


@torch.no_grad()
def benchmark_groove_8bar(
    pt_model: torch.nn.Module | None,
    sess: ort.InferenceSession | None,
    prompts: list[list[int]],
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    max_new_tokens: int = 360,
) -> dict[str, Any]:
    meta = load_vocab_meta()
    gtoks = meta["groove_tokens"]
    pos_ids = {int(t.split("_")[1]): i for i, t in enumerate(gtoks) if t.startswith("Pos_")}
    hit_ids = {i for i, t in enumerate(gtoks) if t.startswith("Drum_")}
    vel_ids = {i for i, t in enumerate(gtoks) if t.startswith("Vel_")}
    bar_ids = (gtoks.index("Bar"), gtoks.index("Bar_FILL"))
    eos_id = gtoks.index("EOS")

    ttft_ms_list: list[float] = []
    tps_list: list[float] = []
    valid_midi = 0
    total_gen_tokens = 0

    if pt_model is not None:
        _ = pt_model(input_ids=torch.tensor([prompts[0][:6]], dtype=torch.long), use_cache=True)
    elif sess is not None:
        wf = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
        wf["input_ids"] = np.asarray([prompts[0][:6]], dtype=np.int64)
        wf["position_ids"] = np.arange(6, dtype=np.int64)[None, :]
        _ = sess.run(None, wf)

    for run_idx, raw_pr in enumerate(prompts):
        pr = list(raw_pr[:6])  # Groove 6-token header (BOS, Style, Tempo, TimeSig, Mode, Bars_8)
        rng = np.random.default_rng(800 + run_idx)
        seq = list(pr)
        phase = "expect_bar"
        bars_started = 0
        cur_bar_pos = 0

        t0 = time.perf_counter()
        if pt_model is not None:
            inp = torch.tensor([seq], dtype=torch.long)
            pos = torch.arange(len(seq), dtype=torch.long).unsqueeze(0)
            out = pt_model(input_ids=inp, position_ids=pos, use_cache=True)
            pkv = out.past_key_values
            logits_1d = out.logits[0, -1].float().numpy()
        else:
            assert sess is not None
            feed = _empty_kv_feed(1, num_layers, num_kv_heads, head_dim)
            feed["input_ids"] = np.asarray([seq], dtype=np.int64)
            feed["position_ids"] = np.arange(len(seq), dtype=np.int64)[None, :]
            ort_out = sess.run(None, feed)
            kv_feed = _step_kv_feed_from_outputs(ort_out, num_layers)
            logits_1d = ort_out[0][0, -1].astype(np.float32)

        first_tok, phase, bars_started, cur_bar_pos = _sample_groove_next_token(
            logits_1d,
            phase=phase,
            bars_started=bars_started,
            target_bars=8,
            cur_pos=cur_bar_pos,
            pos_ids=pos_ids,
            hit_ids=hit_ids,
            vel_ids=vel_ids,
            bar_ids=bar_ids,
            eos_id=eos_id,
            rng=rng,
        )
        ttft_ms_list.append((time.perf_counter() - t0) * 1000.0)
        seq.append(first_tok)

        t_dec0 = time.perf_counter()
        dec_steps = 0
        next_tok = first_tok
        abs_pos = len(pr)
        while phase != "done" and dec_steps < max_new_tokens - 1:
            if pt_model is not None:
                s_out = pt_model(
                    input_ids=torch.tensor([[next_tok]], dtype=torch.long),
                    position_ids=torch.tensor([[abs_pos]], dtype=torch.long),
                    past_key_values=pkv,
                    use_cache=True,
                )
                pkv = s_out.past_key_values
                step_logits = s_out.logits[0, 0].float().numpy()
            else:
                assert sess is not None
                kv_feed["input_ids"] = np.array([[next_tok]], dtype=np.int64)
                kv_feed["position_ids"] = np.array([[abs_pos]], dtype=np.int64)
                s_ort = sess.run(None, kv_feed)
                kv_feed = _step_kv_feed_from_outputs(s_ort, num_layers)
                step_logits = s_ort[0][0, 0].astype(np.float32)

            next_tok, phase, bars_started, cur_bar_pos = _sample_groove_next_token(
                step_logits,
                phase=phase,
                bars_started=bars_started,
                target_bars=8,
                cur_pos=cur_bar_pos,
                pos_ids=pos_ids,
                hit_ids=hit_ids,
                vel_ids=vel_ids,
                bar_ids=bar_ids,
                eos_id=eos_id,
                rng=rng,
            )
            seq.append(next_tok)
            abs_pos += 1
            dec_steps += 1

        dec_sec = max(1e-6, time.perf_counter() - t_dec0)
        if dec_steps > 0:
            tps_list.append(dec_steps / dec_sec)
        total_gen_tokens += 1 + dec_steps

        if seq[-1] != eos_id:
            while len(seq) > len(pr) and seq[-1] not in vel_ids and seq[-1] not in bar_ids:
                seq.pop()
            seq.append(eos_id)

        try:
            midi_bytes = bytes(chordacraft_core.groove_tokens_to_midi_bytes(seq))
            mf = mido.MidiFile(file=io.BytesIO(midi_bytes))
            if len(mf.tracks) >= 1 and len(midi_bytes) > 32:
                valid_midi += 1
        except Exception:
            pass

    return {
        "ttft_ms_mean": round(statistics.mean(ttft_ms_list), 2),
        "ttft_ms_p50": round(statistics.median(ttft_ms_list), 2),
        "decode_tokens_per_sec": round(statistics.mean(tps_list), 2) if tps_list else 0.0,
        "avg_generated_tokens_8bar": round(total_gen_tokens / max(1, len(prompts)), 1),
        "midi_valid_pct": round(100.0 * valid_midi / max(1, len(prompts)), 2),
    }


def _find_edge_layer_sensitive_nodes(fp32_path: Path, num_layers: int) -> list[str]:
    """Finds sensitive down_proj / o_proj MatMul nodes in first and last Transformer blocks for Tier-2 hybrid INT8."""
    proto = onnx.load(str(fp32_path), load_external_data=False)
    sensitive: list[str] = []
    edge_tags = ("layers.0.", f"layers.{num_layers - 1}.", "layers_0_", f"layers_{num_layers - 1}_")
    proj_tags = ("down_proj", "o_proj")
    for node in proto.graph.node:
        if node.op_type in ("MatMul", "Gemm") and node.name:
            combined = " ".join([node.name, *node.input, *node.output]).lower()
            if any(et in combined for et in edge_tags) and any(pt in combined for pt in proj_tags):
                sensitive.append(node.name)
    return sensitive


def _build_val_batches(ds: torch.utils.data.Dataset, num_seqs: int = 24, batch_size: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    limit = min(num_seqs, len(ds))
    for start in range(0, limit, batch_size):
        inps = []
        masks = []
        for idx in range(start, min(limit, start + batch_size)):
            item = ds[idx]
            inps.append(item["input_ids"].numpy().astype(np.int64))
            masks.append(item["attention_mask"].numpy().astype(np.int64))
        batches.append((np.stack(inps, axis=0), np.stack(masks, axis=0)))
    return batches


def _collect_nonpad_sequences(ds: torch.utils.data.Dataset, count: int = 20, min_len: int = 84) -> list[list[int]]:
    seqs: list[list[int]] = []
    for i in range(len(ds)):
        raw = [int(t) for t in ds[i]["input_ids"].tolist() if int(t) != 0]
        if len(raw) >= min_len:
            seqs.append(raw)
        if len(seqs) >= count:
            break
    return seqs


def evaluate_model_family(
    *,
    model_name: str,
    pt_model: torch.nn.Module,
    ckpt_safetensors: Path | None,
    export_dir: Path,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    parity_seqs: list[list[int]],
    gen_prompts: list[list[int]],
    prefill_len: int = 48,
    decode_steps: int = 32,
) -> dict[str, Any]:
    cfg = pt_model.config
    num_layers = int(cfg.num_hidden_layers)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
    head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
    prefix = model_name.lower()

    print(f"[verify:{prefix}] Computing PyTorch FP32 baseline Val PPL & 8-bar latency...", flush=True)
    pt_nll, pt_ppl = compute_pytorch_val_ppl(pt_model, val_batches)
    if prefix.endswith("harmonia"):
        pt_bench = benchmark_harmonia_8bar_pytorch(pt_model, gen_prompts)
    else:
        pt_bench = benchmark_groove_8bar(pt_model, None, gen_prompts, num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim)

    pt_size_bytes = ckpt_safetensors.stat().st_size if (ckpt_safetensors and ckpt_safetensors.exists()) else sum(
        p.numel() * 4 for p in pt_model.parameters()
    )

    results: dict[str, Any] = {
        "pytorch_fp32": {
            "format": "safetensors_fp32",
            "size_bytes": int(pt_size_bytes),
            "size_mb": round(pt_size_bytes / (1024 * 1024), 3),
            "val_nll": round(pt_nll, 5),
            "val_ppl": round(pt_ppl, 4),
            "ppl_degradation_pct": 0.0,
            "prefill_max_abs_logit_diff": 0.0,
            "decode_kv_max_abs_logit_diff": 0.0,
            "overall_max_abs_logit_diff": 0.0,
            "prefill_top1_agreement_pct": 100.0,
            "decode_kv_top1_agreement_pct": 100.0,
            "overall_top1_agreement_pct": 100.0,
            **pt_bench,
            "single_file_verified": True,
            "passes_targets": True,
        }
    }

    fp32_path = export_dir / f"{prefix}-fp32.onnx"
    fp16_path = export_dir / f"{prefix}-fp16.onnx"
    int8_path = export_dir / f"{prefix}-int8.onnx"

    def _eval_onnx_variant(tag: str, path: Path, min_top1: float, max_ppl_deg: float) -> dict[str, Any]:
        assert path.exists(), f"Missing ONNX file: {path}"
        assert not path.with_suffix(path.suffix + ".data").exists(), f"External .data sidecar prohibited: {path}"
        sess = _make_ort_session(path)
        parity = measure_prefill_and_kv_parity(
            pt_model,
            sess,
            parity_seqs,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            prefill_len=prefill_len,
            decode_steps=decode_steps,
        )
        v_nll, v_ppl = compute_ort_val_ppl(
            sess,
            val_batches,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        ppl_deg = 100.0 * (v_ppl - pt_ppl) / max(1e-8, pt_ppl)
        if prefix.endswith("harmonia"):
            bench = benchmark_harmonia_8bar_ort(
                sess,
                gen_prompts,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        else:
            bench = benchmark_groove_8bar(
                None,
                sess,
                gen_prompts,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
        passes = (
            parity["overall_top1_agreement_pct"] >= min_top1
            and ppl_deg < max_ppl_deg
            and bench["midi_valid_pct"] == 100.0
        )
        return {
            "variant": tag,
            "filename": path.name,
            "size_bytes": path.stat().st_size,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
            "sha256": sha256_file(path),
            "val_nll": round(v_nll, 5),
            "val_ppl": round(v_ppl, 4),
            "ppl_degradation_pct": round(ppl_deg, 4),
            **parity,
            **bench,
            "single_file_verified": True,
            "passes_targets": bool(passes),
        }

    print(f"[verify:{prefix}] Evaluating ONNX FP32 ({fp32_path.name})...", flush=True)
    results["onnx_fp32"] = _eval_onnx_variant("onnx_fp32", fp32_path, min_top1=99.9, max_ppl_deg=0.2)

    print(f"[verify:{prefix}] Evaluating ONNX FP16 ({fp16_path.name})...", flush=True)
    results["onnx_fp16"] = _eval_onnx_variant("onnx_fp16", fp16_path, min_top1=99.0, max_ppl_deg=2.0)

    print(f"[verify:{prefix}] Evaluating ONNX INT8 ({int8_path.name})...", flush=True)
    int8_res = _eval_onnx_variant("onnx_int8", int8_path, min_top1=95.0, max_ppl_deg=2.0)
    int8_res["quantization_tier"] = "tier0_quint8_lm_head_fp32"

    # Automatic Selective / Hybrid INT8 Fallback Escalation if Top-1 < 95% or ΔVal PPL >= 2%
    if not int8_res["passes_targets"]:
        print(
            f"[verify:{prefix}] Tier-0 INT8 missed target (top1={int8_res['overall_top1_agreement_pct']}%, "
            f"dPPL={int8_res['ppl_degradation_pct']}%). Escalating to Tier-1 per-channel hybrid INT8...",
            flush=True,
        )
        quantize_fp32_to_int8_onnx(
            fp32_path,
            int8_path,
            exclude_lm_head=True,
            per_channel=True,
            weight_type=QuantType.QUInt8,
        )
        int8_res = _eval_onnx_variant("onnx_int8", int8_path, min_top1=95.0, max_ppl_deg=2.0)
        int8_res["quantization_tier"] = "tier1_per_channel_quint8_lm_head_fp32"

    if not int8_res["passes_targets"]:
        edge_nodes = _find_edge_layer_sensitive_nodes(fp32_path, num_layers=num_layers)
        print(
            f"[verify:{prefix}] Escalating to Tier-2 edge-block hybrid INT8 (excluding {len(edge_nodes)} edge nodes)...",
            flush=True,
        )
        quantize_fp32_to_int8_onnx(
            fp32_path,
            int8_path,
            exclude_lm_head=True,
            extra_excluded_nodes=edge_nodes,
            per_channel=True,
            weight_type=QuantType.QUInt8,
        )
        int8_res = _eval_onnx_variant("onnx_int8", int8_path, min_top1=95.0, max_ppl_deg=2.0)
        int8_res["quantization_tier"] = "tier2_hybrid_edge_layers_fp32"
        int8_res["edge_nodes_excluded"] = edge_nodes

    results["onnx_int8"] = int8_res
    return results


def run_full_parity_and_ablation(
    *,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    harmonia_ckpt: Path = DEFAULT_HARMONIA_CKPT,
    groove_ckpt: Path = DEFAULT_GROOVE_CKPT,
    paper_out_json: Path = DEFAULT_PAPER_OUT,
    num_val_seqs: int = 24,
    num_parity_seqs: int = 16,
    num_latency_runs: int = 5,
) -> dict[str, Any]:
    h_ckpt = ensure_local_checkpoint(harmonia_ckpt, hf_subdir="harmonia_s3_polish/best")
    g_ckpt = ensure_local_checkpoint(groove_ckpt, hf_subdir="groove_v1/best")

    required_files = [
        export_dir / "harmonia-fp32.onnx",
        export_dir / "harmonia-fp16.onnx",
        export_dir / "harmonia-int8.onnx",
        export_dir / "groove-fp32.onnx",
        export_dir / "groove-fp16.onnx",
        export_dir / "groove-int8.onnx",
    ]
    if not all(p.exists() for p in required_files):
        export_all_production_models(out_dir=export_dir, harmonia_ckpt=h_ckpt, groove_ckpt=g_ckpt)

    # Harmonia datasets & prompts
    h_val_ds = HarmoniaShardDataset(shards_dir, split="val", seq_len=512, fim_prob=0.0, augment=False, pack_sequences=False)
    h_val_batches = _build_val_batches(h_val_ds, num_seqs=num_val_seqs, batch_size=4)
    h_parity_seqs = _collect_nonpad_sequences(h_val_ds, count=num_parity_seqs, min_len=88)
    h_gen_prompts = [s[:20] for s in h_parity_seqs[:num_latency_runs]]

    h_pt = load_trained_llama("harmonia", ckpt_dir=h_ckpt)
    h_results = evaluate_model_family(
        model_name="harmonia",
        pt_model=h_pt,
        ckpt_safetensors=h_ckpt / "model.safetensors",
        export_dir=export_dir,
        val_batches=h_val_batches,
        parity_seqs=h_parity_seqs,
        gen_prompts=h_gen_prompts,
        prefill_len=48,
        decode_steps=32,
    )

    # Groove datasets & prompts
    g_val_ds = GrooveShardDataset(shards_dir, split="val", seq_len=512, augment=False)
    g_val_batches = _build_val_batches(g_val_ds, num_seqs=num_val_seqs, batch_size=4)
    g_parity_seqs = _collect_nonpad_sequences(g_val_ds, count=num_parity_seqs, min_len=88)
    g_gen_prompts = [s[:6] for s in g_parity_seqs[:num_latency_runs]]

    g_pt = load_trained_llama("groove", ckpt_dir=g_ckpt)
    g_results = evaluate_model_family(
        model_name="groove",
        pt_model=g_pt,
        ckpt_safetensors=g_ckpt / "model.safetensors",
        export_dir=export_dir,
        val_batches=g_val_batches,
        parity_seqs=g_parity_seqs,
        gen_prompts=g_gen_prompts,
        prefill_len=48,
        decode_steps=32,
    )

    all_passed = bool(
        h_results["onnx_fp16"]["passes_targets"]
        and h_results["onnx_int8"]["passes_targets"]
        and g_results["onnx_fp16"]["passes_targets"]
        and g_results["onnx_int8"]["passes_targets"]
    )

    report = {
        "schema_version": "1.0.0",
        "operation": "O5_onnx_kv_export_and_quantization_ablation",
        "git_commit": get_git_commit(),
        "ort_version": ort.__version__,
        "onnx_version": onnx.__version__,
        "execution_provider": "CPUExecutionProvider (simulating WASM browser)",
        "cpu_threads_used": max(1, min(4, os.cpu_count() or 4)),
        "quality_targets": {
            "fp16_top1_agreement_min_pct": 99.0,
            "int8_top1_agreement_min_pct": 95.0,
            "val_ppl_degradation_max_pct": 2.0,
            "midi_validity_pct": 100.0,
            "single_file_no_external_data": True,
        },
        "harmonia": h_results,
        "groove": g_results,
        "all_targets_passed": all_passed,
    }

    paper_out_json.parent.mkdir(parents=True, exist_ok=True)
    paper_out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (export_dir / "onnx_parity_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Verify ONNX KV-cache parity, Val PPL degradation, and 8-bar latency")
    p.add_argument("--export_dir", type=str, default=str(DEFAULT_EXPORT_DIR))
    p.add_argument("--shards_dir", type=str, default=str(DEFAULT_SHARDS_DIR))
    p.add_argument("--harmonia_ckpt", type=str, default=str(DEFAULT_HARMONIA_CKPT))
    p.add_argument("--groove_ckpt", type=str, default=str(DEFAULT_GROOVE_CKPT))
    p.add_argument("--paper_out", type=str, default=str(DEFAULT_PAPER_OUT))
    args = p.parse_args()

    rep = run_full_parity_and_ablation(
        export_dir=Path(args.export_dir),
        shards_dir=Path(args.shards_dir),
        harmonia_ckpt=Path(args.harmonia_ckpt),
        groove_ckpt=Path(args.groove_ckpt),
        paper_out_json=Path(args.paper_out),
    )
    print(json.dumps(rep, indent=2), flush=True)
    if not rep["all_targets_passed"]:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
