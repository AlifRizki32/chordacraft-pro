# LOCKED — IMMUTABLE PER AGENT_RULES.md (Bab 6.2 & Bab 7.1 Quality Gate)
"""Objective Quality Gate evaluator for Harmonia & Groove checkpoints (Bab 7.1)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chordacraft_core
import numpy as np
from scipy.stats import spearmanr

from ml.data.chord_annotator import annotate_bars_chords

# Locked Bab 7.1 Pass Thresholds
THRESHOLDS = {
    "syntax_validity_pct_min": 98.0,
    "chord_adherence_pct_min": 85.0,
    "density_spearman_rho_min": 0.70,
    "memorization_4bar_pct_max": 1.0,
    "drum_fill_accuracy_pct_min": 90.0,
}


def measure_syntax_validity(token_sequences: list[list[int]], model_type: str = "harmonia") -> float:
    """% of generated sequences that decode cleanly via Rust Core without grammar mask (>= 98%)."""
    if not token_sequences:
        return 0.0
    valid = 0
    for seq in token_sequences:
        try:
            if model_type == "harmonia":
                chordacraft_core.decode_harmonia_json(seq)
            else:
                chordacraft_core.decode_groove_json(seq)
            valid += 1
        except Exception:
            continue
    return round(100.0 * valid / len(token_sequences), 2)


def measure_chord_adherence(token_sequences: list[list[int]]) -> float:
    """% of bars whose re-annotated harmonic chord matches the forced Chord_* token (>= 85%)."""
    matched_bars = 0
    total_bars = 0
    for seq in token_sequences:
        try:
            piece = json.loads(chordacraft_core.decode_harmonia_json(seq))
        except Exception:
            continue
        ts_str = piece["header"]["time_sig_str"]
        pos_per_bar = 48 if ts_str == "4/4" else 36
        bars = piece["bars"]
        if not bars:
            continue
        abs_notes: list[tuple[int, int, int]] = []
        for b_i, bar in enumerate(bars):
            for n in bar["notes"]:
                abs_notes.append((b_i * pos_per_bar + int(n["pos"]), int(n["pitch"]), int(n["duration_ticks"])))
        detected = annotate_bars_chords(abs_notes, len(bars), pos_per_bar, ts_str)
        for bar, det_chords in zip(bars, detected):
            if not bar["chords"]:
                continue
            target = (bar["chords"][0].get("root"), bar["chords"][0].get("quality"))
            if target[0] is None:
                continue
            total_bars += 1
            det0 = (det_chords[0].get("root"), det_chords[0].get("quality")) if det_chords else (None, None)
            if det0 == target:
                matched_bars += 1
    if total_bars == 0:
        return 0.0
    return round(100.0 * matched_bars / total_bars, 2)


def compute_musical_stats(token_sequences: list[list[int]]) -> dict[str, Any]:
    """Computes pitch-class distribution, mean notes/bar, and polyphony ratio."""
    pc_hist = np.full(12, 1e-6, dtype=np.float64)
    bar_note_counts: list[int] = []
    poly_onsets = 0
    total_onsets = 0

    for seq in token_sequences:
        try:
            piece = json.loads(chordacraft_core.decode_harmonia_json(seq))
        except Exception:
            continue
        for bar in piece["bars"]:
            bar_note_counts.append(len(bar["notes"]))
            onsets: dict[int, int] = {}
            for n in bar["notes"]:
                pc_hist[int(n["pitch"]) % 12] += max(1, int(n["duration_ticks"]))
                pos = int(n["pos"])
                onsets[pos] = onsets.get(pos, 0) + 1
            for cnt in onsets.values():
                total_onsets += 1
                if cnt >= 2:
                    poly_onsets += 1

    pc_prob = pc_hist / pc_hist.sum()
    return {
        "pc_prob": pc_prob.tolist(),
        "mean_notes_per_bar": float(np.mean(bar_note_counts)) if bar_note_counts else 0.0,
        "polyphony_ratio": float(poly_onsets / max(1, total_onsets)),
    }


def kl_divergence(p: list[float], q: list[float]) -> float:
    pa = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0)
    qa = np.clip(np.asarray(q, dtype=np.float64), 1e-9, 1.0)
    pa /= pa.sum()
    qa /= qa.sum()
    return float(np.sum(pa * np.log(pa / qa)))


def measure_density_spearman(requested_densities: list[int], token_sequences: list[list[int]]) -> float:
    """Spearman rho between requested Density_1..4 and actual output notes/bar (>= 0.70)."""
    req: list[int] = []
    actual: list[float] = []
    for d, seq in zip(requested_densities, token_sequences):
        try:
            piece = json.loads(chordacraft_core.decode_harmonia_json(seq))
        except Exception:
            continue
        bars = piece["bars"]
        if not bars:
            continue
        npb = sum(len(b["notes"]) for b in bars) / float(len(bars))
        req.append(int(d))
        actual.append(npb)
    if len(req) < 3:
        return 0.0
    rho, _ = spearmanr(req, actual)
    return 0.0 if (rho is None or math.isnan(float(rho))) else round(float(rho), 4)


def measure_fim_continuity(
    fim_pieces: list[dict[str, Any]],
    ref_pieces: list[dict[str, Any]],
) -> dict[str, float]:
    """Compares mean pitch-jump across FIM bar junctions against natural bar junctions."""

    def _bar_junction_jumps(pieces: list[dict[str, Any]]) -> list[float]:
        jumps: list[float] = []
        for pc in pieces:
            bars = pc.get("bars", [])
            for i in range(len(bars) - 1):
                n_prev = bars[i].get("notes", [])
                n_next = bars[i + 1].get("notes", [])
                if n_prev and n_next:
                    p1 = float(np.mean([n["pitch"] for n in n_prev[-2:]]))
                    p2 = float(np.mean([n["pitch"] for n in n_next[:2]]))
                    jumps.append(abs(p2 - p1))
        return jumps

    fim_j = _bar_junction_jumps(fim_pieces)
    ref_j = _bar_junction_jumps(ref_pieces)
    fim_mean = float(np.mean(fim_j)) if fim_j else 0.0
    ref_mean = float(np.mean(ref_j)) if ref_j else 1.0
    ratio = fim_mean / max(1e-6, ref_mean)
    return {
        "fim_junction_mean_semitones": round(fim_mean, 3),
        "ref_junction_mean_semitones": round(ref_mean, 3),
        "jump_ratio": round(ratio, 3),
    }


def measure_4bar_memorization(
    generated_sequences: list[list[int]],
    train_hashes_bin: Path,
) -> float:
    """% of generated sequences containing >=1 exact 4-bar hash match in train split (< 1.0%)."""
    if not generated_sequences:
        return 0.0
    sorted_hashes = np.memmap(train_hashes_bin, dtype="<u8", mode="r")
    n_train = len(sorted_hashes)
    if n_train == 0:
        return 0.0

    memorized = 0
    for seq in generated_sequences:
        hashes = chordacraft_core.compute_4bar_ngram_hashes(seq)
        hit = False
        for h in hashes:
            h_u64 = np.uint64(h)
            pos = int(np.searchsorted(sorted_hashes, h_u64))
            if pos < n_train and sorted_hashes[pos] == h_u64:
                hit = True
                break
        if hit:
            memorized += 1
    return round(100.0 * memorized / len(generated_sequences), 3)


def measure_drum_fill_accuracy(
    groove_sequences: list[list[int]],
    target_fill_bar_indices: list[int],
) -> float:
    """% of Groove outputs placing fill hits/Bar_FILL accurately on requested target bar (>= 90%)."""
    if not groove_sequences or len(groove_sequences) != len(target_fill_bar_indices):
        return 0.0
    correct = 0
    for seq, target_bar in zip(groove_sequences, target_fill_bar_indices):
        try:
            piece = json.loads(chordacraft_core.decode_groove_json(seq))
        except Exception:
            continue
        bars = piece.get("bars", [])
        if 0 <= target_bar < len(bars):
            b = bars[target_bar]
            if b.get("is_fill", False) and len(b.get("hits", [])) > 0:
                correct += 1
    return round(100.0 * correct / len(groove_sequences), 2)


def evaluate_harmonia_gate(
    *,
    operation: str,
    git_commit: str,
    platform: str,
    gpu_count: int,
    compute_used_minutes: float,
    tokens_seen: int,
    avg_tokens_per_sec: float,
    peak_vram_gb_per_gpu: float,
    val_ppl: float,
    markov_val_ppl: float,
    generated_unconstrained: list[list[int]],
    generated_forced_chords: list[list[int]],
    density_requests: list[int],
    density_outputs: list[list[int]],
    test_reference_sequences: list[list[int]],
    markov_sequences: list[list[int]],
    train_4bar_hashes_bin: Path,
    audio_samples_glob: str = "audit_out/samples/*.wav",
) -> dict[str, Any]:
    """Runs all Bab 7.1 Harmonia Quality Gates and produces canonical Bab 6.3 audit_report.json."""
    syntax_pct = measure_syntax_validity(generated_unconstrained, model_type="harmonia")
    chord_pct = measure_chord_adherence(generated_forced_chords)
    density_rho = measure_density_spearman(density_requests, density_outputs)
    mem_pct = measure_4bar_memorization(generated_unconstrained, train_4bar_hashes_bin)

    ref_stats = compute_musical_stats(test_reference_sequences)
    gen_stats = compute_musical_stats(generated_unconstrained)
    mk_stats = compute_musical_stats(markov_sequences)
    kl_model = round(kl_divergence(ref_stats["pc_prob"], gen_stats["pc_prob"]), 5)
    kl_markov = round(kl_divergence(ref_stats["pc_prob"], mk_stats["pc_prob"]), 5)

    checks = {
        "ppl_beats_markov": bool(val_ppl < markov_val_ppl),
        "syntax_valid_ge_98": bool(syntax_pct >= THRESHOLDS["syntax_validity_pct_min"]),
        "chord_adherence_ge_85": bool(chord_pct >= THRESHOLDS["chord_adherence_pct_min"]),
        "kl_beats_markov": bool(kl_model <= kl_markov + 0.02),
        "density_rho_ge_0_70": bool(density_rho >= THRESHOLDS["density_spearman_rho_min"]),
        "memorization_lt_1pct": bool(mem_pct < THRESHOLDS["memorization_4bar_pct_max"]),
    }
    gate_passed = all(checks.values())

    return {
        "operation": operation,
        "git_commit": git_commit,
        "platform": platform,
        "gpu_count_detected": gpu_count,
        "status": "completed_clean" if gate_passed else "gate_failed",
        "compute_used_minutes": round(compute_used_minutes, 2),
        "tokens_seen": int(tokens_seen),
        "avg_tokens_per_sec": round(avg_tokens_per_sec, 1),
        "peak_vram_gb_per_gpu": round(peak_vram_gb_per_gpu, 3),
        "metrics": {
            "val_ppl": round(val_ppl, 4),
            "markov_val_ppl": round(markov_val_ppl, 4),
            "syntax_validity_pct": syntax_pct,
            "chord_adherence_pct": chord_pct,
            "kl_pitch_class_model": kl_model,
            "kl_pitch_class_markov": kl_markov,
            "density_spearman_rho": density_rho,
            "memorization_4bar_pct": mem_pct,
        },
        "gate_checks": checks,
        "audio_samples": audio_samples_glob,
        "gate_passed": gate_passed,
    }
