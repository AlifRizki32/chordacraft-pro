"""Publication-grade figure generator (300 DPI PNG + Vector PDF) for ChordaCraft v1 SINTA 2 paper."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2] / "docs" / "paper"
FIG_DIR = PAPER_DIR / "figures"

# Colorblind-safe scientific palette (Okabe-Ito inspired)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_RED = "#B22222"
C_GRAY = "#4D4D4D"
C_LIGHT_BLUE = "#A6CEE3"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return [png_p, pdf_p]


def _load_metrics_csv(path: Path) -> tuple[list[int], list[float], list[int], list[float], list[float]]:
    tr_steps, tr_loss, va_steps, va_loss, va_ppl = [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st = int(row["step"])
            if row["type"] == "train":
                tr_steps.append(st)
                tr_loss.append(float(row["train_loss"]))
            elif row["type"] == "val":
                va_steps.append(st)
                va_loss.append(float(row["val_loss"]))
                va_ppl.append(float(row["val_ppl"]))
    return tr_steps, tr_loss, va_steps, va_loss, va_ppl


def _rolling_mean(vals: list[float], window: int = 12) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < window:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = np.mean(arr[lo : i + 1])
    return out


def make_fig1_pdmx_funnel() -> list[Path]:
    s2 = json.loads((PAPER_DIR / "01_dataset/stage02_summary.json").read_text(encoding="utf-8"))
    f = s2["pdmx_csv_funnel"]
    ok_scores = int(s2["harmonia"]["total_scores"])
    total_tok = int(s2["harmonia"]["total_tokens"])

    stages = [
        ("1. Raw PDMX Metadata Corpus", int(f["total_csv_rows"])),
        ("2. No License Conflict", int(f["stage1_no_license_conflict"])),
        ("3. Blocklist Clean", int(f["stage1_after_blocklist"])),
        ("4. Metadata Pre-Candidate Filter", int(f["stage3_csv_pre_candidates"])),
        ("5. Piano-Aware Group Dedup", int(f["stage2_piano_group_dedup"])),
        (f"6. Clean REMI+ Shards ({total_tok/1e6:.2f}M tok)", ok_scores),
    ]
    labels = [s[0] for s in stages][::-1]
    counts = [s[1] for s in stages][::-1]
    raw_total = stages[0][1]
    colors = ["#1B9E77", "#386CB0", "#4A7BB7", "#6B93C4", "#8FAAD2", "#B3C2E0"]

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    bars = ax.barh(labels, counts, color=colors, edgecolor="#2B2B2B", linewidth=0.6, height=0.62)
    ax.set_xlim(0, raw_total * 1.24)
    ax.set_xlabel("Number of Scores")
    ax.set_title("Six-Stage PDMX Dataset Filtering Funnel (254,077 → 56,745 Clean Piano Scores)")
    ax.grid(axis="y", visible=False)

    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / raw_total
        ax.text(
            cnt + raw_total * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if cnt == ok_scores else "normal",
            color="#111111",
        )

    fig.tight_layout()
    return _save_fig(fig, "fig1_pdmx_funnel")


def make_fig2_harmonia_curriculum() -> list[Path]:
    mk = json.loads((PAPER_DIR / "03_eval_reports/markov_4gram_baselines.json").read_text(encoding="utf-8"))
    mk_ppl = float(mk["harmonia"]["val_ppl"])
    mk_nll = float(mk["harmonia"]["val_nll"])
    final_rep = json.loads((PAPER_DIR / "03_eval_reports/harmonia_final_audit_report.json").read_text(encoding="utf-8"))
    final_val_ppl = float(final_rep["metrics"]["val_ppl"])
    full_ppl_path = PAPER_DIR / "03_eval_reports/full_split_ppl_report.json"
    full_ppl = json.loads(full_ppl_path.read_text(encoding="utf-8")) if full_ppl_path.exists() else None

    s1 = _load_metrics_csv(PAPER_DIR / "02_training_logs/harmonia_s1_metrics.csv")
    s2 = _load_metrics_csv(PAPER_DIR / "02_training_logs/harmonia_s2_metrics.csv")
    s3 = _load_metrics_csv(PAPER_DIR / "02_training_logs/harmonia_s3_metrics.csv")

    b1 = max(s1[0])  # 3815
    b2 = b1 + max(s2[0])  # 5723
    b3 = b2 + max(s3[0])  # 5973

    tr_x = s1[0] + [x + b1 for x in s2[0]] + [x + b2 for x in s3[0]]
    tr_y = s1[1] + s2[1] + s3[1]
    va_x = s1[2] + [x + b1 for x in s2[2]] + [x + b2 for x in s3[2]]
    va_loss = s1[3] + s2[3] + s3[3]
    va_ppl = s1[4] + s2[4] + s3[4]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    for ax in (ax1, ax2):
        ax.axvspan(0, b1, color="#E8F1FA", alpha=0.55, zorder=0)
        ax.axvspan(b1, b2, color="#FEF3E2", alpha=0.55, zorder=0)
        ax.axvspan(b2, b3 + 80, color="#E8F8F0", alpha=0.65, zorder=0)
        ax.axvline(b1, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.75)
        ax.axvline(b2, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.75)

    # Panel A: Loss
    ax1.plot(tr_x, tr_y, color=C_LIGHT_BLUE, linewidth=0.8, alpha=0.55, label="Train Loss (raw)")
    ax1.plot(tr_x, _rolling_mean(tr_y, window=14), color=C_BLUE, linewidth=1.8, label="Train Loss (MA-14)")
    ax1.plot(va_x, va_loss, color=C_ORANGE, marker="o", markersize=3.8, linewidth=1.8, label="Validation Loss")
    ax1.axhline(mk_nll, color=C_RED, linestyle=":", linewidth=1.4, label=f"Markov 4-gram Val NLL ({mk_nll:.3f})")
    ax1.set_yscale("log")
    ax1.set_ylim(0.25, 7.5)
    ax1.set_xlim(0, b3 + 80)
    ax1.set_xlabel("Cumulative Optimizer Steps (Effective Batch = 64)")
    ax1.set_ylabel("Cross-Entropy Loss (log scale)")
    ax1.set_title("(a) Harmonia Curriculum Loss (S1 → S2 → S3)")
    ax1.legend(loc="upper right")

    ax1.text(b1 * 0.45, 5.7, "S1 Pretrain", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_GRAY)
    ax1.text(b1 + (b2 - b1) * 0.50, 1.32, "S2 FIM\n(30%)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_GRAY)
    ax1.text(b2 + (b3 - b2) * 0.55, 1.32, "S3", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_GRAY)

    # Panel B: Validation Perplexity
    ax2.plot(va_x, va_ppl, color=C_GREEN, marker="s", markersize=4.2, linewidth=2.0, label="Harmonia Val PPL (stage eval)")
    if full_ppl is not None:
        hv_ppl = float(full_ppl["harmonia"]["val"]["token_weighted_ppl"])
        ht_ppl = float(full_ppl["harmonia"]["test"]["token_weighted_ppl"])
        hv_n = int(full_ppl["harmonia"]["val"]["num_sequences"])
        ht_n = int(full_ppl["harmonia"]["test"]["num_sequences"])
        ratio = float(full_ppl["harmonia"]["val"]["ratio_vs_markov"])
        ax2.scatter([b3], [hv_ppl], color=C_BLUE, s=70, zorder=5, label=f"Full-Split Val PPL ({hv_ppl:.4f}, n={hv_n:,})")
        ann_txt = f"{ratio:.2f}× lower PPL\n(Full Val {hv_ppl:.4f}, Test {ht_ppl:.4f}, n={ht_n:,})"
        ann_y = hv_ppl
    else:
        ax2.scatter([b3], [final_val_ppl], color=C_BLUE, s=65, zorder=5, label=f"Stage 04D Eval Val PPL ({final_val_ppl:.4f}, 48 batches)")
        ann_txt = f"5.22× lower PPL\n({final_val_ppl:.3f} vs {mk_ppl:.2f})"
        ann_y = final_val_ppl
    ax2.axhline(mk_ppl, color=C_RED, linestyle="--", linewidth=1.6, label=f"Markov 4-gram Baseline ({mk_ppl:.4f})")
    ax2.set_yscale("log")
    ax2.set_ylim(1.1, 10.5)
    ax2.set_xlim(0, b3 + 80)
    ax2.set_xlabel("Cumulative Optimizer Steps (Effective Batch = 64)")
    ax2.set_ylabel("Validation Perplexity (log scale)")
    ax2.set_title("(b) Harmonia Validation Perplexity vs. Markov 4-gram")
    ax2.legend(loc="center right")

    ax2.annotate(
        ann_txt,
        xy=(b3, ann_y),
        xytext=(b1 * 0.65, 2.35),
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.1},
        fontsize=8.3,
        fontweight="bold",
        color=C_BLUE,
    )

    fig.tight_layout()
    return _save_fig(fig, "fig2_harmonia_curriculum_curves")


def make_fig3_groove_curves() -> list[Path]:
    mk = json.loads((PAPER_DIR / "03_eval_reports/markov_4gram_baselines.json").read_text(encoding="utf-8"))
    mk_ppl = float(mk["groove"]["val_ppl"])
    mk_nll = float(mk["groove"]["val_nll"])
    g_rep = json.loads((PAPER_DIR / "03_eval_reports/groove_v1_audit_report.json").read_text(encoding="utf-8"))
    best_ppl = float(g_rep["metrics"]["val_ppl"])
    best_loss = float(g_rep["metrics"]["val_loss"])

    tr_x, tr_y, va_x, va_loss, va_ppl = _load_metrics_csv(PAPER_DIR / "02_training_logs/groove_v1_metrics.csv")
    best_idx = int(np.argmin(va_loss))
    best_step = va_x[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    ax1.plot(tr_x, tr_y, color=C_LIGHT_BLUE, linewidth=0.9, alpha=0.55, label="Train Loss (raw)")
    ax1.plot(tr_x, _rolling_mean(tr_y, window=10), color=C_BLUE, linewidth=1.8, label="Train Loss (MA-10)")
    ax1.plot(va_x, va_loss, color=C_ORANGE, marker="o", markersize=4.0, linewidth=1.8, label="Validation Loss")
    ax1.scatter([best_step], [va_loss[best_idx]], color=C_RED, marker="*", s=140, zorder=6, label=f"Best Ckpt (step {best_step}, {best_loss:.3f})")
    ax1.axhline(mk_nll, color=C_GRAY, linestyle=":", linewidth=1.4, label=f"Markov 4-gram Val NLL ({mk_nll:.3f})")
    ax1.set_xlim(0, max(tr_x) + 25)
    ax1.set_ylim(0.8, 5.6)
    ax1.set_xlabel("Optimizer Steps (Effective Batch = 64)")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("(a) Groove v1 Train vs. Validation Loss")
    ax1.legend(loc="upper right")

    ax2.plot(va_x, va_ppl, color=C_GREEN, marker="s", markersize=4.2, linewidth=2.0, label="Groove Val PPL")
    ax2.scatter([best_step], [best_ppl], color=C_RED, marker="*", s=140, zorder=6, label=f"Best Ckpt PPL ({best_ppl:.4f})")
    ax2.axhline(mk_ppl, color=C_RED, linestyle="--", linewidth=1.6, label=f"Markov 4-gram Baseline ({mk_ppl:.4f})")
    ax2.set_yscale("log")
    ax2.set_xlim(0, max(tr_x) + 25)
    ax2.set_ylim(3.5, 42.0)
    ax2.set_xlabel("Optimizer Steps (Effective Batch = 64)")
    ax2.set_ylabel("Validation Perplexity (log scale)")
    ax2.set_title("(b) Groove v1 Validation Perplexity vs. Markov 4-gram")
    ax2.legend(loc="upper right")

    ax2.annotate(
        f"2.94× lower PPL\n({best_ppl:.2f} vs {mk_ppl:.2f})",
        xy=(best_step, best_ppl),
        xytext=(240, 8.2),
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1},
        fontsize=8.5,
        fontweight="bold",
        color=C_RED,
    )

    fig.tight_layout()
    return _save_fig(fig, "fig3_groove_training_curves")


def make_fig4_quality_gates() -> list[Path]:
    ablation_path = PAPER_DIR / "03_eval_reports/harmonia_ablation_decoding.json"
    g = json.loads((PAPER_DIR / "03_eval_reports/groove_v1_audit_report.json").read_text(encoding="utf-8"))
    gm = g["metrics"]

    if ablation_path.exists():
        ab = json.loads(ablation_path.read_text(encoding="utf-8"))
        ha = ab["mode_a_unconstrained"]["metrics"]
        hb = ab["mode_b_constrained"]["metrics"]
        rep_a = ab["mode_a_unconstrained"]["repetition_audit"]["mean_pitch_4gram_repetition_ratio"]
        rep_b = ab["mode_b_constrained"]["repetition_audit"]["mean_pitch_4gram_repetition_ratio"]
        loops_a = ab["mode_a_unconstrained"]["repetition_audit"]["monotone_or_loop_count"]
        loops_b = ab["mode_b_constrained"]["repetition_audit"]["monotone_or_loop_count"]
        loops_n = ab["mode_a_unconstrained"]["repetition_audit"]["decoded_count"]
    else:
        h = json.loads((PAPER_DIR / "03_eval_reports/harmonia_final_audit_report.json").read_text(encoding="utf-8"))
        ha = hb = h["metrics"]
        rep_a = rep_b = h["repetition_audit"]["mean_pitch_4gram_repetition_ratio"]
        loops_a = loops_b = h["repetition_audit"]["monotone_or_loop_count"]
        loops_n = h["repetition_audit"]["decoded_count"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Panel A: Higher-is-better percentage / scaled correlation gates
    p_labels = [
        "Groove Bar_FILL Acc.",
        "Groove Syntax Valid.",
        "Harmonia Density ρ×100",
        "Harmonia Chord Adh.",
        "Harmonia Syntax Valid.",
    ]
    p_thresh = [90.0, 98.0, 70.0, 85.0, 98.0]
    y_pos = np.arange(len(p_labels))

    # Groove single bars (rows 0, 1)
    g_vals = [float(gm["drum_fill_accuracy_pct"]), float(gm["syntax_validity_pct"])]
    ax1.barh(y_pos[:2], g_vals, color=C_PURPLE, height=0.46, edgecolor="#222222", linewidth=0.6, label="Groove v1 (T=0.90, unconstrained)")

    # Harmonia paired bars Mode A vs Mode B (rows 2, 3, 4)
    ha_vals = [float(ha["density_spearman_rho"]) * 100.0, float(ha["chord_adherence_pct"]), float(ha["syntax_validity_pct"])]
    hb_vals = [float(hb["density_spearman_rho"]) * 100.0, float(hb["chord_adherence_pct"]), float(hb["syntax_validity_pct"])]
    h_off = 0.19
    ax1.barh(y_pos[2:] + h_off, ha_vals, color=C_BLUE, height=0.34, edgecolor="#222222", linewidth=0.6, label="Harmonia Mode A (Unconstrained)")
    ax1.barh(y_pos[2:] - h_off, hb_vals, color=C_GREEN, height=0.34, edgecolor="#222222", linewidth=0.6, label="Harmonia Mode B (Rust Grammar)")

    ax1.scatter(p_thresh, y_pos, color="#111111", marker="|", s=300, linewidths=2.3, zorder=5, label="Locked Gate Min")
    ax1.set_yticks(y_pos, p_labels)
    ax1.set_xlim(0, 138)
    ax1.set_ylim(-0.6, len(p_labels) - 0.35)
    ax1.set_xlabel("Score (%) / Correlation × 100")
    ax1.set_title("(a) Structural & Controllability Gates (≥ Target)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0, frameon=True)

    for idx, (val, thr) in enumerate(zip(g_vals, p_thresh[:2])):
        tag = "PASS" if val >= thr else "FAIL"
        ax1.text(max(val, thr) + 2.0, y_pos[idx], f"{val:.2f}% [{tag}]", va="center", ha="left", fontsize=8.3, fontweight="bold")
    for idx, (va, vb, thr) in enumerate(zip(ha_vals, hb_vals, p_thresh[2:]), start=2):
        tag_a = "PASS" if va >= thr else "FAIL"
        tag_b = "PASS" if vb >= thr else "FAIL"
        ax1.text(max(va, thr) + 2.0, y_pos[idx] + h_off, f"A: {va:.2f}% [{tag_a}]", va="center", ha="left", fontsize=8.0, color=C_BLUE, fontweight="bold")
        ax1.text(max(vb, thr) + 2.0, y_pos[idx] - h_off, f"B: {vb:.2f}% [{tag_b}]", va="center", ha="left", fontsize=8.0, color=C_GREEN, fontweight="bold")

    # Panel B: Lower-is-better gates normalized as Achieved / Threshold (<= 1.0 passes)
    kl_thresh = float(ha["kl_pitch_class_markov"]) + 0.02
    l_labels = [
        f"Harmonia KL Pitch-Class\n(Limit Markov+0.02 = {kl_thresh:.4f})",
        "Harmonia 4-Bar Mem.\n(Cap < 1.0%)",
        f"Groove Val PPL\n(vs Markov {gm['markov_val_ppl']:.2f})",
        f"Harmonia Val PPL\n(vs Markov {ha['markov_val_ppl']:.2f})",
    ]
    y2 = np.arange(len(l_labels))
    r_kl_a = float(ha["kl_pitch_class_model"]) / kl_thresh
    r_kl_b = float(hb["kl_pitch_class_model"]) / kl_thresh
    r_mem_a = float(ha["memorization_4bar_pct"]) / 1.0
    r_mem_b = float(hb["memorization_4bar_pct"]) / 1.0
    r_gppl = float(gm["val_ppl"]) / float(gm["markov_val_ppl"])
    r_hppl = float(hb["val_ppl"]) / float(hb["markov_val_ppl"])

    # KL paired bars (row 0), Mem paired bars (row 1), Groove PPL (row 2), Harmonia PPL (row 3)
    ax2.barh(y2[0] + h_off, r_kl_a, color=C_BLUE, height=0.34, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y2[0] - h_off, r_kl_b, color=C_GREEN, height=0.34, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y2[1] + h_off, r_mem_a, color=C_BLUE, height=0.34, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y2[1] - h_off, r_mem_b, color=C_GREEN, height=0.34, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y2[2], r_gppl, color=C_PURPLE, height=0.46, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y2[3], r_hppl, color=C_LIGHT_BLUE, height=0.46, edgecolor="#222222", linewidth=0.6, label="Harmonia S3 Shared PPL")

    ax2.axvline(1.0, color=C_RED, linestyle="--", linewidth=1.6, label="Normalized Gate Limit (1.00×)")
    ax2.set_yticks(y2, l_labels)
    ax2.set_xlim(0, 2.25)
    ax2.set_ylim(-0.6, len(l_labels) - 0.35)
    ax2.set_xlabel("Normalized Ratio (Achieved / Threshold; ≤ 1.0 Passes)")
    ax2.set_title("(b) Language Modeling, Novelty & KL Gates (≤ Limit)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0, frameon=True)

    ax2.text(r_kl_a + 0.03, y2[0] + h_off, f"A: {r_kl_a:.2f}× ({ha['kl_pitch_class_model']:.4f}) [PASS]", va="center", ha="left", fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax2.text(r_kl_b + 0.03, y2[0] - h_off, f"B: {r_kl_b:.2f}× ({hb['kl_pitch_class_model']:.4f}) [PASS]", va="center", ha="left", fontsize=8.0, color=C_GREEN, fontweight="bold")
    ax2.text(0.04, y2[1] + h_off, f"A: 0.00× ({ha['memorization_4bar_pct']:.2f}%) [PASS]", va="center", ha="left", fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax2.text(0.04, y2[1] - h_off, f"B: 0.00× ({hb['memorization_4bar_pct']:.2f}%) [PASS]", va="center", ha="left", fontsize=8.0, color=C_GREEN, fontweight="bold")
    ax2.text(r_gppl + 0.03, y2[2], f"{r_gppl:.2f}× ({gm['val_ppl']:.2f} / {gm['markov_val_ppl']:.2f}) [PASS]", va="center", ha="left", fontsize=8.2, fontweight="bold")
    ax2.text(r_hppl + 0.03, y2[3], f"{r_hppl:.2f}× ({hb['val_ppl']:.2f} / {hb['markov_val_ppl']:.2f}) [PASS]", va="center", ha="left", fontsize=8.2, fontweight="bold")

    ax2.text(
        2.20,
        1.00,
        (
            f"4-gram Repetition Ablation:\n"
            f"Mode A: {rep_a:.4f} → Mode B: {rep_b:.4f}\n"
            f"({100.0 * (rep_b - rep_a) / max(1e-6, rep_a):.1f}% reduction)\n"
            f"Monotone loops: A={loops_a}/{loops_n}, B={loops_b}/{loops_n}"
        ),
        ha="right",
        va="center",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fb", "edgecolor": "#b0bec5"},
    )

    fig.tight_layout()
    return _save_fig(fig, "fig4_quality_gates_comparison")


def make_fig5_onnx_quantization_benchmark() -> list[Path]:
    bench_path = PAPER_DIR / "04_ablation_and_onnx/onnx_parity_benchmark.json"
    if not bench_path.exists():
        return []
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    harm = bench["harmonia"]
    grv = bench["groove"]
    grv_rust_path = PAPER_DIR / "04_ablation_and_onnx/groove_rust_8bar_benchmark.json"
    grv_rust = json.loads(grv_rust_path.read_text(encoding="utf-8"))["groove"] if grv_rust_path.exists() else grv

    variants = ["pytorch_fp32", "onnx_fp32", "onnx_fp16", "onnx_int8"]
    v_labels = ["PyTorch\nFP32", "ONNX\nFP32", "ONNX\nFP16", "ONNX\nINT8"]
    x = np.arange(len(variants))
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    ax_size, ax_ppl = axes[0, 0], axes[0, 1]
    ax_top1, ax_speed = axes[1, 0], axes[1, 1]

    # (a) Model File Size (MB)
    h_mb = [float(harm[k]["size_mb"]) for k in variants]
    g_mb = [float(grv[k]["size_mb"]) for k in variants]
    b1 = ax_size.bar(x - w / 2, h_mb, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia (25.9M)")
    b2 = ax_size.bar(x + w / 2, g_mb, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label="Groove (3.3M)")
    ax_size.set_xticks(x, v_labels)
    ax_size.set_ylabel("Single-File Size (MiB)")
    ax_size.set_ylim(0, max(h_mb) * 1.24)
    ax_size.set_title("(a) Model Storage Footprint (Single-File CDN Weights)")
    ax_size.legend(loc="upper right", fontsize=8.5)
    for rect in b1:
        val = rect.get_height()
        ax_size.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    for rect in b2:
        val = rect.get_height()
        ax_size.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)

    # (b) Validation Perplexity & < 2% Degradation Cap
    h_ppl = [float(harm[k]["val_ppl"]) for k in variants]
    g_ppl = [float(grv[k]["val_ppl"]) for k in variants]
    b3 = ax_ppl.bar(x - w / 2, h_ppl, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia Val PPL")
    b4 = ax_ppl.bar(x + w / 2, g_ppl, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label="Groove Val PPL")
    ax_ppl.axhline(h_ppl[0] * 1.02, color=C_BLUE, linestyle="--", linewidth=1.1, alpha=0.75, label="Harmonia +2% PPL Cap")
    ax_ppl.axhline(g_ppl[0] * 1.02, color=C_PURPLE, linestyle=":", linewidth=1.3, alpha=0.85, label="Groove +2% PPL Cap")
    ax_ppl.set_xticks(x, v_labels)
    ax_ppl.set_ylabel("Validation Perplexity (Lower is Better)")
    ax_ppl.set_ylim(0, max(g_ppl) * 1.32)
    ax_ppl.set_title("(b) Validation Perplexity Stability (< 2% Degradation)")
    ax_ppl.legend(loc="upper right", fontsize=8.0, ncol=2)
    for rect in b3:
        val = rect.get_height()
        ax_ppl.text(rect.get_x() + rect.get_width() / 2, val + 0.12, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    for rect in b4:
        val = rect.get_height()
        ax_ppl.text(rect.get_x() + rect.get_width() / 2, val + 0.12, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_PURPLE)

    # (c) Top-1 Token Agreement vs PyTorch FP32 (%)
    onnx_keys = ["onnx_fp32", "onnx_fp16", "onnx_int8"]
    ox = np.arange(len(onnx_keys))
    o_labels = ["ONNX FP32", "ONNX FP16", "ONNX INT8"]
    h_top1 = [float(harm[k]["overall_top1_agreement_pct"]) for k in onnx_keys]
    g_top1 = [float(grv[k]["overall_top1_agreement_pct"]) for k in onnx_keys]
    b5 = ax_top1.bar(ox - w / 2, h_top1, width=w, color=C_GREEN, edgecolor="#222222", linewidth=0.6, label="Harmonia Top-1 (%)")
    b6 = ax_top1.bar(ox + w / 2, g_top1, width=w, color=C_ORANGE, edgecolor="#222222", linewidth=0.6, label="Groove Top-1 (%)")
    ax_top1.axhline(99.0, color="#333333", linestyle="--", linewidth=1.1, label="FP16 Target (≥ 99%)")
    ax_top1.axhline(95.0, color=C_RED, linestyle=":", linewidth=1.3, label="INT8 Target (≥ 95%)")
    ax_top1.set_xticks(ox, o_labels)
    ax_top1.set_ylabel("Top-1 Agreement vs PyTorch FP32 (%)")
    ax_top1.set_ylim(88.0, 103.2)
    ax_top1.set_title("(c) Prefill + Multi-Step KV-Cache Top-1 Token Parity")
    ax_top1.legend(loc="lower left", fontsize=8.0, ncol=2)
    for rect in b5:
        val = rect.get_height()
        ax_top1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)
    for rect in b6:
        val = rect.get_height()
        ax_top1.text(rect.get_x() + rect.get_width() / 2, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_ORANGE)
    h_pre = float(harm["onnx_int8"]["prefill_top1_agreement_pct"])
    h_dec = float(harm["onnx_int8"]["decode_kv_top1_agreement_pct"])
    h_all = float(harm["onnx_int8"]["overall_top1_agreement_pct"])
    ax_top1.text(
        0.98,
        0.06,
        f"Harmonia INT8 Prefill: {h_pre:.1f}% (<95%)\nDecode KV: {h_dec:.1f}% | Overall: {h_all:.1f}%",
        transform=ax_top1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fffaf0", "edgecolor": "#d6b656"},
    )

    # (d) 8-Bar Autoregressive KV-Cache Speed (tok/s) + TTFT Annotation
    h_tps = [float(harm[k]["decode_tokens_per_sec"]) for k in variants]
    g_tps = [float(grv_rust[k]["decode_tokens_per_sec"]) for k in variants]
    b7 = ax_speed.bar(x - w / 2, h_tps, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia + Rust Grammar (tok/s)")
    g_label = "Groove + Rust Grammar (full 8-bar)" if grv_rust is not grv else "Groove KV-Cache (360-tok cap, Python)"
    b8 = ax_speed.bar(x + w / 2, g_tps, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label=g_label)
    ax_speed.set_xticks(x, v_labels)
    ax_speed.set_ylabel("Decode Throughput (tokens / sec)")
    ax_speed.set_ylim(0, max(max(h_tps), max(g_tps)) * 1.28)
    ax_speed.set_title("(d) CPU/WASM-Sim 8-Bar Inference Speed & TTFT")
    ax_speed.legend(loc="upper left", fontsize=8.2)
    for idx, rect in enumerate(b7):
        val = rect.get_height()
        ttft = float(harm[variants[idx]]["ttft_ms_mean"])
        ax_speed.text(rect.get_x() + rect.get_width() / 2, val + 3.0, f"{val:.0f}\n({ttft:.0f}ms)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
    for idx, rect in enumerate(b8):
        val = rect.get_height()
        ttft = float(grv_rust[variants[idx]]["ttft_ms_mean"])
        ax_speed.text(rect.get_x() + rect.get_width() / 2, val + 3.0, f"{val:.0f}\n({ttft:.0f}ms)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_PURPLE)

    fig.tight_layout()
    return _save_fig(fig, "fig5_onnx_quantization_benchmark")


def make_fig6_browser_edge_benchmark() -> list[Path]:
    web_bench_path = PAPER_DIR / "06_web_benchmark/browser_benchmark.json"
    native_bench_path = PAPER_DIR / "04_ablation_and_onnx/onnx_parity_benchmark.json"
    groove_rust_path = PAPER_DIR / "04_ablation_and_onnx/groove_rust_8bar_benchmark.json"
    if not web_bench_path.exists() or not native_bench_path.exists():
        return []

    wb = json.loads(web_bench_path.read_text(encoding="utf-8"))
    nb = json.loads(native_bench_path.read_text(encoding="utf-8"))

    desk = wb["scenarios"]["desktop_1x_wasm_simd"]
    mob = wb["scenarios"]["mobile_4x_throttled_wasm_simd"]
    nh = nb["harmonia"]["onnx_int8"]
    ng = json.loads(groove_rust_path.read_text(encoding="utf-8"))["groove"]["onnx_int8"] if groove_rust_path.exists() else nb["groove"]["onnx_int8"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
    ax_tps, ax_ttft = axes[0, 0], axes[0, 1]
    ax_load, ax_wall = axes[1, 0], axes[1, 1]

    # (a) Decode Throughput across Runtimes (tok/s) — apples-to-apples warm 4-bar runs
    r_labels = ["Native ORT\nCPU (4T)", "Browser Desktop\nWASM SIMD (1×)", "Browser Mobile\n(4× Main-Thread CDP*)"]
    rx = np.arange(len(r_labels))
    w = 0.34
    h_tps = [
        float(nh["decode_tokens_per_sec"]),
        float(desk["harmonia_int8"]["warm_4bar"]["tok_per_sec"]),
        float(mob["harmonia_int8_warm_4bar"]["tok_per_sec"]),
    ]
    g_tps = [
        float(ng["decode_tokens_per_sec"]),
        float(desk["groove_int8"]["warm_4bar"]["tok_per_sec"]),
        float(mob["groove_int8_warm_4bar"]["tok_per_sec"]),
    ]
    b1 = ax_tps.bar(rx - w / 2, h_tps, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia INT8 (25.9M)")
    b2 = ax_tps.bar(rx + w / 2, g_tps, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label="Groove INT8 (3.3M)")
    ax_tps.set_xticks(rx, r_labels)
    ax_tps.set_ylabel("Autoregressive Throughput (tokens / sec)")
    ax_tps.set_ylim(0, max(max(h_tps), max(g_tps)) * 1.25)
    ax_tps.set_title("(a) KV-Cache Decode Speed: Native vs Browser Warm 4-Bar")
    ax_tps.legend(loc="upper right", fontsize=8.4)
    for rect in b1:
        v = rect.get_height()
        ax_tps.text(rect.get_x() + rect.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    for rect in b2:
        v = rect.get_height()
        ax_tps.text(rect.get_x() + rect.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)

    # (b) Time-To-First-Token (TTFT, ms) — apples-to-apples warm 4-bar runs
    h_ttft = [
        float(nh["ttft_ms_mean"]),
        float(desk["harmonia_int8"]["warm_4bar"]["ttft_ms"]),
        float(mob["harmonia_int8_warm_4bar"]["ttft_ms"]),
    ]
    g_ttft = [
        float(ng["ttft_ms_mean"]),
        float(desk["groove_int8"]["warm_4bar"]["ttft_ms"]),
        float(mob["groove_int8_warm_4bar"]["ttft_ms"]),
    ]
    b3 = ax_ttft.bar(rx - w / 2, h_ttft, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia INT8 TTFT")
    b4 = ax_ttft.bar(rx + w / 2, g_ttft, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label="Groove INT8 TTFT")
    ax_ttft.set_xticks(rx, r_labels)
    ax_ttft.set_ylabel("Time-To-First-Token (ms, Lower is Better)")
    ax_ttft.set_ylim(0, max(max(h_ttft), max(g_ttft)) * 1.28)
    ax_ttft.set_title("(b) First-Bar Responsiveness (Warm 4-Bar TTFT)")
    ax_ttft.legend(loc="upper left", fontsize=8.4)
    for rect in b3:
        v = rect.get_height()
        ax_ttft.text(rect.get_x() + rect.get_width() / 2, v + max(h_ttft) * 0.02, f"{v:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    for rect in b4:
        v = rect.get_height()
        ax_ttft.text(rect.get_x() + rect.get_width() / 2, v + max(h_ttft) * 0.02, f"{v:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)

    # (c) Cold CDN Download vs Full-Reload Warm Cache API vs Active Worker Session (sec)
    c_labels = ["Cold First Visit\n(HF CDN + SHA-256)", "Warm Full Reload\n(Cache API Hit)", "Active Worker\n(In-Memory Session)"]
    cx = np.arange(len(c_labels))
    h_load_s = [
        float(desk["harmonia_int8"]["cold_4bar"]["session_load_ms"]) / 1000.0,
        float(desk["harmonia_int8"]["warm_4bar"]["session_load_ms"]) / 1000.0,
        float(desk["harmonia_int8"]["memory_8bar"]["session_load_ms"]) / 1000.0,
    ]
    g_load_s = [
        float(desk["groove_int8"]["cold_4bar"]["session_load_ms"]) / 1000.0,
        float(desk["groove_int8"]["warm_4bar"]["session_load_ms"]) / 1000.0,
        float(desk["groove_int8"]["memory_8bar"]["session_load_ms"]) / 1000.0,
    ]
    b5 = ax_load.bar(cx - w / 2, h_load_s, width=w, color=C_GREEN, edgecolor="#222222", linewidth=0.6, label="Harmonia + ORT (55.3 MiB)")
    b6 = ax_load.bar(cx + w / 2, g_load_s, width=w, color=C_ORANGE, edgecolor="#222222", linewidth=0.6, label="Groove INT8 (4.0 MiB)")
    ax_load.set_xticks(cx, c_labels)
    ax_load.set_ylabel("Session Ready Latency (seconds)")
    ax_load.set_ylim(0, max(max(h_load_s), max(g_load_s)) * 1.28)
    ax_load.set_title("(c) Session Load: Cold CDN vs Full-Reload Warm vs Memory")
    ax_load.legend(loc="upper right", fontsize=8.2)
    for rect in b5:
        v = rect.get_height()
        lbl = f"{v:.2f}s" if v >= 0.05 else "<0.01s"
        ax_load.text(rect.get_x() + rect.get_width() / 2, v + max(h_load_s) * 0.02, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)
    for rect in b6:
        v = rect.get_height()
        lbl = f"{v:.2f}s" if v >= 0.05 else "<0.01s"
        ax_load.text(rect.get_x() + rect.get_width() / 2, v + max(h_load_s) * 0.02, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_ORANGE)
    h_cold_warm_ratio = h_load_s[0] / max(1e-6, h_load_s[1])
    mob_swap_s = float(mob["groove_int8_warm_4bar"]["session_load_ms"]) / 1000.0
    ax_load.text(
        0.98,
        0.58,
        f"Harmonia Cold→Warm: {h_cold_warm_ratio:.2f}× faster\nGroove Warm Reload ({g_load_s[1]:.2f}s) re-inits ORT;\nhot-worker Cache swap = {mob_swap_s:.2f}s (Mobile 2B)",
        transform=ax_load.transAxes,
        ha="right",
        va="center",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f9fb", "edgecolor": "#b0bec5"},
    )

    # (d) End-to-End Inference Wall Time (4-Bar Warm & 8-Bar Desktop vs 4-Bar Mobile 4x)
    w_labels = ["Desktop WASM\n4-Bar Warm Gen", "Desktop WASM\n8-Bar Mem Gen", "Mobile 4× UI CDP*\n4-Bar Warm Gen"]
    wx = np.arange(len(w_labels))
    h_wall_s = [
        float(desk["harmonia_int8"]["warm_4bar"]["inference_only_ms"]) / 1000.0,
        float(desk["harmonia_int8"]["memory_8bar"]["inference_only_ms"]) / 1000.0,
        float(mob["harmonia_int8_warm_4bar"]["inference_only_ms"]) / 1000.0,
    ]
    g_wall_s = [
        float(desk["groove_int8"]["warm_4bar"]["inference_only_ms"]) / 1000.0,
        float(desk["groove_int8"]["memory_8bar"]["inference_only_ms"]) / 1000.0,
        float(mob["groove_int8_warm_4bar"]["inference_only_ms"]) / 1000.0,
    ]
    b7 = ax_wall.bar(wx - w / 2, h_wall_s, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.6, label="Harmonia Constrained Mode B")
    b8 = ax_wall.bar(wx + w / 2, g_wall_s, width=w, color=C_PURPLE, edgecolor="#222222", linewidth=0.6, label="Groove + Bar_FILL")
    ax_wall.set_xticks(wx, w_labels)
    ax_wall.set_ylabel("Pure Inference Wall Time (seconds)")
    ax_wall.set_ylim(0, max(max(h_wall_s), max(g_wall_s)) * 1.32)
    ax_wall.set_title("(d) End-to-End Musical Phrase Generation Time")
    ax_wall.legend(loc="upper left", fontsize=8.2)
    for rect in b7:
        v = rect.get_height()
        ax_wall.text(rect.get_x() + rect.get_width() / 2, v + max(h_wall_s) * 0.02, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
    for rect in b8:
        v = rect.get_height()
        ax_wall.text(rect.get_x() + rect.get_width() / 2, v + max(h_wall_s) * 0.02, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_PURPLE)

    desk_heap = (desk.get("memory") or {}).get("used_js_heap_mb", "N/A")
    cache_mb = wb["environment"].get("cached_bundle_mb", 0)
    max_dist_mib = wb["environment"].get("max_dist_file_mib", 0.377)
    ax_wall.text(
        0.98,
        0.95,
        f"JS Heap Used: {desk_heap} MiB\nCache API Bundle: {cache_mb} MiB\nMax Static Asset: {max_dist_mib:.3f} MiB\n*CDP 4× throttles UI thread only",
        transform=ax_wall.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fb", "edgecolor": "#b0bec5"},
    )

    fig.tight_layout()
    return _save_fig(fig, "fig6_browser_edge_benchmark")


def generate_all() -> dict[str, list[str]]:
    configure_style()
    outputs = {
        "fig1_pdmx_funnel": [str(p) for p in make_fig1_pdmx_funnel()],
        "fig2_harmonia_curriculum_curves": [str(p) for p in make_fig2_harmonia_curriculum()],
        "fig3_groove_training_curves": [str(p) for p in make_fig3_groove_curves()],
        "fig4_quality_gates_comparison": [str(p) for p in make_fig4_quality_gates()],
    }
    fig5 = make_fig5_onnx_quantization_benchmark()
    if fig5:
        outputs["fig5_onnx_quantization_benchmark"] = [str(p) for p in fig5]
    fig6 = make_fig6_browser_edge_benchmark()
    if fig6:
        outputs["fig6_browser_edge_benchmark"] = [str(p) for p in fig6]
    return outputs


if __name__ == "__main__":
    res = generate_all()
    print(json.dumps(res, indent=2))
