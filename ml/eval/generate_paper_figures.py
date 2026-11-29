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
    ax2.scatter([b3], [final_val_ppl], color=C_BLUE, s=65, zorder=5, label=f"Final Best Val PPL ({final_val_ppl:.4f})")
    ax2.axhline(mk_ppl, color=C_RED, linestyle="--", linewidth=1.6, label=f"Markov 4-gram Baseline ({mk_ppl:.4f})")
    ax2.set_yscale("log")
    ax2.set_ylim(1.1, 10.5)
    ax2.set_xlim(0, b3 + 80)
    ax2.set_xlabel("Cumulative Optimizer Steps (Effective Batch = 64)")
    ax2.set_ylabel("Validation Perplexity (log scale)")
    ax2.set_title("(b) Harmonia Validation Perplexity vs. Markov 4-gram")
    ax2.legend(loc="center right")

    ax2.annotate(
        f"5.22× lower PPL\n({final_val_ppl:.3f} vs {mk_ppl:.2f})",
        xy=(b3, final_val_ppl),
        xytext=(b1 * 0.85, 2.35),
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.1},
        fontsize=8.5,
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
    h = json.loads((PAPER_DIR / "03_eval_reports/harmonia_final_audit_report.json").read_text(encoding="utf-8"))
    g = json.loads((PAPER_DIR / "03_eval_reports/groove_v1_audit_report.json").read_text(encoding="utf-8"))
    hm, gm = h["metrics"], g["metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # Panel A: Higher-is-better percentage / scaled correlation gates
    p_items = [
        ("Groove Bar_FILL Acc.", float(gm["drum_fill_accuracy_pct"]), 90.0),
        ("Groove Syntax Valid.", float(gm["syntax_validity_pct"]), 98.0),
        ("Harmonia Density ρ×100", float(hm["density_spearman_rho"]) * 100.0, 70.0),
        ("Harmonia Chord Adh.", float(hm["chord_adherence_pct"]), 85.0),
        ("Harmonia Syntax Valid.", float(hm["syntax_validity_pct"]), 98.0),
    ]
    y_pos = np.arange(len(p_items))
    vals = [x[1] for x in p_items]
    thresh = [x[2] for x in p_items]
    cols = [C_GREEN if v >= t else C_ORANGE for v, t in zip(vals, thresh)]

    ax1.barh(y_pos, vals, color=cols, height=0.56, edgecolor="#222222", linewidth=0.6)
    ax1.scatter(thresh, y_pos, color="#111111", marker="|", s=260, linewidths=2.2, zorder=5, label="Locked Gate Min")
    ax1.set_yticks(y_pos, [x[0] for x in p_items])
    ax1.set_xlim(0, 134)
    ax1.set_ylim(-0.65, len(p_items) - 0.15)
    ax1.set_xlabel("Score (%) / Correlation × 100")
    ax1.set_title("(a) Structural & Controllability Gates (≥ Target)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right")

    for idx, (v, t) in enumerate(zip(vals, thresh)):
        tag = "PASS" if v >= t else "FAIL"
        x_txt = max(v, t) + 2.2
        ax1.text(x_txt, idx, f"{v:.2f}% [{tag}]", va="center", ha="left", fontsize=8.5, fontweight="bold")

    # Panel B: Lower-is-better gates normalized as Achieved / Threshold (<= 1.0 passes)
    kl_thresh = float(hm["kl_pitch_class_markov"]) + 0.02
    l_items = [
        ("Harmonia KL Pitch-Class\n(vs Markov+0.02)", float(hm["kl_pitch_class_model"]), kl_thresh, f"{hm['kl_pitch_class_model']:.4f} / {kl_thresh:.4f}"),
        ("Harmonia 4-Bar Mem.\n(Cap < 1.0%)", float(hm["memorization_4bar_pct"]), 1.0, f"{hm['memorization_4bar_pct']:.2f}% / 1.00%"),
        ("Groove Val PPL\n(vs Markov 14.58)", float(gm["val_ppl"]), float(gm["markov_val_ppl"]), f"{gm['val_ppl']:.2f} / {gm['markov_val_ppl']:.2f}"),
        ("Harmonia Val PPL\n(vs Markov 7.35)", float(hm["val_ppl"]), float(hm["markov_val_ppl"]), f"{hm['val_ppl']:.2f} / {hm['markov_val_ppl']:.2f}"),
    ]
    y2 = np.arange(len(l_items))
    ratios = [v / t for _, v, t, _ in l_items]
    cols2 = [C_GREEN if r <= 1.0 else C_ORANGE for r in ratios]

    ax2.barh(y2, ratios, color=cols2, height=0.52, edgecolor="#222222", linewidth=0.6)
    ax2.axvline(1.0, color=C_RED, linestyle="--", linewidth=1.6, label="Normalized Gate Limit (1.00×)")
    ax2.set_yticks(y2, [x[0] for x in l_items])
    ax2.set_xlim(0, 3.05)
    ax2.set_xlabel("Normalized Ratio (Achieved / Threshold; ≤ 1.0 Passes)")
    ax2.set_title("(b) Language Modeling, Novelty & KL Gates (≤ Limit)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper right")

    for idx, (r, raw_txt) in enumerate(zip(ratios, [x[3] for x in l_items])):
        tag = "PASS" if r <= 1.0 else "FAIL"
        ax2.text(r + 0.04, idx, f"{r:.2f}× ({raw_txt}) [{tag}]", va="center", ha="left", fontsize=8.2, fontweight="bold")

    fig.tight_layout()
    return _save_fig(fig, "fig4_quality_gates_comparison")


def generate_all() -> dict[str, list[str]]:
    configure_style()
    outputs = {
        "fig1_pdmx_funnel": [str(p) for p in make_fig1_pdmx_funnel()],
        "fig2_harmonia_curriculum_curves": [str(p) for p in make_fig2_harmonia_curriculum()],
        "fig3_groove_training_curves": [str(p) for p in make_fig3_groove_curves()],
        "fig4_quality_gates_comparison": [str(p) for p in make_fig4_quality_gates()],
    }
    return outputs


if __name__ == "__main__":
    res = generate_all()
    print(json.dumps(res, indent=2))
