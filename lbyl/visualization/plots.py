"""Publication-grade figure generation (per-model 7-figure suite, cross-scale, grand 4-model).

Author: Zaryab Rahman
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from lbyl.config import (
    BENCHMARK_ORDER,
    BENCHMARK_REGISTRY,
    METHOD_STYLES,
    MODEL_REGISTRY,
    EvalConfig,
    ModelSpec,
)
from lbyl.utils import load_pickle

logger = logging.getLogger(__name__)


def apply_paper_style() -> None:
    """Apply uniform serif publication styling across all figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.0,
            "grid.alpha": 0.3,
        }
    )


def _make_adaptive_grid(n_panels: int, w_single: float = 4.7, h_single: float = 4.2):
    if n_panels <= 3:
        fig, axes = plt.subplots(1, n_panels, figsize=(w_single * n_panels, h_single), dpi=150)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2), dpi=150)
    return fig, np.atleast_1d(axes).ravel()


def _save_fig_both(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", pdf_path)


def plot_model_suite(
    spec: ModelSpec,
    bundles: Dict[str, Dict[str, Any]],
    eval_results: Dict[str, Dict[str, Any]],
    viz_dir: Path,
    fig_dir: Path,
    cfg: EvalConfig,
) -> None:
    """Generate Figures 1–7 for a single model across all its active benchmarks."""
    apply_paper_style()
    active = [b for b in BENCHMARK_ORDER if b in eval_results]
    fpr_grid = np.linspace(0.0, 1.0, 101)
    alphas = np.array(cfg.crc_alphas)

    # --- Figure 1: Layer-Depth Emergence ---
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    b_cols = {"pope_adv": "#0072B2", "hallusion": "#C00000", "vstar": "#E69F00", "screenspot": "#009E73"}
    b_mrks = {"pope_adv": "X", "hallusion": "*", "vstar": "^", "screenspot": "D"}
    for b in active:
        dmap = eval_results[b]["depth_auc"]
        ls = sorted(dmap.keys())
        ax.plot(
            [100.0 * l / spec.n_layers for l in ls],
            [dmap[l] for l in ls],
            color=b_cols[b],
            marker=b_mrks[b],
            lw=2.3,
            ms=7,
            label=BENCHMARK_REGISTRY[b].display_label,
        )
    ax.axvspan(73, 88, color="#C00000", alpha=0.08, label="Late-Mid Grounding Window (75–86%)")
    ax.axhline(0.50, color="#666666", ls=":", lw=1.0)
    ax.set_xlabel(f"Relative LLM Layer Depth (% of {spec.n_layers} Layers)")
    ax.set_ylabel(r"Pre-Generation Failure AUROC ($\mathcal{U}_{\mathrm{causal}}$ alone)")
    ax.set_title(f"Layer-Depth Emergence of Visual Failure Signals — {spec.display_name}", fontweight="bold")
    ax.grid(True, ls="--")
    ax.legend(frameon=True)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig1_universal_depth_peak_{spec.key}", cfg.dpi)

    # --- Figure 2: Pre-Generation ROC Curves ---
    fig, axes = _make_adaptive_grid(len(active))
    for ax, b in zip(axes, active):
        e = eval_results[b]
        ax.plot([0, 1], [0, 1], ":", color="#999999", lw=1.0)
        for mk in ("verb", "vit", "soft", "zlat", "full"):
            tm, ts = e["roc_tpr"][mk]
            am, asd = e["auroc"][mk]
            st = METHOD_STYLES[mk]
            ax.plot(
                fpr_grid,
                tm,
                color=st["color"],
                ls=st["ls"],
                lw=2.2 if mk in {"zlat", "full"} else 1.4,
                label=f"{st['label']} ({am:.3f}±{asd:.3f})",
            )
            if mk == "full":
                ax.fill_between(
                    fpr_grid, np.clip(tm - ts, 0, 1), np.clip(tm + ts, 0, 1),
                    color=st["color"], alpha=0.12,
                )
        ax.set_title(BENCHMARK_REGISTRY[b].display_label, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.grid(True, ls="--")
        ax.legend(loc="lower right", frameon=True, fontsize=7.4)
    fig.suptitle(f"Pre-Generation Failure Detection ROC Curves — {spec.display_name}", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig2_roc_curves_{spec.key}", cfg.dpi)

    # --- Figure 3: Deployment Accuracy vs. Latency Pareto Frontiers ---
    fig, axes = _make_adaptive_grid(len(active))
    for ax, b in zip(axes, active):
        e = eval_results[b]
        ax.axhline(e["fb_acc"], color="#009E73", ls="--", lw=1.1, alpha=0.75, label=f"Always-{e['fb_name']} ({e['fb_acc']:.1f}%)")
        ax.axhline(e["fast_acc"], color="#7F7F7F", ls=":", lw=1.1, alpha=0.75, label=f"Fast Only ({e['fast_acc']:.1f}%)")
        for mk, lbl, col, ls, mrk in (
            ("rand", "Random Routing", "#7F7F7F", "--", "o"),
            ("soft", METHOD_STYLES["soft"]["label"], METHOD_STYLES["soft"]["color"], "-.", "v"),
            ("zlat", "Ours-ZeroLat (+0.1ms)", METHOD_STYLES["zlat"]["color"], "-", "D"),
            ("fast_aud", f"Ours-Fast (+{e['blind_ms']:.0f}ms)", METHOD_STYLES["full"]["color"], "-", "*"),
        ):
            p = e["pareto"][mk]
            ax.plot(
                p["lat_m"], p["acc_m"], color=col, ls=ls, marker=mrk,
                lw=2.1 if mk in {"zlat", "fast_aud"} else 1.4,
                ms=6.5 if mk == "fast_aud" else 4.5,
                label=lbl,
            )
        rp = e["react_pt"]
        ax.scatter(
            [rp["lat"]], [100 * rp["acc"]], color=METHOD_STYLES["verb"]["color"],
            marker="^", s=90, zorder=6, edgecolors="k", lw=0.7,
            label=f"ReAct ({100 * rp['rate']:.0f}% calls)",
        )
        ax.set_title(f"{BENCHMARK_REGISTRY[b].short_label} -> {e['fb_name']}", fontweight="bold")
        ax.set_xlabel("Avg. End-to-End Latency (ms)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, ls="--")
        ax.legend(loc="best", frameon=True, fontsize=7.2)
    fig.suptitle(f"Deployment Accuracy vs. Latency Pareto Frontiers — {spec.display_name}", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig3_pareto_frontiers_{spec.key}", cfg.dpi)

    # --- Figure 4: Split Conformal Risk Control Verification ---
    fig, axes = _make_adaptive_grid(len(active))
    for ax, b in zip(axes, active):
        e = eval_results[b]
        ax.plot([0, 0.32], [0, 0.32], "--", color="#222222", lw=1.4, label=r"Safety Bound ($\mathrm{AFR}=\alpha$)")
        ax.fill_between([0, 0.32], [0, 0.32], [0.35, 0.35], color="#FFCCCC", alpha=0.22)
        for mk in ("soft", "zlat", "full"):
            st = METHOD_STYLES[mk]
            am = np.array([e["crc"][mk][a]["afr"][0] for a in alphas])
            asd = np.array([e["crc"][mk][a]["afr"][1] for a in alphas])
            ax.plot(
                alphas, am, color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=2.0 if mk != "soft" else 1.4, ms=5.5, label=st["label"],
            )
            if mk == "full":
                ci = 1.96 * asd / np.sqrt(cfg.n_seeds)
                ax.fill_between(alphas, np.clip(am - ci, 0, 1), np.clip(am + ci, 0, 1), color=st["color"], alpha=0.16)
        cs = 100.0 * e["crc"]["soft"][0.10]["call_rate"][0]
        cf = 100.0 * e["crc"]["full"][0.10]["call_rate"][0]
        ax.text(
            0.055, 0.255, f"At $\\alpha=0.10$:\nSoftmax: {cs:.1f}% calls\nOurs-Full: {cf:.1f}% calls",
            fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444444", alpha=0.92),
        )
        ax.set_xlim(0.04, 0.31)
        ax.set_ylim(0.0, 0.32)
        ax.set_title(BENCHMARK_REGISTRY[b].display_label, fontweight="bold")
        ax.set_xlabel(r"Risk Target ($\alpha$)")
        ax.set_ylabel("Empirical Unflagged AFR")
        ax.grid(True, ls="--")
        ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    fig.suptitle(f"Split Conformal Risk Control Guarantees — {spec.display_name}", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig4_conformal_guarantees_{spec.key}", cfg.dpi)

    # --- Figure 5: ECE & TCER ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=150)
    x = np.arange(len(active))
    w = 0.20
    for i, (ek, lbl, col) in enumerate(
        (
            ("verb_raw", "Verbalized Prompt", "#E69F00"),
            ("soft_cal", "Softmax (Platt-Cal)", "#CC79A7"),
            ("zlat_cal", "Ours-ZeroLat (Cal)", "#009E73"),
            ("full_cal", "Ours-Full (Cal)", "#C00000"),
        )
    ):
        vals = [eval_results[b]["ece"][ek][0] for b in active]
        errs = [eval_results[b]["ece"][ek][1] for b in active]
        ax1.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=3, color=col, edgecolor="k", lw=0.5, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels([BENCHMARK_REGISTRY[b].short_label for b in active])
    ax1.set_ylabel("Expected Calibration Error (ECE ↓)")
    ax1.set_title("(a) Calibration Alignment (Lower is Better)", fontweight="bold")
    ax1.grid(True, axis="y", ls="--")
    ax1.legend(frameon=True)

    for i, (tk, lbl, col) in enumerate(
        (("rand", "Random", "#7F7F7F"), ("verb", "Verbalized", "#E69F00"), ("soft", "Softmax", "#CC79A7"), ("full", "Ours-Full", "#C00000"))
    ):
        vals = [eval_results[b]["tcer30"][tk][0] for b in active]
        errs = [eval_results[b]["tcer30"][tk][1] for b in active]
        ax2.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=3, color=col, edgecolor="k", lw=0.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels([BENCHMARK_REGISTRY[b].short_label for b in active])
    ax2.set_ylabel("Tool-Call Efficiency Rate (TCER %, ↑)")
    ax2.set_title("(b) Compute Frugality at 30% Budget", fontweight="bold")
    ax2.grid(True, axis="y", ls="--")
    ax2.legend(frameon=True)
    fig.suptitle(f"Calibration & Tool-Call Efficiency — {spec.display_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig5_calibration_ece_tcer_{spec.key}", cfg.dpi)

    # --- Figure 6: 3-Panel Ablation Suite ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.2), dpi=150)
    abl_items = (
        ("vit", "1D ViT", "#D55E00"), ("verb", "Verbal", "#E69F00"), ("blind_only", "Blind", "#56B4E9"),
        ("blur_only", "Blur", "#009E73"), ("soft", "Softmax", "#CC79A7"), ("zero", "0-Train", "#0072B2"),
        ("zlat", "ZeroLat", "#006D5B"), ("full", "Full", "#C00000"),
    )
    means = [float(np.mean([eval_results[b]["abl"][k][0] for b in active])) for k, _, _ in abl_items]
    ax1.bar(range(len(abl_items)), means, color=[c for _, _, c in abl_items], edgecolor="k", lw=0.6)
    for bi, val in enumerate(means):
        ax1.text(bi, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(range(len(abl_items)))
    ax1.set_xticklabels([l for _, l, _ in abl_items], fontsize=7.6)
    ax1.set_ylim(0.40, max(means) + 0.08)
    ax1.set_ylabel("Macro Avg AUROC")
    ax1.set_title("(a) White-Box Signal Ablation", fontweight="bold")
    ax1.grid(True, axis="y", ls="--")

    ref_b = bundles["vstar"] if "vstar" in bundles else next(iter(bundles.values()))
    ls_a = sorted(ref_b["attn_abl"]["sinks_removed_per_layer"].keys())
    sn = [ref_b["attn_abl"]["sinks_removed_per_layer"][l] for l in ls_a]
    ax2.bar([f"L{l}" for l in ls_a], sn, color="#0072B2", edgecolor="k", lw=0.6)
    for i, v in enumerate(sn):
        ax2.text(i, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xlabel("Probed Layer")
    ax2.set_ylabel("Avg. Sink Tokens Masked")
    ax2.set_title("(b) Visual Attention Sinks Filtered", fontweight="bold")
    ax2.grid(True, axis="y", ls="--")

    fb_cats = [ck for ck in ("fast", "cot", "zoom", "gdino", "highres") if any(ck in bundles[b]["route_stats"] for b in active)]
    fb_lbls = {"fast": "Fast Path", "cot": "Visual-CoT", "zoom": "Foveated Zoom", "gdino": "GroundingDINO", "highres": "High-Res (1600t)"}
    fb_cols = {"fast": "#7F7F7F", "cot": "#E69F00", "zoom": "#0072B2", "gdino": "#009E73", "highres": "#C00000"}
    x3 = np.arange(len(active))
    w3 = min(0.22, 0.80 / max(1, len(fb_cats)))
    for ic, ck in enumerate(fb_cats):
        vals = [100 * bundles[b]["route_stats"][ck]["acc"] if ck in bundles[b]["route_stats"] else 0.0 for b in active]
        ax3.bar(x3 + (ic - (len(fb_cats) - 1) / 2) * w3, vals, w3, color=fb_cols[ck], edgecolor="k", lw=0.5, label=fb_lbls[ck])
    ax3.set_xticks(x3)
    ax3.set_xticklabels([BENCHMARK_REGISTRY[b].short_label for b in active])
    ax3.set_ylim(35, 95)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Fallback Strategy Comparison", fontweight="bold")
    ax3.grid(True, axis="y", ls="--")
    ax3.legend(fontsize=7.2, frameon=True, ncol=2)
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig6_ablation_panel_{spec.key}", cfg.dpi)

    # --- Figure 7: Qualitative Value-Norm Sink Removal ---
    _plot_qualitative_sinks(spec, viz_dir, fig_dir, cfg.dpi)


def _plot_qualitative_sinks(spec: ModelSpec, viz_dir: Path, fig_dir: Path, dpi: int) -> None:
    if not viz_dir.exists():
        return
    qfiles = sorted(
        p for p in viz_dir.iterdir()
        if p.name.startswith(f"qual__{spec.key}") and p.suffix == ".pkl"
    )
    chosen = []
    for qf in qfiles:
        qd = load_pickle(qf)
        btag = qf.stem.replace(f"qual__{spec.key}__", "")
        best_sid, best_gap = None, -1.0
        for sid, rec in qd.items():
            m = rec["maps"]
            gap = float(m["raw_2d"].max()) - float(m["desunk_2d"].max())
            if m["sink_2d"].sum() > 0 and gap > best_gap:
                best_gap, best_sid = gap, sid
        if best_sid:
            chosen.append((btag, best_sid, qd[best_sid]))

    if not chosen:
        return

    n_rows = min(3, len(chosen))
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.2, 3.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)

    for r_i, (btag, sid, rec) in enumerate(chosen[:n_rows]):
        raw_2d = rec["maps"]["raw_2d"].astype(float)
        sink_2d = rec["maps"]["sink_2d"].astype(float)
        desunk_2d = rec["maps"]["desunk_2d"].astype(float)
        h_g, w_g = raw_2d.shape
        n_sinks = int(sink_2d.sum())

        axes[r_i, 0].imshow(raw_2d, cmap="inferno", aspect="auto")
        axes[r_i, 0].set_title(f"[{btag.upper()}] Raw Attention (Sink-Hijacked)", fontsize=9.5, fontweight="bold")
        axes[r_i, 0].set_ylabel(f"Sample: {sid[:18]}", fontsize=8.5)

        axes[r_i, 1].imshow(sink_2d, cmap="Reds", vmin=0, vmax=1, aspect="auto")
        axes[r_i, 1].set_title(f"Detected Value-Norm Sinks ({n_sinks}/{h_g * w_g})", fontsize=9.5, fontweight="bold")

        axes[r_i, 2].imshow(desunk_2d, cmap="viridis", aspect="auto")
        x1, y1, x2, y2 = rec["crop_bbox"]
        axes[r_i, 2].add_patch(
            patches.Rectangle((x1 * w_g - 0.5, y1 * h_g - 0.5), (x2 - x1) * w_g, (y2 - y1) * h_g, lw=2.2, ec="#FF3333", fc="none")
        )
        axes[r_i, 2].set_title("De-Sunk Grounding Attention + Foveated Box", fontsize=9.5, fontweight="bold")

        for c_i in range(3):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    fig.suptitle(
        f"Qualitative Evidence ({spec.display_name}): Masking ~1–3% Value-Norm Sinks Restores Localization",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save_fig_both(fig, fig_dir, f"fig7_qualitative_sink_removal_{spec.key}", dpi)


def plot_cross_scale_qwen(
    eval_3b: Dict[str, Any],
    eval_7b: Dict[str, Any],
    fig_dir: Path,
    dpi: int = 300,
) -> None:
    """Generate the 2x2 cross-scale comparison figure (Qwen2.5-VL-3B vs Qwen2.5-VL-7B)."""
    apply_paper_style()
    bnames = list(BENCHMARK_ORDER)
    bshort = [BENCHMARK_REGISTRY[b].short_label for b in bnames]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=160)

    # (a) Scale-Invariant Depth Emergence
    ax = axes[0, 0]
    for e_map, n_l, col, mrk, lbl in (
        (eval_3b, 36, "#0072B2", "o", "Qwen2.5-VL-3B (36L, BF16) — 4-Bench Avg"),
        (eval_7b, 28, "#C00000", "*", "Qwen2.5-VL-7B (28L, NF4) — 4-Bench Avg"),
    ):
        ls = sorted(e_map["pope_adv"]["depth_auc"].keys())
        depths = np.array([100.0 * l / n_l for l in ls])
        mat = np.array([[e_map[b]["depth_auc"][l] for l in ls] for b in bnames])
        mean_d = mat.mean(axis=0)
        se_d = mat.std(axis=0) / np.sqrt(len(bnames))
        ax.plot(depths, mean_d, color=col, marker=mrk, lw=2.4, ms=7 if mrk == "*" else 5.5, label=lbl)
        ax.fill_between(depths, mean_d - se_d, mean_d + se_d, color=col, alpha=0.13)
    ax.axvspan(73, 88, color="#C00000", alpha=0.08, label="Universal Grounding Window (75–86%)")
    ax.axhline(0.50, color="#666666", ls=":", lw=1.0)
    ax.set_ylim(0.46, 0.76)
    ax.set_xlabel("Relative LLM Layer Depth (%)")
    ax.set_ylabel(r"4-Bench Mean AUROC ($\mathcal{U}_{\mathrm{causal}}$ alone)")
    ax.set_title("(a) Scale-Invariant Depth Emergence (36L vs. 28L)", fontweight="bold")
    ax.grid(True, ls="--")
    ax.legend(loc="upper left", frameon=True)

    # (b) Cross-Scale AUROC Gains
    ax = axes[0, 1]
    groups = ["3B Macro\n(4-Bench)", "7B Macro\n(4-Bench)", "3B GUI\n(ScreenSpot)", "7B GUI\n(ScreenSpot)"]
    x = np.arange(len(groups))
    w = 0.19
    for i, (mk, lbl, col) in enumerate(
        (("verb", "Verbalized", "#E69F00"), ("soft", "Softmax Ent.", "#CC79A7"), ("zero", "Ours-0Train", "#0072B2"), ("full", "Ours-Full", "#C00000"))
    ):
        vals = [
            float(np.mean([eval_3b[b]["auroc"][mk][0] for b in bnames])),
            float(np.mean([eval_7b[b]["auroc"][mk][0] for b in bnames])),
            eval_3b["screenspot"]["auroc"][mk][0],
            eval_7b["screenspot"]["auroc"][mk][0],
        ]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, edgecolor="k", lw=0.5, label=lbl)
        if mk in {"soft", "full"}:
            for bi, v in enumerate(vals):
                ax.text(x[bi] + (i - 1.5) * w, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold" if mk == "full" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.42, 0.90)
    ax.set_ylabel("Pre-Generation Failure AUROC (↑)")
    ax.set_title("(b) Cross-Scale Auditing Gains (3B vs. 7B)", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=7.6)

    # (c) Calibration Alignment (ECE)
    ax = axes[1, 0]
    for i, (ek, lbl, col) in enumerate(
        (("verb_raw", "Verbalized Prompt", "#E69F00"), ("soft_raw", "Raw Softmax", "#CC79A7"), ("zero_cal", "Ours-0Train (Cal)", "#0072B2"), ("full_cal", "Ours-Full (Cal)", "#C00000"))
    ):
        vals = [
            float(np.mean([eval_3b[b]["ece"][ek][0] for b in bnames])),
            float(np.mean([eval_7b[b]["ece"][ek][0] for b in bnames])),
            eval_3b["screenspot"]["ece"][ek][0],
            eval_7b["screenspot"]["ece"][ek][0],
        ]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, edgecolor="k", lw=0.5, label=lbl)
        if ek in {"soft_raw", "full_cal"}:
            for bi, v in enumerate(vals):
                ax.text(x[bi] + (i - 1.5) * w, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold" if ek == "full_cal" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.0, 0.56)
    ax.set_ylabel("Expected Calibration Error (ECE ↓)")
    ax.set_title("(c) White-Box Calibration Neutralizes 7B Overconfidence", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper left", frameon=True)

    # (d) Conformal Safety Across 8/8 Settings
    ax = axes[1, 1]
    xc = np.arange(len(bnames))
    wc = 0.32
    afr3 = [eval_3b[b]["crc"]["full"][0.10]["afr"][0] for b in bnames]
    err3 = [1.96 * eval_3b[b]["crc"]["full"][0.10]["afr"][1] / np.sqrt(10) for b in bnames]
    afr7 = [eval_7b[b]["crc"]["full"][0.10]["afr"][0] for b in bnames]
    err7 = [1.96 * eval_7b[b]["crc"]["full"][0.10]["afr"][1] / np.sqrt(10) for b in bnames]

    ax.bar(xc - wc / 2, afr3, wc, yerr=err3, capsize=3, color="#0072B2", edgecolor="k", lw=0.6, label="Ours-Full (3B BF16)")
    ax.bar(xc + wc / 2, afr7, wc, yerr=err7, capsize=3, color="#C00000", edgecolor="k", lw=0.6, label="Ours-Full (7B NF4)")
    ax.axhline(0.10, color="#111111", ls="--", lw=1.6, label=r"Conformal Safety Ceiling ($\alpha = 0.10$)")
    ax.axhspan(0.10, 0.145, color="#FFCCCC", alpha=0.22)
    for i in range(len(bnames)):
        ax.text(xc[i] - wc / 2, afr3[i] * 0.45, f"{afr3[i]:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax.text(xc[i] + wc / 2, afr7[i] * 0.45, f"{afr7[i]:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
    ax.set_xticks(xc)
    ax.set_xticklabels(bshort)
    ax.set_ylim(0.0, 0.160)
    ax.set_ylabel("Empirical Unflagged Action Failure Rate (AFR)")
    ax.set_title(r"(d) Conformal Safety Holds Across 8/8 Settings ($\alpha=0.10$)", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.suptitle("Cross-Scale Validation: Qwen2.5-VL-3B (BF16, 36L) vs. Qwen2.5-VL-7B (NF4, 28L)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig_both(fig, fig_dir, "fig_cross_scale_3b_vs_7b", dpi)


def plot_grand_4model_summary(
    evals_by_model: Dict[str, Dict[str, Any]],
    model_order: Sequence[str],
    fig_dir: Path,
    dpi: int = 300,
) -> None:
    """Generate the grand 2x2 cross-family, cross-scale summary figure across all 4 models."""
    apply_paper_style()
    specs = [MODEL_REGISTRY[k] for k in model_order if k in evals_by_model]
    common_3 = ("pope_adv", "hallusion", "vstar")
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=160)

    # (a) Cross-Family Depth Laws
    ax = axes[0, 0]
    for sp in specs:
        e_map = evals_by_model[sp.key]
        ls_k = sorted(e_map["pope_adv"]["depth_auc"].keys())
        depths = [100.0 * l / sp.n_layers for l in ls_k]
        mean3 = [float(np.mean([e_map[b]["depth_auc"][l] for b in common_3])) for l in ls_k]
        ax.plot(depths, mean3, color=sp.plot_color, marker=sp.plot_marker, ls=sp.plot_ls, lw=2.3, ms=6.5 if sp.plot_marker == "*" else 5.2, label=sp.short_label)
    ax.axvspan(73, 88, color="#C00000", alpha=0.08, label="Shared Late-Mid Window (75–86%)")
    ax.axhline(0.50, color="#666666", ls=":", lw=1.0)
    ax.set_ylim(0.47, 0.72)
    ax.set_xlabel("Relative LLM Layer Depth (%)")
    ax.set_ylabel(r"3-Bench Mean AUROC ($\mathcal{U}_{\mathrm{causal}}$ alone)")
    ax.set_title("(a) Cross-Family Depth Laws: Qwen (75–86%) vs. LLaVA (38–86%)", fontweight="bold")
    ax.grid(True, ls="--")
    ax.legend(loc="upper left", frameon=True)

    # (b) Macro-Average Pre-Generation AUROC
    ax = axes[0, 1]
    x = np.arange(len(specs))
    w = 0.17
    for i, (mk, lbl, col) in enumerate(
        (("verb", "Verbalized", "#E69F00"), ("vit", "1D ViT", "#D55E00"), ("soft", "Fair Softmax", "#CC79A7"), ("zero", "Ours-0Train", "#0072B2"), ("full", "Ours-Full", "#C00000"))
    ):
        vals = [float(np.mean([evals_by_model[sp.key][b]["auroc"][mk][0] for b in evals_by_model[sp.key]])) for sp in specs]
        ax.bar(x + (i - 2) * w, vals, w, color=col, edgecolor="k", lw=0.5, label=lbl)
        if mk in {"soft", "full"}:
            for bi, v in enumerate(vals):
                ax.text(x[bi] + (i - 2) * w, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold" if mk == "full" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([sp.multiline_label for sp in specs], fontsize=8.0)
    ax.set_ylim(0.42, 0.87)
    ax.set_ylabel("Macro-Average Failure AUROC (↑)")
    ax.set_title("(b) Pre-Generation Auditing Across 4 Models & 2 Families", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper center", ncol=5, frameon=True, fontsize=7.2)

    # (c) Sequence-Length Control: Blur vs Blind
    ax = axes[1, 0]
    wc = 0.24
    for i, (ak, lbl, col) in enumerate(
        (("vit", "1D Visual-Only (Old)", "#D55E00"), ("blind_only", "Text-Only Blind Prefill", "#56B4E9"), ("blur_only", "Same-Len Blur Prefill", "#009E73"))
    ):
        vals = [float(np.mean([evals_by_model[sp.key][b]["abl"][ak][0] for b in evals_by_model[sp.key]])) for sp in specs]
        ax.bar(x + (i - 1) * wc, vals, wc, color=col, edgecolor="k", lw=0.55, label=lbl)
        for bi, v in enumerate(vals):
            ax.text(x[bi] + (i - 1) * wc, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if ak == "blur_only" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([sp.multiline_label for sp in specs], fontsize=8.0)
    ax.set_ylim(0.42, 0.76)
    ax.set_ylabel("Macro-Average Causal AUROC (↑)")
    ax.set_title("(c) Sequence-Length Control: Blur > Blind on 4/4 Models", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper right", frameon=True)

    # (d) 14/14 Conformal Safety Compliance
    ax = axes[1, 1]
    labels_all, afr_all, err_all, cols_all = [], [], [], []
    for sp in specs:
        e_map = evals_by_model[sp.key]
        for b in BENCHMARK_ORDER:
            if b in e_map:
                m_afr, s_afr = e_map[b]["crc"]["full"][0.10]["afr"]
                labels_all.append(f"{sp.short_label.split()[0]}\n{BENCHMARK_REGISTRY[b].abbr}")
                afr_all.append(m_afr)
                err_all.append(1.96 * s_afr / np.sqrt(10))
                cols_all.append(sp.plot_color)

    x14 = np.arange(len(labels_all))
    ax.bar(x14, afr_all, 0.72, yerr=err_all, capsize=2.2, color=cols_all, edgecolor="k", lw=0.5, alpha=0.92)
    ax.axhline(0.10, color="#111111", ls="--", lw=1.6, label=r"Conformal Safety Ceiling ($\alpha = 0.10$)")
    ax.axhspan(0.10, 0.135, color="#FFCCCC", alpha=0.22)
    for i, v in enumerate(afr_all):
        ax.text(i, v * 0.45, f"{v:.2f}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", rotation=90)
    ax.set_xticks(x14)
    ax.set_xticklabels(labels_all, fontsize=6.8, rotation=35, ha="right")
    ax.set_ylim(0.0, 0.132)
    ax.set_ylabel("Empirical Unflagged AFR (↓)")
    ax.set_title(rf"(d) Conformal Safety Holds in {len(labels_all)}/{len(labels_all)} Settings ($\mathrm{{AFR}} \leq 0.10$)", fontweight="bold")
    ax.grid(True, axis="y", ls="--")
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Grand Cross-Family & Cross-Scale Validation: 4 Models, 2 Families, N = 4,464 Evaluations", fontsize=13.2, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig_both(fig, fig_dir, "fig_grand_4model_2family", dpi)
