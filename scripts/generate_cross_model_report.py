#!/usr/bin/env python3
"""Cross-Model Synthesis: Grand 4-Model / 2-Family Figures, Brier Table & Unified CRC LaTeX Table.

Example:
    python scripts/generate_cross_model_report.py --output-dir ./artifacts

Author: Zaryab Rahman
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np

from lbyl.config import BENCHMARK_ORDER, MODEL_REGISTRY, WorkspacePaths
from lbyl.utils import configure_logging, load_pickle
from lbyl.visualization import (
    export_grand_crc_table,
    plot_cross_scale_qwen,
    plot_grand_4model_summary,
)

ALL_MODELS = (
    "qwen25vl_3b_bf16",
    "qwen25vl_7b_nf4",
    "llava_next_llama3_8b_nf4",
    "llava_next_vicuna_13b_nf4",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate cross-scale and grand 4-model paper assets.")
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts"))
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging()
    paths = WorkspacePaths(args.output_dir)

    evals_by_model: Dict[str, Dict[str, Any]] = {}
    for mkey in ALL_MODELS:
        sp = paths.evals / f"master_eval_summary__{mkey}.pkl"
        if sp.exists():
            evals_by_model[mkey] = load_pickle(sp)
        else:
            logger.warning("Missing summary for '%s' (%s); skipping.", mkey, sp)

    if not evals_by_model:
        raise FileNotFoundError(f"No master evaluation summaries found in {paths.evals}")

    # 1. Print Grand Platt-Calibrated Brier Score Summary
    print("\n" + "=" * 90)
    print("PLATT-CALIBRATED BRIER SCORES (↓) ACROSS MODELS")
    print("=" * 90)
    grand = {"soft_cal": [], "zlat_cal": [], "full_cal": []}
    for mkey, e_map in evals_by_model.items():
        active = [b for b in BENCHMARK_ORDER if b in e_map]
        ms = {k: float(np.mean([e_map[b]["brier"][k][0] for b in active])) for k in grand}
        for k in grand:
            grand[k].append(ms[k])
        print(
            f"{mkey:<26s} | Macro Brier↓ -> Soft={ms['soft_cal']:.4f} | "
            f"ZeroLat={ms['zlat_cal']:.4f} | Full={ms['full_cal']:.4f}"
        )
    print("-" * 90)
    print(
        f"{'GRAND MEAN':<26s} | Macro Brier↓ -> Soft={np.mean(grand['soft_cal']):.4f} | "
        f"ZeroLat={np.mean(grand['zlat_cal']):.4f} | Full={np.mean(grand['full_cal']):.4f}"
    )

    # 2. Cross-Scale Qwen2.5-VL (3B vs 7B) Figure
    if "qwen25vl_3b_bf16" in evals_by_model and "qwen25vl_7b_nf4" in evals_by_model:
        plot_cross_scale_qwen(
            evals_by_model["qwen25vl_3b_bf16"],
            evals_by_model["qwen25vl_7b_nf4"],
            paths.figures,
            dpi=args.dpi,
        )

    # 3. Grand 4-Model, 2-Family Summary Figure & Unified Conformal Routing Table
    plot_grand_4model_summary(evals_by_model, ALL_MODELS, paths.figures, dpi=args.dpi)
    export_grand_crc_table(evals_by_model, ALL_MODELS, paths.tables)
    logger.info("Cross-model reporting complete.")


if __name__ == "__main__":
    main()
