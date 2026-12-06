#!/usr/bin/env python3
"""CPU Evaluation Pipeline: 10-Seed Zero-Leakage Splits, CRC, Bootstrap, Stress Tests & Plots.

Example:
    python scripts/run_evaluation.py \
        --model qwen25vl_3b_bf16 \
        --output-dir ./artifacts \
        --run-bootstrap \
        --run-stress-tests

Author: Zaryab Rahman
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lbyl.config import BENCHMARK_ORDER, MODEL_REGISTRY, EvalConfig, WorkspacePaths
from lbyl.evaluation import (
    evaluate_model_10seed,
    load_model_bundles,
    run_paired_bootstrap,
    run_stress_tests,
)
from lbyl.utils import atomic_save_pickle, configure_logging
from lbyl.visualization import export_model_tables, plot_model_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cached LBYL oracle results on CPU.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model key to evaluate.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./artifacts"))
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--cal-frac", type=float, default=0.35)
    parser.add_argument("--run-bootstrap", action="store_true", help="Run 1,000-resample paired bootstrap tests.")
    parser.add_argument("--run-stress-tests", action="store_true", help="Run LOBO OOD transfer & sensitivity sweeps.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip Matplotlib figure rendering.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging()

    spec = MODEL_REGISTRY[args.model]
    cfg = EvalConfig(n_seeds=args.n_seeds, cal_frac=args.cal_frac)
    paths = WorkspacePaths(args.output_dir)

    bundles = load_model_bundles(paths.caches, spec.key)
    if not bundles:
        raise FileNotFoundError(f"No oracle cache files found for '{spec.key}' in {paths.caches}")

    logger.info("Running %d-seed zero-leakage evaluation for %s...", cfg.n_seeds, spec.display_name)
    eval_results = evaluate_model_10seed(bundles, cfg)

    summary_path = paths.evals / f"master_eval_summary__{spec.key}.pkl"
    atomic_save_pickle(eval_results, summary_path)
    logger.info("Saved evaluation summary -> %s", summary_path)

    print("\n" + "=" * 106)
    print(f"10-SEED ZERO-LEAKAGE SUMMARY | {spec.display_name}")
    print("=" * 106)
    for b in BENCHMARK_ORDER:
        if b not in eval_results:
            continue
        e = eval_results[b]
        print(
            f"[{b.upper():<10s}] AUROC -> Soft:{e['auroc']['soft'][0]:.3f} | "
            f"0Tr:{e['auroc']['zero'][0]:.3f} | ZeroLat:{e['auroc']['zlat'][0]:.3f} | "
            f"Full:{e['auroc']['full'][0]:.3f}±{e['auroc']['full'][1]:.3f}  ||  "
            f"Brier↓: {e['brier']['soft_cal'][0]:.4f}->{e['brier']['full_cal'][0]:.4f}  ||  "
            f"CRC@0.10 AFR={e['crc']['full'][0.10]['afr'][0]:.3f}"
        )

    if args.run_bootstrap:
        print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (1,000 Resamples, 5-Fold OOF vs Fair Softmax) ===")
        boot = run_paired_bootstrap(bundles, cfg)
        for scope, methods in boot.items():
            for mlbl, (delta, lo, hi, pval) in methods.items():
                print(
                    f"  {scope.upper():<10s} | {mlbl:<12s} | ΔAUROC={delta:+.4f} | "
                    f"95% CI=[{lo:+.4f}, {hi:+.4f}] | p={pval:.4f}"
                )

    if args.run_stress_tests:
        print("\n=== ROBUSTNESS & OOD STRESS-TEST SUITE ===")
        st = run_stress_tests(bundles, cfg)
        for tgt, metrics in st["lobo"].items():
            print(
                f"  LOBO Held-out {tgt.upper():<10s} | Softmax={metrics['softmax']:.3f} | "
                f"0-Train={metrics['zero_train']:.3f} | OOD-RepE={metrics['ood_repe_only']:.3f} | "
                f"OOD-Full={metrics['ood_full']:.3f}"
            )
        print("  PCA Sweep     :", " | ".join(f"PCA-{k}={v:.3f}" for k, v in st["pca_sweep"].items()))
        print(
            "  Cal-Size Sweep:",
            " | ".join(
                f"Cal={int(100 * cf)}% -> AUROC={v['auroc']:.3f}, AFR={v['crc_afr']:.3f}"
                for cf, v in st["cal_sweep"].items()
            ),
        )

    export_model_tables(spec, eval_results, paths.tables)
    if not args.skip_plots:
        plot_model_suite(spec, bundles, eval_results, paths.viz, paths.figures, cfg)


if __name__ == "__main__":
    main()
