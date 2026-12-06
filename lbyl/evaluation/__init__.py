"""Calibration, Split Conformal Risk Control, and zero-leakage evaluation suite.

Author: Zaryab Rahman
"""

from lbyl.evaluation.conformal import compute_ece, fit_crc_threshold, platt_calibrate_to_acc
from lbyl.evaluation.evaluator import (
    evaluate_model_10seed,
    load_model_bundles,
    run_paired_bootstrap,
    run_stress_tests,
)

__all__ = [
    "compute_ece",
    "fit_crc_threshold",
    "platt_calibrate_to_acc",
    "load_model_bundles",
    "evaluate_model_10seed",
    "run_paired_bootstrap",
    "run_stress_tests",
]
