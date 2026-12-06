"""Probability calibration (Platt scaling, ECE) and Split Conformal Risk Control (CRC).

Author: Zaryab Rahman
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def compute_ece(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute uniform-width Expected Calibration Error (ECE)."""
    conf_arr = np.clip(np.asarray(conf, dtype=float), 0.0, 1.0)
    ok_arr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf_arr >= lo) & (conf_arr <= hi if i == n_bins - 1 else conf_arr < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / len(conf_arr)) * abs(
                float(ok_arr[mask].mean()) - float(conf_arr[mask].mean())
            )
    return float(ece)


def platt_calibrate_to_acc(
    u_cal: np.ndarray,
    ok_cal: np.ndarray,
    u_test: np.ndarray,
) -> np.ndarray:
    """Fit logistic Platt calibration strictly on D_cal mapping uncertainty -> P(correct | u)."""
    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(u_cal.reshape(-1, 1), ok_cal.astype(int))
    return clf.predict_proba(u_test.reshape(-1, 1))[:, 1]


def fit_crc_threshold(
    u_cal: np.ndarray,
    err_cal: np.ndarray,
    alpha: float,
) -> float:
    """Compute Split Conformal Risk Control threshold tau_hat.

    Selects the largest tau satisfying:
        (n / (n + 1)) * E_cal[1(u <= tau and err == 1)] + 1 / (n + 1) <= alpha,
    guaranteeing finite-sample E[Unflagged Action Failure Rate] <= alpha under exchangeability.
    """
    n = len(u_cal)
    candidates = np.concatenate([[-np.inf], np.sort(np.unique(u_cal)), [np.inf]])
    best_tau = -np.inf
    for tau in candidates:
        emp_risk = float(np.mean((u_cal <= tau) & (err_cal == 1)))
        crc_bound = (n / (n + 1.0)) * emp_risk + (1.0 / (n + 1.0))
        if crc_bound <= alpha:
            best_tau = float(tau)
        else:
            break
    return float(best_tau)
