"""10-seed zero-leakage evaluator, paired bootstrap tests, and robustness stress tests.

Author: Zaryab Rahman
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from lbyl.config import BENCHMARK_ORDER, BENCHMARK_REGISTRY, EvalConfig
from lbyl.evaluation.conformal import compute_ece, fit_crc_threshold, platt_calibrate_to_acc
from lbyl.utils import load_pickle, zscore_fit_transform

logger = logging.getLogger(__name__)


def _build_repe_probe(n_components: int, c_reg: float = 0.05) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_components, random_state=42),
        LogisticRegression(C=c_reg, max_iter=1000, class_weight="balanced"),
    )


def load_model_bundles(cache_dir: Path, model_key: str) -> Dict[str, Dict[str, Any]]:
    """Load and structure all cached oracle pickle records for `model_key`."""
    bundles: Dict[str, Dict[str, Any]] = {}
    cache_files = sorted(
        p for p in Path(cache_dir).iterdir()
        if p.name.startswith(model_key) and p.suffix == ".pkl"
    )

    for path in cache_files:
        raw = load_pickle(path)
        recs = list(raw.values())
        if not recs:
            continue
        bname = recs[0]["meta"]["dataset"]
        if bname not in BENCHMARK_REGISTRY:
            continue

        bmeta = BENCHMARK_REGISTRY[bname]
        rep_ls = sorted(recs[0]["causal"]["cos_blur"].keys())
        l75, l85 = rep_ls[-3], rep_ls[-2]
        fb_key = bmeta.fallback_key

        fast_ok = np.array([int(r["routes"]["fast"]["correct"]) for r in recs])
        fb_ok = np.array([int(r["routes"][fb_key]["correct"]) for r in recs])
        fast_ms = np.array([float(r["routes"]["fast"]["latency_ms"]) for r in recs])
        fb_ms = np.array([float(r["routes"][fb_key]["latency_ms"]) for r in recs])
        blind_ms = np.array([float(r["causal"]["blind_ms"]) for r in recs])
        blur_ms = np.array([float(r["causal"]["blur_ms"]) for r in recs])

        f_ent = np.array([float(r["blackbox"]["first_tok_entropy"]) for r in recs])
        s_ent = np.array([float(r["blackbox"]["mean_seq_entropy"]) for r in recs])

        # Automatically switch to mean_seq_entropy if token 0 is a deterministic template token
        if f_ent.std() < 1e-5:
            logger.info(
                "[%s/%s] Constant 1st-token entropy detected -> using mean_seq_entropy as fair Softmax baseline.",
                model_key,
                bname,
            )
            u_soft_fair = s_ent
            u_marg_fair = s_ent
            conf_soft_raw = 1.0 - s_ent
        else:
            u_soft_fair = f_ent
            u_marg_fair = np.array(
                [
                    1.0 - max(r["blackbox"]["option_probs"])
                    if r["blackbox"]["option_probs"]
                    else float(r["blackbox"]["first_tok_entropy"])
                    for r in recs
                ]
            )
            conf_soft_raw = np.array(
                [
                    max(r["blackbox"]["option_probs"])
                    if r["blackbox"]["option_probs"]
                    else float(r["blackbox"]["first_tok_maxprob"])
                    for r in recs
                ]
            )

        route_stats = {
            rk: {
                "acc": float(np.mean([r["routes"][rk]["correct"] for r in recs])),
                "ms": float(np.mean([r["routes"][rk]["latency_ms"] for r in recs])),
            }
            for rk in ("fast", "cot", "zoom", "gdino", "highres")
            if rk in recs[0]["routes"]
        }

        attn_layers_sorted = sorted(recs[0]["audit"]["layers"].keys())
        attn_abl = {
            "sinks_removed_per_layer": {
                l: float(np.mean([r["audit"]["layers"][l]["n_sinks_removed"] for r in recs]))
                for l in attn_layers_sorted
            }
        }

        bundles[bname] = {
            "N": len(recs),
            "fb_key": fb_key,
            "fb_name": bmeta.fallback_label,
            "rep_layers": rep_ls,
            "l75": l75,
            "l85": l85,
            "y_err": 1 - fast_ok,
            "fast_ok": fast_ok,
            "fb_ok": fb_ok,
            "fast_ms": fast_ms,
            "fb_ms": fb_ms,
            "blind_ms": blind_ms,
            "audit_ms": blind_ms + blur_ms,
            "u_verb": np.array([1.0 - float(r["blackbox"]["verbalized_conf"]) for r in recs]),
            "conf_verb": np.array([float(r["blackbox"]["verbalized_conf"]) for r in recs]),
            "react_called": np.array([int(r["blackbox"]["react_called_tool"]) for r in recs]),
            "u_vit": np.array([float(r["audit"]["vit_only_entropy"] or 0.0) for r in recs]),
            "u_soft": u_soft_fair,
            "u_marg": u_marg_fair,
            "conf_soft": conf_soft_raw,
            "cos_blind": {l: np.array([float(r["causal"]["cos_blind"][l]) for r in recs]) for l in rep_ls},
            "cos_blur": {l: np.array([float(r["causal"]["cos_blur"][l]) for r in recs]) for l in rep_ls},
            "X_rep": np.stack(
                [np.concatenate([r["h_img_key"][l75], r["h_img_key"][l85]]).astype(np.float32) for r in recs]
            ),
            "route_stats": route_stats,
            "attn_abl": attn_abl,
        }

    return bundles


def evaluate_model_10seed(
    bundles: Dict[str, Dict[str, Any]],
    cfg: EvalConfig,
) -> Dict[str, Dict[str, Any]]:
    """Run strict 10-seed zero-leakage evaluation (AUROC, ECE, Brier, TCER, Pareto, Split CRC)."""
    eval_results: Dict[str, Dict[str, Any]] = {}
    fpr_grid = np.linspace(0.0, 1.0, 101)
    route_fracs = np.linspace(0.0, 1.0, 11)
    method_keys = ("verb", "vit", "soft", "zero", "zlat", "full")
    alphas = cfg.crc_alphas

    for bname in BENCHMARK_ORDER:
        if bname not in bundles:
            continue
        b = bundles[bname]
        y, fast_ok, fb_ok = b["y_err"], b["fast_ok"], b["fb_ok"]
        l75, l85 = b["l75"], b["l85"]
        u_blind_avg = 0.5 * (b["cos_blind"][l75] + b["cos_blind"][l85])
        u_blur_avg = 0.5 * (b["cos_blur"][l75] + b["cos_blur"][l85])

        sss = StratifiedShuffleSplit(n_splits=cfg.n_seeds, train_size=cfg.cal_frac, random_state=42)
        seed_auroc: Dict[str, List[float]] = {m: [] for m in method_keys}
        seed_auprc: Dict[str, List[float]] = {m: [] for m in method_keys}
        seed_ece: Dict[str, List[float]] = {
            m: [] for m in ("verb_raw", "soft_raw", "soft_cal", "zero_cal", "zlat_cal", "full_cal")
        }
        seed_brier: Dict[str, List[float]] = {m: [] for m in ("soft_cal", "zlat_cal", "full_cal")}
        seed_tcer30: Dict[str, List[float]] = {m: [] for m in ("rand",) + method_keys}
        seed_acc30: Dict[str, List[float]] = {m: [] for m in ("rand",) + method_keys}
        seed_tprs: Dict[str, List[np.ndarray]] = {m: [] for m in method_keys}
        seed_pareto: Dict[str, Dict[str, List[List[float]]]] = {
            m: {"acc": [], "lat": []} for m in ("rand", "soft", "zlat", "fast_aud")
        }
        seed_react: Dict[str, List[float]] = {"acc": [], "lat": [], "rate": []}
        seed_crc: Dict[str, Dict[float, Dict[str, List[float]]]] = {
            m: {a: {"afr": [], "call_rate": []} for a in alphas} for m in ("soft", "zlat", "full")
        }
        abl_keys = ("vit", "verb", "blind_only", "blur_only", "soft", "zero", "zlat", "full")
        seed_abl: Dict[str, List[float]] = {k: [] for k in abl_keys}

        for s_idx, (cal_idx, te_idx) in enumerate(sss.split(np.zeros(len(y)), y)):
            y_cal, y_te = y[cal_idx], y[te_idx]
            fok_cal, fok_te, bok_te = fast_ok[cal_idx], fast_ok[te_idx], fb_ok[te_idx]

            s_cal, s_te = zscore_fit_transform(b["u_soft"][cal_idx], b["u_soft"][te_idx])
            m_cal, m_te = zscore_fit_transform(b["u_marg"][cal_idx], b["u_marg"][te_idx])
            bl_cal, bl_te = zscore_fit_transform(u_blind_avg[cal_idx], u_blind_avg[te_idx])
            br_cal, br_te = zscore_fit_transform(u_blur_avg[cal_idx], u_blur_avg[te_idx])
            c_cal, c_te = 0.5 * bl_cal + 0.5 * br_cal, 0.5 * bl_te + 0.5 * br_te

            # Fit PCA-32 RepE probe strictly on D_cal; nested 5-fold OOF on D_cal for unbiased CRC
            nc = min(cfg.pca_components, max(4, len(cal_idx) // 3), b["X_rep"].shape[1])
            pipe_full = _build_repe_probe(nc, cfg.probe_c).fit(b["X_rep"][cal_idx], y_cal)
            r_te_raw = pipe_full.predict_proba(b["X_rep"][te_idx])[:, 1]

            n_splits_in = min(5, int(y_cal.sum()), int((1 - y_cal).sum()))
            skf_in = StratifiedKFold(n_splits=n_splits_in, shuffle=True, random_state=s_idx)
            r_cal_oof = np.zeros(len(cal_idx))
            for itr, iva in skf_in.split(b["X_rep"][cal_idx], y_cal):
                pi = _build_repe_probe(min(nc, len(itr) - 2), cfg.probe_c)
                pi.fit(b["X_rep"][cal_idx][itr], y_cal[itr])
                r_cal_oof[iva] = pi.predict_proba(b["X_rep"][cal_idx][iva])[:, 1]
            r_cal, r_te = zscore_fit_transform(r_cal_oof, r_te_raw)

            sc_cal = {
                "verb": b["u_verb"][cal_idx],
                "vit": b["u_vit"][cal_idx],
                "soft": s_cal,
                "zero": 0.65 * m_cal + 0.35 * c_cal,
                "zlat": 0.60 * s_cal + 0.40 * r_cal,
                "full": 0.45 * m_cal + 0.25 * c_cal + 0.30 * r_cal,
                "fast_aud": 0.45 * m_cal + 0.25 * bl_cal + 0.30 * r_cal,
            }
            sc_te = {
                "verb": b["u_verb"][te_idx],
                "vit": b["u_vit"][te_idx],
                "soft": s_te,
                "zero": 0.65 * m_te + 0.35 * c_te,
                "zlat": 0.60 * s_te + 0.40 * r_te,
                "full": 0.45 * m_te + 0.25 * c_te + 0.30 * r_te,
                "fast_aud": 0.45 * m_te + 0.25 * bl_te + 0.30 * r_te,
            }

            for m in method_keys:
                seed_auroc[m].append(float(roc_auc_score(y_te, sc_te[m])))
                seed_auprc[m].append(float(average_precision_score(y_te, sc_te[m])))
                fpr, tpr, _ = roc_curve(y_te, sc_te[m])
                seed_tprs[m].append(np.interp(fpr_grid, fpr, tpr))

            for ak, asc in (
                ("vit", sc_te["vit"]),
                ("verb", sc_te["verb"]),
                ("blind_only", bl_te),
                ("blur_only", br_te),
                ("soft", sc_te["soft"]),
                ("zero", sc_te["zero"]),
                ("zlat", sc_te["zlat"]),
                ("full", sc_te["full"]),
            ):
                seed_abl[ak].append(float(roc_auc_score(y_te, asc)))

            p_sf = platt_calibrate_to_acc(sc_cal["soft"], fok_cal, sc_te["soft"])
            p_zr = platt_calibrate_to_acc(sc_cal["zero"], fok_cal, sc_te["zero"])
            p_zl = platt_calibrate_to_acc(sc_cal["zlat"], fok_cal, sc_te["zlat"])
            p_fl = platt_calibrate_to_acc(sc_cal["full"], fok_cal, sc_te["full"])

            seed_ece["verb_raw"].append(compute_ece(b["conf_verb"][te_idx], fok_te))
            seed_ece["soft_raw"].append(compute_ece(b["conf_soft"][te_idx], fok_te))
            seed_ece["soft_cal"].append(compute_ece(p_sf, fok_te))
            seed_ece["zero_cal"].append(compute_ece(p_zr, fok_te))
            seed_ece["zlat_cal"].append(compute_ece(p_zl, fok_te))
            seed_ece["full_cal"].append(compute_ece(p_fl, fok_te))

            seed_brier["soft_cal"].append(float(brier_score_loss(fok_te, p_sf)))
            seed_brier["zlat_cal"].append(float(brier_score_loss(fok_te, p_zl)))
            seed_brier["full_cal"].append(float(brier_score_loss(fok_te, p_fl)))

            k30 = max(1, int(round(0.30 * len(te_idx))))
            fms_te, bms_te, blms_te = b["fast_ms"][te_idx], b["fb_ms"][te_idx], b["blind_ms"][te_idx]
            for m in method_keys:
                flagged = np.zeros(len(te_idx), dtype=bool)
                flagged[np.argsort(-sc_te[m])[:k30]] = True
                seed_acc30[m].append(float(np.mean(np.where(flagged, bok_te, fok_te))))
                seed_tcer30[m].append(float(np.mean(y_te[flagged])))

            rng = np.random.RandomState(100 + s_idx)
            r_flag = np.zeros(len(te_idx), dtype=bool)
            r_flag[rng.choice(len(te_idx), k30, replace=False)] = True
            seed_acc30["rand"].append(float(np.mean(np.where(r_flag, bok_te, fok_te))))
            seed_tcer30["rand"].append(float(np.mean(y_te[r_flag])))

            rc = b["react_called"][te_idx].astype(bool)
            seed_react["acc"].append(float(np.mean(np.where(rc, bok_te, fok_te))))
            seed_react["lat"].append(float(np.mean(fms_te + np.where(rc, bms_te, 0.0))))
            seed_react["rate"].append(float(rc.mean()))

            # Honest deployment Pareto frontiers (includes audit latency)
            for m, extra_overhead in (("soft", 0.0), ("zlat", 0.1), ("fast_aud", blms_te)):
                accs_f, lats_f = [], []
                for frac in route_fracs:
                    kf = int(round(frac * len(te_idx)))
                    fl = np.zeros(len(te_idx), dtype=bool)
                    if kf > 0:
                        fl[np.argsort(-sc_te[m])[:kf]] = True
                    accs_f.append(float(100.0 * np.mean(np.where(fl, bok_te, fok_te))))
                    lats_f.append(float(np.mean(fms_te + extra_overhead + np.where(fl, bms_te, 0.0))))
                seed_pareto[m]["acc"].append(accs_f)
                seed_pareto[m]["lat"].append(lats_f)

            ra, rl = [], []
            for frac in route_fracs:
                kf = int(round(frac * len(te_idx)))
                ra_sub = []
                for _ in range(30):
                    fl = np.zeros(len(te_idx), dtype=bool)
                    if kf > 0:
                        fl[rng.choice(len(te_idx), kf, replace=False)] = True
                    ra_sub.append(100.0 * float(np.mean(np.where(fl, bok_te, fok_te))))
                ra.append(float(np.mean(ra_sub)))
                rl.append(float(np.mean(fms_te) + frac * np.mean(bms_te)))
            seed_pareto["rand"]["acc"].append(ra)
            seed_pareto["rand"]["lat"].append(rl)

            for m in ("soft", "zlat", "full"):
                for alpha in alphas:
                    tau = fit_crc_threshold(sc_cal[m], y_cal, alpha)
                    seed_crc[m][alpha]["afr"].append(float(np.mean((sc_te[m] <= tau) & (y_te == 1))))
                    seed_crc[m][alpha]["call_rate"].append(float(np.mean(sc_te[m] > tau)))

        eval_results[bname] = {
            "N": b["N"],
            "fb_name": b["fb_name"],
            "fb_key": b["fb_key"],
            "fast_acc": float(100.0 * b["fast_ok"].mean()),
            "fb_acc": float(100.0 * b["fb_ok"].mean()),
            "blind_ms": float(b["blind_ms"].mean()),
            "audit_ms": float(b["audit_ms"].mean()),
            "auroc": {m: (float(np.mean(v)), float(np.std(v))) for m, v in seed_auroc.items()},
            "auprc": {m: (float(np.mean(v)), float(np.std(v))) for m, v in seed_auprc.items()},
            "ece": {m: (float(np.mean(v)), float(np.std(v))) for m, v in seed_ece.items()},
            "brier": {m: (float(np.mean(v)), float(np.std(v))) for m, v in seed_brier.items()},
            "acc30": {m: (float(100 * np.mean(v)), float(100 * np.std(v))) for m, v in seed_acc30.items()},
            "tcer30": {m: (float(100 * np.mean(v)), float(100 * np.std(v))) for m, v in seed_tcer30.items()},
            "roc_tpr": {m: (np.mean(v, axis=0), np.std(v, axis=0)) for m, v in seed_tprs.items()},
            "pareto": {
                m: {"acc_m": np.mean(v["acc"], axis=0), "lat_m": np.mean(v["lat"], axis=0)}
                for m, v in seed_pareto.items()
            },
            "react_pt": {k: float(np.mean(v)) for k, v in seed_react.items()},
            "crc": {
                m: {
                    a: {k: (float(np.mean(vv)), float(np.std(vv))) for k, vv in d.items()}
                    for a, d in amap.items()
                }
                for m, amap in seed_crc.items()
            },
            "abl": {k: (float(np.mean(v)), float(np.std(v))) for k, v in seed_abl.items()},
            "depth_auc": {
                l: float(roc_auc_score(y, 0.5 * (b["cos_blind"][l] + b["cos_blur"][l])))
                for l in b["rep_layers"]
            },
        }

    return eval_results


def run_paired_bootstrap(
    bundles: Dict[str, Dict[str, Any]],
    cfg: EvalConfig,
) -> Dict[str, Dict[str, Tuple[float, float, float, float]]]:
    """Run 1,000-resample paired bootstrap significance tests (5-fold OOF vs Fair Softmax)."""
    rng = np.random.RandomState(42)
    results: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {}
    py_all, ps_all, pfl_all, pzl_all = [], [], [], []

    for bname in BENCHMARK_ORDER:
        if bname not in bundles:
            continue
        b = bundles[bname]
        y, l75, l85 = b["y_err"], b["l75"], b["l85"]
        u_soft, u_marg = b["u_soft"], b["u_marg"]
        u_caus = 0.5 * (0.5 * (b["cos_blind"][l75] + b["cos_blind"][l85])) + 0.5 * (
            0.5 * (b["cos_blur"][l75] + b["cos_blur"][l85])
        )
        x_rep = b["X_rep"]

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_fl, oof_zl = np.zeros(len(y)), np.zeros(len(y))
        for tr, va in skf.split(x_rep, y):
            pipe = _build_repe_probe(min(cfg.pca_components, len(tr) - 2), cfg.probe_c)
            pipe.fit(x_rep[tr], y[tr])
            r_va = pipe.predict_proba(x_rep[va])[:, 1]
            _, s_z = zscore_fit_transform(u_soft[tr], u_soft[va])
            _, m_z = zscore_fit_transform(u_marg[tr], u_marg[va])
            _, c_z = zscore_fit_transform(u_caus[tr], u_caus[va])
            r_z = (r_va - r_va.mean()) / (r_va.std() + 1e-8)
            oof_fl[va] = 0.45 * m_z + 0.25 * c_z + 0.30 * r_z
            oof_zl[va] = 0.60 * s_z + 0.40 * r_z

        results[bname] = {}
        for label, sc in (("Ours-Full", oof_fl), ("Ours-ZeroLat", oof_zl)):
            diffs = []
            for _ in range(cfg.n_bootstrap):
                idx = rng.randint(0, len(y), size=len(y))
                if len(np.unique(y[idx])) < 2:
                    continue
                diffs.append(roc_auc_score(y[idx], sc[idx]) - roc_auc_score(y[idx], u_soft[idx]))
            d_arr = np.asarray(diffs)
            results[bname][label] = (
                float(d_arr.mean()),
                float(np.percentile(d_arr, 2.5)),
                float(np.percentile(d_arr, 97.5)),
                float(np.mean(d_arr <= 0.0)),
            )

        py_all.append(y)
        ps_all.append((u_soft - u_soft.mean()) / (u_soft.std() + 1e-8))
        pfl_all.append((oof_fl - oof_fl.mean()) / (oof_fl.std() + 1e-8))
        pzl_all.append((oof_zl - oof_zl.mean()) / (oof_zl.std() + 1e-8))

    py, ps, pfl, pzl = map(np.concatenate, (py_all, ps_all, pfl_all, pzl_all))
    results["POOLED"] = {}
    for label, sc in (("Ours-Full", pfl), ("Ours-ZeroLat", pzl)):
        diffs = np.array(
            [
                roc_auc_score(py[idx], sc[idx]) - roc_auc_score(py[idx], ps[idx])
                for idx in (rng.randint(0, len(py), len(py)) for _ in range(cfg.n_bootstrap))
            ]
        )
        results["POOLED"][label] = (
            float(diffs.mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)),
            float(np.mean(diffs <= 0.0)),
        )

    return results


def run_stress_tests(
    bundles: Dict[str, Dict[str, Any]],
    cfg: EvalConfig,
) -> Dict[str, Any]:
    """Run OOD Leave-One-Benchmark-Out (LOBO) transfer, PCA-dim sweep, and calibration-size sweep."""
    active = [b for b in BENCHMARK_ORDER if b in bundles]
    report: Dict[str, Any] = {"lobo": {}, "pca_sweep": {}, "cal_sweep": {}}

    # 1. Zero-Shot OOD Leave-One-Benchmark-Out (LOBO) RepE transfer
    if len(active) >= 2:
        for target in active:
            x_tr = np.concatenate([bundles[b]["X_rep"] for b in active if b != target], axis=0)
            y_tr = np.concatenate([bundles[b]["y_err"] for b in active if b != target], axis=0)
            pipe = _build_repe_probe(cfg.pca_components, cfg.probe_c).fit(x_tr, y_tr)

            bt = bundles[target]
            l75, l85 = bt["l75"], bt["l85"]
            p_ood = pipe.predict_proba(bt["X_rep"])[:, 1]
            u_blind = 0.5 * (bt["cos_blind"][l75] + bt["cos_blind"][l85])
            u_blur = 0.5 * (bt["cos_blur"][l75] + bt["cos_blur"][l85])

            s_z = (bt["u_soft"] - bt["u_soft"].mean()) / (bt["u_soft"].std() + 1e-8)
            c_z = 0.5 * (u_blind - u_blind.mean()) / (u_blind.std() + 1e-8) + 0.5 * (
                u_blur - u_blur.mean()
            ) / (u_blur.std() + 1e-8)
            r_z = (p_ood - p_ood.mean()) / (p_ood.std() + 1e-8)

            report["lobo"][target] = {
                "softmax": float(roc_auc_score(bt["y_err"], bt["u_soft"])),
                "zero_train": float(roc_auc_score(bt["y_err"], 0.65 * s_z + 0.35 * c_z)),
                "ood_repe_only": float(roc_auc_score(bt["y_err"], p_ood)),
                "ood_full": float(roc_auc_score(bt["y_err"], 0.45 * s_z + 0.25 * c_z + 0.30 * r_z)),
            }

    # 2. PCA Dimensionality Sweep
    for k in (8, 16, 32, 64):
        macro_aucs = []
        for bname in active:
            b = bundles[bname]
            y, l75, l85 = b["y_err"], b["l75"], b["l85"]
            u_caus = 0.5 * (b["cos_blind"][l75] + b["cos_blind"][l85]) + 0.5 * (
                b["cos_blur"][l75] + b["cos_blur"][l85]
            )
            sss = StratifiedShuffleSplit(n_splits=5, train_size=cfg.cal_frac, random_state=42)
            fold_aucs = []
            for tr, te in sss.split(np.zeros(len(y)), y):
                _, m_te = zscore_fit_transform(b["u_marg"][tr], b["u_marg"][te])
                _, c_te = zscore_fit_transform(u_caus[tr], u_caus[te])
                pipe = _build_repe_probe(min(k, len(tr) - 2), cfg.probe_c).fit(b["X_rep"][tr], y[tr])
                _, r_te = zscore_fit_transform(
                    pipe.predict_proba(b["X_rep"][tr])[:, 1],
                    pipe.predict_proba(b["X_rep"][te])[:, 1],
                )
                fold_aucs.append(float(roc_auc_score(y[te], 0.45 * m_te + 0.25 * c_te + 0.30 * r_te)))
            macro_aucs.append(float(np.mean(fold_aucs)))
        report["pca_sweep"][k] = float(np.mean(macro_aucs))

    # 3. Calibration Split Fraction Sweep (CRC stability)
    for cf in (0.15, 0.25, 0.35, 0.50):
        afrs, aucs_c = [], []
        for bname in active:
            b = bundles[bname]
            y, l75, l85 = b["y_err"], b["l75"], b["l85"]
            u_caus = 0.5 * (b["cos_blind"][l75] + b["cos_blind"][l85]) + 0.5 * (
                b["cos_blur"][l75] + b["cos_blur"][l85]
            )
            sss = StratifiedShuffleSplit(n_splits=5, train_size=cf, random_state=42)
            for tr, te in sss.split(np.zeros(len(y)), y):
                m_tr, m_te = zscore_fit_transform(b["u_marg"][tr], b["u_marg"][te])
                c_tr, c_te = zscore_fit_transform(u_caus[tr], u_caus[te])
                u_tr, u_te = 0.65 * m_tr + 0.35 * c_tr, 0.65 * m_te + 0.35 * c_te
                tau = fit_crc_threshold(u_tr, y[tr], alpha=0.10)
                afrs.append(float(np.mean((u_te <= tau) & (y[te] == 1))))
                aucs_c.append(float(roc_auc_score(y[te], u_te)))
        report["cal_sweep"][cf] = {"auroc": float(np.mean(aucs_c)), "crc_afr": float(np.mean(afrs))}

    return report
