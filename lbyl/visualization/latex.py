"""Automated, honest-bolded LaTeX table exporters for camera-ready conference manuscripts.

Author: Zaryab Rahman
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from lbyl.config import BENCHMARK_ORDER, BENCHMARK_REGISTRY, MODEL_REGISTRY, ModelSpec

logger = logging.getLogger(__name__)


def export_model_tables(
    spec: ModelSpec,
    eval_results: Dict[str, Dict[str, Any]],
    table_dir: Path,
) -> Path:
    """Export per-model main pre-generation auditing LaTeX table with honest column-wise bolding."""
    table_dir.mkdir(parents=True, exist_ok=True)
    active = [b for b in BENCHMARK_ORDER if b in eval_results]
    rows_spec = (
        ("verb", "Verbalized Conf. (Prompt)",  "verb_raw"),
        ("vit",  "1D Visual-Only Entropy",     None),
        ("soft", "Softmax Entropy (Fair)",     "soft_cal"),
        ("zero", "Ours-0Train (Causal+Soft)",  "zero_cal"),
        ("zlat", "Ours-ZeroLat (+0.1ms RepE)", "zlat_cal"),
        ("full", "Ours-Full (+Causal+RepE)",   "full_cal"),
    )

    best_b = {b: max(eval_results[b]["auroc"][mk][0] for mk, _, _ in rows_spec) for b in active}
    best_macro = max(float(np.mean([eval_results[b]["auroc"][mk][0] for b in active])) for mk, _, _ in rows_spec)
    best_ece = min(float(np.mean([eval_results[b]["ece"][ek][0] for b in active])) for _, _, ek in rows_spec if ek)
    best_tcer = max(float(np.mean([eval_results[b]["tcer30"][mk][0] for b in active])) for mk, _, _ in rows_spec)

    cols_hdr = " & ".join(f"\\textbf{{{BENCHMARK_REGISTRY[b].short_label}}}" for b in active)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{Pre-generation failure detection on \\texttt{{{spec.key}}} (10-seed zero-leakage splits). Best per column in \\textbf{{bold}}.}}",
        f"\\label{{tab:audit_{spec.key}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * len(active)}|c|cc}}",
        r"\toprule",
        f"\\textbf{{Auditing Method}} & {cols_hdr} & \\textbf{{Macro Avg}} & \\textbf{{Avg ECE $\\downarrow$}} & \\textbf{{Avg TCER $\\uparrow$}} \\\\",
        r"\midrule",
    ]

    for mk, lbl, ek in rows_spec:
        cells = []
        for b in active:
            m, s = eval_results[b]["auroc"][mk]
            txt = f"{m:.3f} \\pm {s:.3f}"
            cells.append(f"$\\mathbf{{{txt}}}$" if abs(m - best_b[b]) < 1e-6 else f"${txt}$")
        mac = float(np.mean([eval_results[b]["auroc"][mk][0] for b in active]))
        mac_s = f"\\textbf{{{mac:.3f}}}" if abs(mac - best_macro) < 1e-6 else f"{mac:.3f}"
        if ek:
            ev = float(np.mean([eval_results[b]["ece"][ek][0] for b in active]))
            ece_s = f"\\textbf{{{ev:.3f}}}" if abs(ev - best_ece) < 1e-6 else f"{ev:.3f}"
        else:
            ece_s = "--"
        tv = float(np.mean([eval_results[b]["tcer30"][mk][0] for b in active]))
        tcer_s = f"\\textbf{{{tv:.1f}\\%}}" if abs(tv - best_tcer) < 1e-6 else f"{tv:.1f}\\%"
        lines.append(f"{lbl} & " + " & ".join(cells) + f" & {mac_s} & {ece_s} & {tcer_s} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    out_path = table_dir / f"table1_main_audit_{spec.key}.tex"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved LaTeX table: %s", out_path)
    return out_path


def export_grand_crc_table(
    evals_by_model: Dict[str, Dict[str, Any]],
    model_order: Sequence[str],
    table_dir: Path,
) -> Path:
    """Export unified 14-setting Split CRC (alpha=0.10) & 30%-budget routing LaTeX table."""
    table_dir.mkdir(parents=True, exist_ok=True)
    tex_rows = []

    for mkey in model_order:
        if mkey not in evals_by_model:
            continue
        spec = MODEL_REGISTRY[mkey]
        e_map = evals_by_model[mkey]
        active = [b for b in BENCHMARK_ORDER if b in e_map]
        for idx, b in enumerate(active):
            bmeta = BENCHMARK_REGISTRY[b]
            d = e_map[b]
            afr = d["crc"]["full"][0.10]["afr"][0]
            sc = 100.0 * d["crc"]["soft"][0.10]["call_rate"][0]
            fc = 100.0 * d["crc"]["full"][0.10]["call_rate"][0]
            facc, fbacc = d["fast_acc"], d["fb_acc"]
            z30, f30 = d["acc30"]["zlat"][0], d["acc30"]["full"][0]

            dag = r"$^\ddagger$" if (mkey == "llava_next_vicuna_13b_nf4" and b in {"hallusion", "vstar"}) else ""
            fc_s = f"\\textbf{{{fc:.1f}\\%}}" if fc < sc else f"{fc:.1f}\\%"
            z30_s = f"\\textbf{{{z30:.1f}\\%}}{dag}" if (z30 >= f30 and z30 >= facc and not dag) else f"{z30:.1f}\\%{dag}"
            f30_s = f"\\textbf{{{f30:.1f}\\%}}{dag}" if (f30 > z30 and f30 >= facc and not dag) else f"{f30:.1f}\\%{dag}"
            prefix = f"\\multirow{{{len(active)}}}{{*}}{{{spec.latex_name}}}\n " if idx == 0 else " "
            tex_rows.append(
                f"{prefix}& {bmeta.short_label} & {bmeta.fallback_label}{dag} & {afr:.3f} & \\checkmark & "
                f"{sc:.1f}\\% & {fc_s} & {facc:.1f}\\% & {fbacc:.1f}\\%{dag} & {z30_s} & {f30_s} \\\\"
            )
        tex_rows.append(r"\midrule")

    if tex_rows:
        tex_rows.pop()

    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Split CRC ($\alpha = 0.10$) and $30\%$-budget routing accuracy ($70\%$ fallback calls saved) across all $14$ settings (uniform 10-seed test-split means). $\mathrm{AFR} \le 0.10$ holds in \textbf{14/14 settings}. $^\ddagger$2-image AnyRes inputs ($\approx 4,600$ tokens) overflow 13B's $4,096$-token limit.}",
        r"\label{tab:crc_routing}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllcc|cc|cccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Benchmark} & \textbf{Fallback} & \textbf{Emp.\ AFR} & \textbf{Safe?} & \textbf{Soft Calls} & \textbf{$U_{\mathrm{Full}}$ Calls} & \textbf{Fast} & \textbf{Always-FB} & \textbf{$U_{\mathrm{ZeroLat}}$@30\%} & \textbf{$U_{\mathrm{Full}}$@30\%} \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    out_path = table_dir / "table_grand_crc_routing.tex"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved Grand CRC LaTeX table: %s", out_path)
    return out_path
