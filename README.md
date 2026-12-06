# Look Before You Leap: White-Box Pre-Generation Auditing and Conformal Risk-Controlled Routing for Vision-Language Models

<!-- FILL IN: Update badges with your actual arXiv ID, conference venue, and repository URL -->
[![Paper](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![Conference](https://img.shields.io/badge/Venue-Under%20Review%202026-blue.svg)](#)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Author:** Zaryab Rahman  
<!-- FILL IN: Add co-authors, affiliation(s), and contact email(s) -->
**Affiliation:** *[Institution / Lab Name]*  
**Contact:** *[your.email@institution.edu]*

---

## Abstract

<!-- FILL IN: Paste your camera-ready abstract below -->
> *[Insert Abstract Here — summarizing the motivation for pre-generation white-box hallucination/failure auditing in Vision-Language Models, value-norm attention sink removal, causal counterfactual prefill sensitivity, lightweight PCA-32 Representation Engineering (RepE) probing, Split Conformal Risk Control (CRC) finite-sample guarantees, and empirical results across 4 models, 2 architectural families, and 4 benchmarks (N = 4,464 evaluations).]*

---

## Method Overview

<!-- FILL IN: Insert your main pipeline/architecture diagram (e.g., docs/teaser.png) -->
<p align="center">
  <img src="docs/fig_overview_placeholder.png" alt="Look Before You Leap Framework Overview" width="90%">
</p>

### Core Contributions
<!-- FILL IN: Refine bullet points to match exact phrasing and numbers in your manuscript -->
1. **Value-Norm Visual Attention Sink Filtering (`lbyl/auditing/hooks.py`):** Removes high-attention, low-value-norm "trash-can" sink tokens during prefill to recover clean grounding-head localization for foveated zoom routing.
2. **Causal Counterfactual Visual Sensitivity (`lbyl/auditing/engine.py`):** Quantifies residual-stream invariance under both fast text-only blind prefills and same-token-length Gaussian-blurred counterfactuals across 9 relative transformer depths, revealing architectural depth laws across Qwen2.5-VL (75–86%) and LLaVA-NeXT (38–86%).
3. **Zero-Latency Representation Probing (`Ours-ZeroLat`, +0.1ms):** Combines fair prefill softmax uncertainty with a regularized PCA-32 linear probe over late-mid residual states—requiring zero extra forward passes at deployment.
4. **Distribution-Free Safety Guarantees (`lbyl/evaluation/conformal.py`):** Applies Split Conformal Risk Control with nested out-of-fold calibration to guarantee empirical unflagged Action Failure Rate $\mathrm{AFR} \le \alpha$ across **14/14** `(model × benchmark)` settings.

---

## Supported Models & Benchmarks

| Model Key | Architecture & Precision | Layers | Benchmarks Evaluated |
| :--- | :--- | :---: | :--- |
| `qwen25vl_3b_bf16` | Qwen2.5-VL-3B-Instruct (BF16) | 36 | POPE-Adv, HallusionBench, V*Bench, ScreenSpot |
| `qwen25vl_7b_nf4` | Qwen2.5-VL-7B-Instruct (NF4) | 28 | POPE-Adv, HallusionBench, V*Bench, ScreenSpot |
| `llava_next_llama3_8b_nf4` | LLaVA-NeXT-Llama3-8B (NF4) | 32 | POPE-Adv, HallusionBench, V*Bench |
| `llava_next_vicuna_13b_nf4` | LLaVA-NeXT-Vicuna-13B (NF4) | 40 | POPE-Adv, HallusionBench, V*Bench |

---

## Installation

```bash
git clone https://github.com/<your-username>/look-before-you-leap.git
cd look-before-you-leap

conda create -n lbyl python=3.10 -y
conda activate lbyl

pip install -e .
# Or install directly via requirements.txt:
# pip install -r requirements.txt
```

> **Hardware Requirements:** Oracle cache extraction requires a single CUDA GPU with $\ge 24\text{ GB}$ VRAM (e.g., NVIDIA L4 / RTX 3090 / A100). All downstream evaluation, conformal calibration, bootstrap testing, figure rendering, and LaTeX table generation run entirely on CPU.

---

## Reproducing All Experiments

### Step 1: Extract White-Box Oracle Caches (GPU)
Run extraction with automatic atomic checkpointing (`--no-resume` disables resume):

```bash
# Qwen2.5-VL family (includes ScreenSpot GUI + High-Res 1600t fallback)
python scripts/extract_oracle_cache.py --model qwen25vl_3b_bf16 --run-cot --output-dir ./artifacts
python scripts/extract_oracle_cache.py --model qwen25vl_7b_nf4 --output-dir ./artifacts

# LLaVA-NeXT family
python scripts/extract_oracle_cache.py --model llava_next_llama3_8b_nf4 --output-dir ./artifacts
python scripts/extract_oracle_cache.py --model llava_next_vicuna_13b_nf4 --output-dir ./artifacts
```

### Step 2: 10-Seed Zero-Leakage Evaluation, Conformal Control & Stress Tests (CPU)
Computes 10-seed AUROC, Platt-calibrated ECE & Brier scores, TCER@30%, deployment Pareto frontiers, Split CRC guarantees, 1,000-resample paired bootstrap $p$-values, Leave-One-Benchmark-Out (LOBO) OOD RepE transfer, and sensitivity sweeps:

```bash
for MODEL in qwen25vl_3b_bf16 qwen25vl_7b_nf4 llava_next_llama3_8b_nf4 llava_next_vicuna_13b_nf4; do
    python scripts/run_evaluation.py \
        --model "$MODEL" \
        --output-dir ./artifacts \
        --run-bootstrap \
        --run-stress-tests
done
```

### Step 3: Cross-Scale & Grand 4-Model Figures + LaTeX Tables (CPU)
Generates `fig_cross_scale_3b_vs_7b.{pdf,png}`, `fig_grand_4model_2family.{pdf,png}`, and the unified 14-setting Conformal Routing LaTeX table (`table_grand_crc_routing.tex`):

```bash
python scripts/generate_cross_model_report.py --output-dir ./artifacts
```

---

## Main Results Summary

<!-- FILL IN: Populate with your final camera-ready numbers from Table 1 & Table 5 -->
| Model | Macro AUROC (Fair Softmax) | Macro AUROC (`Ours-ZeroLat`) | Macro AUROC (`Ours-Full`) | CRC Safe ($\alpha=0.10$) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-3B (BF16)` | *0.XXX* | *0.XXX* | ***0.XXX*** | 4 / 4 |
| `Qwen2.5-VL-7B (NF4)` | *0.XXX* | *0.XXX* | ***0.XXX*** | 4 / 4 |
| `LLaVA-NeXT-8B (NF4)` | *0.XXX* | *0.XXX* | ***0.XXX*** | 3 / 3 |
| `LLaVA-NeXT-13B (NF4)` | *0.XXX* | *0.XXX* | ***0.XXX*** | 3 / 3 |

---

## Repository Structure

```text
look-before-you-leap/
├── lbyl/
│   ├── config.py                  # Model registries, benchmark specs, hyperparameters
│   ├── utils.py                   # Seeding, atomic I/O, VRAM telemetry, image transforms
│   ├── benchmarks.py              # V*Bench, HallusionBench, POPE-Adv, ScreenSpot loaders & grading
│   ├── auditing/
│   │   ├── hooks.py               # M-RoPE / 1D-RoPE attention sink & residual hooks
│   │   └── engine.py              # Unified VLM inference, counterfactual prefills, GroundingDINO
│   ├── evaluation/
│   │   ├── conformal.py           # Split Conformal Risk Control, Platt scaling, ECE
│   │   └── evaluator.py           # 10-seed zero-leakage eval, paired bootstrap, LOBO & sweeps
│   └── visualization/
│       ├── plots.py               # 300-DPI PDF/PNG publication figure suite
│       └── latex.py               # Auto-bolded camera-ready LaTeX table generators
├── scripts/
│   ├── extract_oracle_cache.py    # GPU oracle cache extraction CLI
│   ├── run_evaluation.py          # CPU per-model evaluation & stress-test CLI
│   └── generate_cross_model_report.py # Grand 4-model synthesis CLI
├── notebooks/                     # (Optional) Original Colab experiment notebooks
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Citation

<!-- FILL IN: Update booktitle, year, and arXiv/DOI once accepted or posted -->
If you find this code or our findings useful in your research, please cite:

```bibtex
@inproceedings{rahman2026lookbeforeyouleap,
  title     = {Look Before You Leap: White-Box Pre-Generation Auditing and Conformal Risk-Controlled Routing for Vision-Language Models},
  author    = {Rahman, Zaryab},
  booktitle = {Proceedings of [Conference Name]},
  year      = {2026},
  url       = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

---

## Acknowledgments & License

<!-- FILL IN: Add funding sources, compute grants, or acknowledgments -->
*[Add acknowledgments here.]*

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
