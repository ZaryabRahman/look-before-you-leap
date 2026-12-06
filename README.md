# Look Before You Leap: Pre-Generation Internal Representation Auditing and Conformal Risk Control for Vision-Language Agents

[![Venue](https://img.shields.io/badge/ECML%20PKDD%202027-Journal%20Track%20(Under%20Review)-blue.svg)](#)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)



---

## Abstract

> Vision-Language Models (VLMs) are increasingly deployed for visual reasoning and graphical user interface (GUI) automation, yet frequently execute confident mistakes under visual ambiguity or language-prior bias. Existing reliability pipelines rely on miscalibrated verbalized self-evaluation, costly reinforcement-learning fine-tuning, auxiliary critic models, or post-generation claim verification. We present a pre-generation white-box auditing framework that estimates epistemic failure risk during the multimodal prefill pass—prior to token decoding—and escalates high-risk queries to perceptual fallbacks using a sample-efficient nested out-of-fold Split Conformal Risk Control (CRC) approximation. Executing on a single 22.5 GB GPU, our framework integrates: (i) `< 2 MB`/layer prefill attention slicing with *Value-Norm Sink Filtering*, masking 0.6%–3.3% per-layer mean border sink tokens to restore interior localization for zero-detector foveated zooming (lifting 7B ScreenSpot target crop containment from 12.4% to 19.2%); (ii) late-mid-layer (75%–86% depth) counterfactual visual-perturbation sensitivity—controlled against same-length Gaussian blur—paired with low-rank residual probing (`PCA-32 RepE`); and (iii) left-continuous nested-OOF Split CRC targeting unflagged Action Failure Rate ($\mathrm{AFR} \le \alpha$). Across $N = 4,464$ paired evaluations spanning four open-weights VLMs in two families (`Qwen2.5-VL-3B/7B`, `LLaVA-NeXT-8B/13B`; 28L–40L) and four benchmarks (`POPE-Adv`, `HallusionBench`, `V*Bench`, `ScreenSpot`), our zero-extra-forward-pass variant ($U_{\mathrm{ZeroLat}}$, `+0.1 ms`) achieves the highest 4-model mean AUROC (`0.735` vs. fair Softmax `0.714`; `+0.159` on 7B ScreenSpot, Nadeau–Bengio $p = 0.0015$ on 7B; `0.668` vs. `0.665` on legacy 13B), empirically satisfies $\mathrm{AFR} \le 0.10$ in all `14/14` settings, and cuts 7B ScreenSpot high-resolution calls by `12.2%`; our counterfactual variant ($U_{\mathrm{Full}}$) achieves significant macro-AUROC gains across all three modern models ($p = 0.027$ on 3B, $p = 0.0055$ on 7B, and $p = 0.044$ on 8B under matched-input `SeqSoft`, where strictly 0-token prefill probing alone satisfies `3/3` conformal bounds). VQA-trained probes transfer zero-shot to unseen GUI screens (`0.709` vs. `0.572` on 7B), though transfer degrades under binary-to-MCQ format shifts.

---

## Method Overview

<!-- Place a PNG export of your Fig. 1 architecture diagram at docs/architecture_overview.png -->
<p align="center">
  <img src="/docs/vlm_risk_gate_figure.drawio.png" alt="Look Before You Leap Framework Overview" width="92%">
</p>

### Core Contributions
1. **Memory-Safe Value-Norm Sink Filtering (`lbyl/auditing/hooks.py`):** Materializes only the final prefill decision query row (`< 2 MB`/layer, preserving global FlashAttention/SDPA), masks `0.6%–3.3%` per-layer mean low-value border sink tokens, and weights patches by head visual contribution ($\rho_{\mathrm{vis}}$)—increasing dataset-wide mean attention entropy by up to `+0.204` and lifting 7B ScreenSpot crop containment from `12.4%` to `19.2%` without external detectors.
2. **Cross-Family Depth Emergence & Same-Length Blur Controls (`lbyl/auditing/engine.py`):** Probing 9 relative depths (`28L–40L`) exposes two within-family scale-invariant emergence patterns: delayed `75%–86%` convergence in `Qwen2.5-VL` vs. earlier `38%–50%` onset sustained through `75%–86%` in `LLaVA-NeXT`, with same-token-length Gaussian-blurred prefills outperforming text-only blind prefills on `4/4` models.
3. **Zero-Latency Probing & Cross-Domain Transfer (`Ours-ZeroLat`, `+0.1 ms`):** Pairs prefill entropy with a regularized `PCA-32` linear probe over late-mid residual states (`{l_75, l_85}`) at zero extra forward-pass cost—achieving the top 4-model mean AUROC (`0.735`), lowest Brier score (`0.1796`), highest `TCER@30%` (`51.5%`), image-grouped split robustness, and strong zero-shot VQA-to-GUI transfer (`0.709` vs. `0.572` on 7B).
4. **Left-Continuous Nested-OOF Split Conformal Risk Control (`lbyl/evaluation/conformal.py`):** Uses a left-continuous unflagged failure loss ($U < \hat{\tau}(\alpha)$) with consistent inner-fold PCA rank $k$ and nested 5-fold OOF calibration on $D_{\mathrm{cal}}$, empirically satisfying $\mathrm{AFR} \le 0.10$ across **`14/14`** `(model × benchmark)` settings for $U_{\mathrm{ZeroLat}}$ while cutting 7B ScreenSpot high-resolution escalations by `12.2%`.

---

## Supported Models & Benchmarks

| Model Key | Architecture & Precision | Layers | Probed `{l_75, l_85}` | Benchmarks Evaluated |
| :--- | :--- | :---: | :---: | :--- |
| `qwen25vl_3b_bf16` | Qwen2.5-VL-3B-Instruct (`BF16`) | 36 | `{27, 31}` | POPE-Adv (`400`), HallusionBench (`400`), V*Bench (`191`), ScreenSpot (`250`) |
| `qwen25vl_7b_nf4` | Qwen2.5-VL-7B-Instruct (4-bit `NF4`) | 28 | `{21, 24}` | POPE-Adv (`400`), HallusionBench (`400`), V*Bench (`191`), ScreenSpot (`250`) |
| `llava_next_llama3_8b_nf4` | LLaVA-NeXT-Llama3-8B (4-bit `NF4`) | 32 | `{24, 27}` | POPE-Adv (`400`), HallusionBench (`400`), V*Bench (`191`) |
| `llava_next_vicuna_13b_nf4` | LLaVA-NeXT-Vicuna-13B (4-bit `NF4`) | 40 | `{30, 34}` | POPE-Adv (`400`), HallusionBench (`400`), V*Bench (`191`) |

---

## Installation

```bash
git clone https://github.com/<your-username>/look-before-you-leap.git
cd look-before-you-leap

conda create -n lbyl python=3.10 -y
conda activate lbyl

pip install -e .
# Or install dependencies directly:
# pip install -r requirements.txt
```

> **Hardware Requirements:** GPU oracle cache extraction runs on a single consumer CUDA GPU with $\ge 22.5\text{ GB}$ VRAM (tested on a single NVIDIA L4 GPU; peak VRAM `7.64 GB` for `Qwen2.5-VL-3B` + `GroundingDINO-Tiny`, `< 17 GB` for 4-bit `LLaVA-NeXT-13B`). All downstream evaluation, conformal calibration, Nadeau–Bengio paired tests, image-grouped checks, figure rendering, and LaTeX table generation run entirely on CPU.

---

## Reproducing All Experiments

### Option A: Modular Python CLI (`scripts/`)

#### Step 1: Extract White-Box Oracle Caches (GPU)
Run extraction with automatic atomic checkpointing (`--no-resume` disables resume):

```bash
# Qwen2.5-VL family (includes ScreenSpot GUI + High-Res 1600t fallback)
python scripts/extract_oracle_cache.py --model qwen25vl_3b_bf16 --run-cot --output-dir ./artifacts
python scripts/extract_oracle_cache.py --model qwen25vl_7b_nf4 --output-dir ./artifacts

# LLaVA-NeXT family
python scripts/extract_oracle_cache.py --model llava_next_llama3_8b_nf4 --output-dir ./artifacts
python scripts/extract_oracle_cache.py --model llava_next_vicuna_13b_nf4 --output-dir ./artifacts
```

#### Step 2: 10-Seed Zero-Leakage Evaluation, Conformal Control & Stress Tests (CPU)
Computes 10-seed AUROC, Platt-calibrated ECE & Brier scores, `TCER@30%`, deployment Pareto frontiers, left-continuous Split CRC ($U < \tau$), Nadeau–Bengio corrected paired $t$-tests, image-grouped splits, strict source-only LOBO transfer, and calibration-size sweeps:

```bash
# Linux / macOS / Git Bash:
for MODEL in qwen25vl_3b_bf16 qwen25vl_7b_nf4 llava_next_llama3_8b_nf4 llava_next_vicuna_13b_nf4; do
    python scripts/run_evaluation.py \
        --model "$MODEL" \
        --output-dir ./artifacts \
        --run-bootstrap \
        --run-stress-tests
done
```

*(On Windows PowerShell, run each `--model` command individually or use `foreach ($m in @("qwen25vl_3b_bf16","qwen25vl_7b_nf4","llava_next_llama3_8b_nf4","llava_next_vicuna_13b_nf4")) { python scripts/run_evaluation.py --model $m --output-dir ./artifacts --run-bootstrap --run-stress-tests }`.)*

#### Step 3: Cross-Scale & Grand 4-Model Figures + LaTeX Tables (CPU)
Generates `fig_cross_scale_3b_vs_7b.{pdf,png}`, `fig_grand_4model_2family.{pdf,png}`, and unified LaTeX tables:

```bash
python scripts/generate_cross_model_report.py --output-dir ./artifacts
```

### Option B: Interactive Google Colab Notebooks (`notebooks/`)
The original end-to-end Google Colab notebooks used during experimentation are archived under `notebooks/` for one-click reproduction on Colab L4 (GPU extraction) and Colab Free CPU (evaluation, stress tests, and camera-ready plotting).

---

## Main Results Summary

10-seed zero-leakage `35%/65%` splits across $N = 4,464$ total evaluations (consistent inner-fold PCA rank $k$, left-continuous Split CRC $U < \tau$ at $\alpha = 0.10$, and aligned Nadeau–Bengio paired $t$-tests vs. Fair Softmax):

| Model ($N$) | Fair Softmax AUROC | `Ours-ZeroLat` (+0.1ms) | `Ours-Full` | Brier ↓ (`Soft` → `ZLat`/`Full`) | CRC Safe ($\alpha=0.10$) (`Soft` / `ZLat` / `Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-VL-3B` (`BF16`, 1,241) | `0.731` | `0.750` ($p=0.073$) | **`0.751`** ($p=\mathbf{0.027}$) | `0.1745` → `0.1729` / **`0.1721`** | `4/4` / **`4/4`** / **`4/4`** |
| `Qwen2.5-VL-7B` (`NF4`, 1,241) | `0.741` | **`0.786`** ($p=\mathbf{0.0015}$) | `0.779` ($p=\mathbf{0.0055}$) | `0.1709` → **`0.1639`** / `0.1675` | `4/4` / **`4/4`** / **`4/4`** |
| `LLaVA-NeXT-8B` (`NF4`, 991)* | `0.718` | **`0.734`** ($p=0.082$) | **`0.734`** ($p=\mathbf{0.044}$) | `0.1830` → **`0.1810`** / `0.1815` | `3/3` / **`3/3`** / **`3/3`** |
| `LLaVA-NeXT-13B` (`NF4`, 991) | `0.665` | **`0.668`** ($p=0.382$) | `0.658` ($p=0.687$) | **`0.1972`** → `0.2004` / `0.2003` | `1/3` / **`3/3`** / `2/3` |
| **4-Model Grand Mean** (`4,464`) | **`0.714`** | **`0.735`** (`TCER 51.5%`) | **`0.731`** (`TCER 51.3%`) | `0.1814` → **`0.1796`** / `0.1804` | `12/14` / **`14/14`** / `13/14` |

*\*On `LLaVA-NeXT-8B`, Llama-3's chat template forces a zero-variance leading formatting token (`1st-tok Softmax = 0.500`), so table rows evaluate matched-input `SeqSoft`; strictly 0-token prefill `PCA-32 RepE` alone achieves `0.680` macro AUROC (`0.641` Hallusion vs. `SeqSoft` `0.611`) and satisfies `3/3` conformal bounds (`0.089 / 0.063 / 0.059`).*

---

## Repository Structure

```text
look-before-you-leap/
├── docs/
│   └── architecture_overview.png      # framework overview diagram (Fig. 1)
├── lbyl/
│   ├── config.py                      # model registries, benchmark specs, hyperparameters
│   ├── utils.py                       # seeding, atomic I/O, VRAM telemetry, image transforms
│   ├── benchmarks.py                  # V*Bench, HallusionBench, POPE-Adv, ScreenSpot loaders & grading
│   ├── auditing/
│   │   ├── hooks.py                   # M-RoPE / 1D-RoPE attention sink & residual hooks
│   │   └── engine.py                  # unified VLM inference, counterfactual prefills, GroundingDINO
│   ├── evaluation/
│   │   ├── conformal.py               # left-continuous Split CRC, Platt scaling, ECE & Brier
│   │   └── evaluator.py               # 10-seed zero-leakage eval, Nadeau–Bengio tests, LOBO & sweeps
│   └── visualization/
│       ├── plots.py                   # 300-DPI PDF/PNG publication figure suite
│       └── latex.py                   # auto-bolded camera-ready LaTeX table generators
├── scripts/
│   ├── extract_oracle_cache.py        # GPU oracle cache extraction CLI
│   ├── run_evaluation.py              # CPU per-model evaluation & stress-test CLI
│   └── generate_cross_model_report.py # grand 4-model synthesis CLI
├── notebooks/                         # original end-to-end Google Colab experiment notebooks
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you find this code or our findings useful in your research, please cite:

```bibtex
@article{rahman2027lookbeforeyouleap,
  title   = {Look Before You Leap: Pre-Generation Internal Representation Auditing and Conformal Risk Control for Vision-Language Agents},
  author  = {Rahman, Zaryab},
  journal = {Machine Learning (ECML PKDD 2027 Journal Track, Under Review)},
  year    = {2027},
  url     = {https://github.com/<your-username>/look-before-you-leap}
}
```

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
