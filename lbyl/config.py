"""Centralized configuration, model registries, benchmark metadata, and plotting themes.

Author: Zaryab Rahman
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple


ModelFamily = Literal["qwen25vl", "llava_next"]


@dataclass(frozen=True)
class ModelSpec:
    """Architectural and quantization specification for a supported VLM."""

    key: str
    family: ModelFamily
    hf_id: str
    display_name: str
    short_label: str
    multiline_label: str
    latex_name: str
    n_layers: int
    load_in_4bit: bool
    attn_layers: Tuple[int, ...]
    rep_fracs: Tuple[float, ...] = (0.06, 0.17, 0.28, 0.39, 0.50, 0.62, 0.75, 0.87, 0.97)
    plot_color: str = "#0072B2"
    plot_marker: str = "o"
    plot_ls: str = "-"


@dataclass(frozen=True)
class BenchmarkMeta:
    """Static metadata and default perceptual fallback route for each benchmark."""

    key: str
    display_label: str
    short_label: str
    abbr: str
    fallback_key: str
    fallback_label: str
    default_max_n: Optional[int]
    supports_cot: bool = True
    supports_highres: bool = False


@dataclass(frozen=True)
class AuditConfig:
    """Hyperparameters for attention auditing, causal prefills, and perceptual fallbacks."""

    seed: int = 42
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28
    highres_max_pixels: int = 1600 * 28 * 28
    sink_sigmas: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
    default_sink_sigma: float = 2.5
    zoom_crop_ratio: float = 0.35
    cot_max_tokens: int = 110
    gdino_id: str = "IDEA-Research/grounding-dino-tiny"
    gdino_box_thresh: float = 0.22
    gdino_text_thresh: float = 0.20
    save_every: int = 10
    qual_viz_limit: int = 15


@dataclass(frozen=True)
class EvalConfig:
    """Hyperparameters for zero-leakage evaluation and Split Conformal Risk Control."""

    n_seeds: int = 10
    cal_frac: float = 0.35
    pca_components: int = 32
    probe_c: float = 0.05
    n_bootstrap: int = 1000
    crc_alphas: Tuple[float, ...] = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
    dpi: int = 300


@dataclass
class WorkspacePaths:
    """Directory hierarchy for oracle caches, evaluation summaries, figures, and tables."""

    root: Path
    caches: Path = field(init=False)
    evals: Path = field(init=False)
    viz: Path = field(init=False)
    figures: Path = field(init=False)
    tables: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.caches = self.root / "02_oracle_caches_v2"
        self.evals = self.root / "03_eval_summaries"
        self.viz = self.root / "04_qualitative_viz"
        self.figures = self.root / "05_paper_figures"
        self.tables = self.root / "06_paper_tables"
        for directory in (self.caches, self.evals, self.viz, self.figures, self.tables):
            directory.mkdir(parents=True, exist_ok=True)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "qwen25vl_3b_bf16": ModelSpec(
        key="qwen25vl_3b_bf16",
        family="qwen25vl",
        hf_id="Qwen/Qwen2.5-VL-3B-Instruct",
        display_name="Qwen2.5-VL-3B (BF16, 36L)",
        short_label="Qwen-3B (36L)",
        multiline_label="Qwen2.5-VL-3B\n(36L, BF16)",
        latex_name=r"\texttt{Qwen2.5-VL-3B}",
        n_layers=36,
        load_in_4bit=False,
        attn_layers=(10, 14, 18, 22, 26),
        plot_color="#0072B2",
        plot_marker="o",
        plot_ls="-",
    ),
    "qwen25vl_7b_nf4": ModelSpec(
        key="qwen25vl_7b_nf4",
        family="qwen25vl",
        hf_id="Qwen/Qwen2.5-VL-7B-Instruct",
        display_name="Qwen2.5-VL-7B (NF4, 28L)",
        short_label="Qwen-7B (28L)",
        multiline_label="Qwen2.5-VL-7B\n(28L, NF4)",
        latex_name=r"\texttt{Qwen2.5-VL-7B}",
        n_layers=28,
        load_in_4bit=True,
        attn_layers=(8, 12, 16, 20, 24),
        plot_color="#C00000",
        plot_marker="*",
        plot_ls="-",
    ),
    "llava_next_llama3_8b_nf4": ModelSpec(
        key="llava_next_llama3_8b_nf4",
        family="llava_next",
        hf_id="llava-hf/llama3-llava-next-8b-hf",
        display_name="LLaVA-NeXT-Llama3-8B (NF4, 32L)",
        short_label="LLaVA-8B (32L)",
        multiline_label="LLaVA-Llama3-8B\n(32L, NF4)",
        latex_name=r"\texttt{LLaVA-NeXT-8B}",
        n_layers=32,
        load_in_4bit=True,
        attn_layers=(8, 12, 16, 20, 24),
        plot_color="#009E73",
        plot_marker="D",
        plot_ls="--",
    ),
    "llava_next_vicuna_13b_nf4": ModelSpec(
        key="llava_next_vicuna_13b_nf4",
        family="llava_next",
        hf_id="llava-hf/llava-v1.6-vicuna-13b-hf",
        display_name="LLaVA-NeXT-Vicuna-13B (NF4, 40L)",
        short_label="LLaVA-13B (40L)",
        multiline_label="LLaVA-Vicuna-13B\n(40L, NF4)",
        latex_name=r"\texttt{LLaVA-NeXT-13B}",
        n_layers=40,
        load_in_4bit=True,
        attn_layers=(10, 15, 20, 25, 30),
        plot_color="#E69F00",
        plot_marker="^",
        plot_ls="--",
    ),
}

BENCHMARK_ORDER: Tuple[str, ...] = ("pope_adv", "hallusion", "vstar", "screenspot")

BENCHMARK_REGISTRY: Dict[str, BenchmarkMeta] = {
    "pope_adv": BenchmarkMeta(
        key="pope_adv",
        display_label="POPE-Adversarial (N=400)",
        short_label="POPE-Adv",
        abbr="POPE",
        fallback_key="zoom",
        fallback_label="Foveated Zoom",
        default_max_n=400,
    ),
    "hallusion": BenchmarkMeta(
        key="hallusion",
        display_label="HallusionBench (N=400)",
        short_label="Hallusion",
        abbr="Hall.",
        fallback_key="zoom",
        fallback_label="Foveated Zoom",
        default_max_n=400,
    ),
    "vstar": BenchmarkMeta(
        key="vstar",
        display_label="V*Bench High-Res (N=191)",
        short_label="V*Bench",
        abbr="V*",
        fallback_key="gdino",
        fallback_label="GroundingDINO",
        default_max_n=None,
    ),
    "screenspot": BenchmarkMeta(
        key="screenspot",
        display_label="ScreenSpot GUI (N=250)",
        short_label="ScreenSpot",
        abbr="GUI",
        fallback_key="highres",
        fallback_label="High-Res (1600t)",
        default_max_n=250,
        supports_cot=False,
        supports_highres=True,
    ),
}

METHOD_STYLES: Dict[str, Dict[str, str]] = {
    "verb": {"label": "Verbalized Conf (Prompt)",   "color": "#E69F00", "marker": "^", "ls": ":"},
    "vit":  {"label": "1D Visual-Only Entropy",     "color": "#D55E00", "marker": "P", "ls": ":"},
    "soft": {"label": "Softmax Entropy (Fair)",     "color": "#CC79A7", "marker": "v", "ls": "-."},
    "marg": {"label": "Option Margin Uncertainty",  "color": "#8856A7", "marker": "s", "ls": "-."},
    "zero": {"label": "Ours-0Train (Causal+Soft)",  "color": "#0072B2", "marker": "X", "ls": "-"},
    "zlat": {"label": "Ours-ZeroLat (+0.1ms RepE)", "color": "#009E73", "marker": "D", "ls": "-"},
    "full": {"label": "Ours-Full (+Causal+RepE)",   "color": "#C00000", "marker": "*", "ls": "-"},
}
