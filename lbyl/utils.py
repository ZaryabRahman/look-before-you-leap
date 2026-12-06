"""Shared utilities for determinism, atomic serialization, VRAM telemetry, and image operations.

Author: Zaryab Rahman
"""

from __future__ import annotations

import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure consistent publication-grade console logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("lbyl")


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for exact reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save_pickle(obj: Any, path: Path | str) -> None:
    """Write pickle atomically via temp file + os.replace to prevent cache corruption."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, target)


def load_pickle(path: Path | str, default: Any = None) -> Any:
    """Load a pickle file if it exists, otherwise return `default`."""
    target = Path(path)
    if not target.exists():
        return {} if default is None else default
    with open(target, "rb") as fh:
        return pickle.load(fh)


def zscore(arr: Sequence[float] | np.ndarray) -> np.ndarray:
    """Standardize a 1D array to zero mean and unit variance."""
    a = np.asarray(arr, dtype=np.float64)
    return (a - a.mean()) / (a.std() + 1e-8)


def zscore_fit_transform(
    cal_arr: np.ndarray,
    test_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardization statistics strictly on D_cal and apply to both D_cal and D_test."""
    mu = float(cal_arr.mean())
    sd = float(cal_arr.std()) + 1e-8
    return (cal_arr - mu) / sd, (test_arr - mu) / sd


def log_vram(logger: logging.Logger, tag: str = "") -> None:
    """Log current and peak CUDA memory footprint."""
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / (1024**3)
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    logger.info("[VRAM %s] Allocated: %.2f GB | Peak: %.2f GB", tag, alloc, peak)


def crop_normalized_bbox(
    image: Image.Image,
    bbox_norm: Sequence[float],
    pad: float = 0.05,
) -> Image.Image:
    """Crop a normalized [x1, y1, x2, y2] bounding box with padding, safeguarding tiny crops."""
    width, height = image.size
    x1, y1, x2, y2 = bbox_norm
    px1 = max(0, int((x1 - pad) * width))
    py1 = max(0, int((y1 - pad) * height))
    px2 = min(width, int((x2 + pad) * width))
    py2 = min(height, int((y2 + pad) * height))
    if (px2 - px1) >= 16 and (py2 - py1) >= 16:
        return image.crop((px1, py1, px2, py2))
    return image


def draw_visual_prompt_box(image: Image.Image, bbox_norm: Sequence[float]) -> Image.Image:
    """Overlay a red visual-prompting bounding box on a copy of `image`."""
    out = image.copy()
    draw = ImageDraw.Draw(out)
    width, height = out.size
    box = [
        int(bbox_norm[0] * width),
        int(bbox_norm[1] * height),
        int(bbox_norm[2] * width),
        int(bbox_norm[3] * height),
    ]
    stroke = max(3, min(width, height) // 120)
    draw.rectangle(box, outline=(255, 0, 0), width=stroke)
    return out


def make_heavy_blur(image: Image.Image) -> Image.Image:
    """Produce a same-resolution, null-detail Gaussian blurred counterfactual image.

    Preserves exact visual token count to control for sequence-length confounds.
    """
    radius = max(12, min(image.size) // 18)
    return image.filter(ImageFilter.GaussianBlur(radius=radius))
