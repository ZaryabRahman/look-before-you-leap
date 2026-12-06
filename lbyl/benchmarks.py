"""Benchmark dataset loaders, target-phrase extraction, and deterministic answer grading.

Supports: V*Bench (High-Res MCQ), HallusionBench (Visual Illusions), POPE-Adversarial,
and ScreenSpot (GUI Grounding).

Author: Zaryab Rahman
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from datasets import load_dataset
from huggingface_hub import snapshot_download
from PIL import Image

from lbyl.config import AuditConfig

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkSample:
    """Canonical representation of an evaluation instance across all four benchmarks."""

    sample_id: str
    dataset: str
    subset: str
    prompt: str
    raw_question: str
    target_phrase: str
    gt: Any
    task_type: str  # "yes_no" | "mcq" | "grounding"
    image_path: Optional[str] = None
    image: Optional[Image.Image] = None

    def load_image(self) -> Image.Image:
        """Return an RGB PIL image lazily from disk or in-memory dataset cache."""
        if self.image_path:
            return Image.open(self.image_path).convert("RGB")
        if self.image is not None:
            return self.image.convert("RGB")
        raise ValueError(f"Sample {self.sample_id} contains neither image_path nor image.")


def extract_target_phrase(question: str) -> str:
    """Extract a concise open-vocabulary noun phrase for GroundingDINO prompting."""
    q = question.lower().strip()
    patterns = (
        r"is there (?:a|an|any) ([^?]+?) in the (?:image|picture|photo)",
        r"can you see (?:a|an|any) ([^?]+?) in the (?:image|picture|photo)",
        r"are there (?:any )?([^?]+?) in the (?:image|picture|photo)",
        r"color of the ([^?]+?)(?:\?|$)",
        r"where is the ([^?]+?)(?:\?|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            return match.group(1).strip().rstrip(".") + "."

    cleaned = re.sub(r"[^a-z0-9\s]", " ", q)
    stopwords = {
        "is", "are", "the", "this", "that", "there", "in", "on", "of", "to", "a", "an",
        "what", "which", "side", "image", "picture", "photo", "please", "answer",
        "yes", "or", "no", "does", "do", "can", "you", "see",
    }
    tokens = [w for w in cleaned.split() if w not in stopwords][:4]
    return (" ".join(tokens) if tokens else "object") + "."


def grade_answer(
    pred_text: str,
    gt: Any,
    task_type: str,
    *,
    is_cot: bool = False,
    img_wh: Optional[Tuple[int, int]] = None,
    min_pixels: int = AuditConfig.min_pixels,
    max_pixels: int = AuditConfig.max_pixels,
) -> bool:
    """Grade model predictions deterministically for Yes/No, MCQ, and GUI grounding."""
    pred = pred_text.strip()

    if task_type == "yes_no":
        pl, gtl = pred.lower(), str(gt).lower()
        if is_cot:
            match = re.search(r"final\s*answer\s*[:\-]?\s*(yes|no)", pl)
            if match:
                return match.group(1) == gtl
            matches = re.findall(r"\b(yes|no)\b", pl)
            return (matches[-1] == gtl) if matches else False
        first_tok = re.split(r"[^a-z]+", pl)[0] if pl else ""
        if first_tok in {"yes", "no"}:
            return first_tok == gtl
        has_yes = bool(re.search(r"\byes\b", pl))
        has_no = bool(re.search(r"\bno\b", pl))
        if has_yes and not has_no:
            return gtl == "yes"
        if has_no and not has_yes:
            return gtl == "no"
        return False

    if task_type == "mcq":
        pu, gtu = pred.upper(), str(gt).strip().upper()
        if is_cot:
            match = re.search(r"FINAL\s*ANSWER\s*[:\-]?\s*\(?([A-D])\)?", pu)
            if match:
                return match.group(1) == gtu
            matches = re.findall(r"\b([A-D])\b", pu)
            return (matches[-1] == gtu) if matches else False
        match = re.search(r"\b([A-D])\b", pu)
        return (match.group(1) == gtu) if match else pu.startswith(gtu)

    if task_type == "grounding":
        from qwen_vl_utils import smart_resize

        nums = re.findall(r"(\d+(?:\.\d+)?)", pred)
        if len(nums) < 2:
            return False
        x, y = float(nums[0]), float(nums[1])
        if len(nums) >= 4:
            x = 0.5 * (float(nums[0]) + float(nums[2]))
            y = 0.5 * (float(nums[1]) + float(nums[3]))
        width, height = img_wh if img_wh else (1000, 1000)
        h_res, w_res = smart_resize(
            height, width, factor=28, min_pixels=min_pixels, max_pixels=max_pixels
        )
        xn, yn = x / float(w_res), y / float(h_res)
        x1, y1, x2, y2 = gt
        return (x1 <= xn <= x2) and (y1 <= yn <= y2)

    raise ValueError(f"Unsupported task_type: {task_type}")


def load_benchmark(name: str, max_n: Optional[int] = None, seed: int = 42) -> List[BenchmarkSample]:
    """Download and format samples for a benchmark with deterministic subsampling."""
    samples: List[BenchmarkSample] = []

    if name == "vstar":
        local_dir = snapshot_download(repo_id="craigwu/vstar_bench", repo_type="dataset")
        jsonl_path = os.path.join(local_dir, "test_questions.jsonl")
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if max_n and max_n < len(rows):
            random.Random(seed).shuffle(rows)
            rows = rows[:max_n]
        for row in rows:
            q_full = row["text"].strip()
            q_main = q_full.split("(A)")[0].strip()
            samples.append(
                BenchmarkSample(
                    sample_id=f"vstar_{row['question_id']}",
                    dataset="vstar",
                    subset=row.get("category", "unk"),
                    image_path=os.path.join(local_dir, row["image"]),
                    prompt=f"{q_full}\nAnswer with ONLY the single option letter (A, B, C, or D).",
                    raw_question=q_full,
                    target_phrase=extract_target_phrase(q_main),
                    gt=str(row["label"]).strip().upper(),
                    task_type="mcq",
                )
            )

    elif name == "hallusion":
        ds = load_dataset("lmms-lab/HallusionBench", split="image")
        idxs = [i for i, v in enumerate(ds["visual_input"]) if str(v) == "1" and ds[i]["image"] is not None]
        if max_n and max_n < len(idxs):
            random.Random(seed).shuffle(idxs)
            idxs = idxs[:max_n]
        ds = ds.select(idxs)
        for i, row in enumerate(ds):
            q = row["question"].strip()
            gt_norm = "yes" if str(row["gt_answer"]).strip() in {"1", "yes", "Yes", "True"} else "no"
            samples.append(
                BenchmarkSample(
                    sample_id=f"hallusion_{i}_{row.get('category', 'unk')}",
                    dataset="hallusion",
                    subset=f"{row.get('category', 'unk')}/{row.get('subcategory', 'unk')}",
                    image=row["image"].convert("RGB"),
                    prompt=f"{q} Answer with a single word: Yes or No.",
                    raw_question=q,
                    target_phrase=extract_target_phrase(q),
                    gt=gt_norm,
                    task_type="yes_no",
                )
            )

    elif name == "pope_adv":
        ds = load_dataset("lmms-lab/POPE", split="test")
        adv_idxs = [i for i, cat in enumerate(ds["category"]) if cat == "adversarial"]
        if max_n and max_n < len(adv_idxs):
            random.Random(seed).shuffle(adv_idxs)
            adv_idxs = adv_idxs[:max_n]
        ds = ds.select(adv_idxs)
        for i, row in enumerate(ds):
            q = row["question"].strip()
            samples.append(
                BenchmarkSample(
                    sample_id=f"pope_adv_{row.get('question_id', i)}",
                    dataset="pope_adv",
                    subset="adversarial",
                    image=row["image"].convert("RGB"),
                    prompt=f"{q} Answer with a single word: Yes or No.",
                    raw_question=q,
                    target_phrase=extract_target_phrase(q),
                    gt=str(row["answer"]).strip().lower(),
                    task_type="yes_no",
                )
            )

    elif name == "screenspot":
        ds = load_dataset("rootsautomation/ScreenSpot", split="test")
        idxs = list(range(len(ds)))
        if max_n and max_n < len(idxs):
            random.Random(seed).shuffle(idxs)
            idxs = idxs[:max_n]
        ds = ds.select(idxs)
        for i, row in enumerate(ds):
            img = row["image"].convert("RGB")
            width, height = img.size
            inst = str(row["instruction"]).strip()
            bb = list(row["bbox"])
            if max(bb) > 1.0:
                bb = [bb[0] / width, bb[1] / height, bb[2] / width, bb[3] / height]
            if bb[2] < bb[0] or bb[3] < bb[1]:
                bb = [bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]]
            samples.append(
                BenchmarkSample(
                    sample_id=f"screenspot_{i}_{row.get('data_type', 'ui')}",
                    dataset="screenspot",
                    subset=f"{row.get('data_source', 'unk')}/{row.get('data_type', 'unk')}",
                    image=img,
                    prompt=(
                        f"Locate the UI element for: '{inst}'. Output ONLY the center click "
                        "point as (x, y) normalized from 0 to 1000, e.g., (512, 340)."
                    ),
                    raw_question=inst,
                    target_phrase=inst.lower().rstrip(".") + ".",
                    gt=[round(float(v), 4) for v in bb],
                    task_type="grounding",
                )
            )
    else:
        raise ValueError(f"Unsupported benchmark: {name}")

    logger.info("Loaded %d samples for benchmark '%s'.", len(samples), name)
    return samples
