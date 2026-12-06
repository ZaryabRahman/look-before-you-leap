#!/usr/bin/env python3
"""GPU Extraction Pipeline: White-Box Pre-Generation Auditing & Perceptual Fallback Caching.

Replaces separate per-model notebooks with a single reproducible CLI supporting
Qwen2.5-VL (3B BF16, 7B NF4) and LLaVA-NeXT (Llama3-8B NF4, Vicuna-13B NF4).

Example:
    python scripts/extract_oracle_cache.py \
        --model qwen25vl_3b_bf16 \
        --benchmarks vstar hallusion pope_adv screenspot \
        --output-dir ./artifacts \
        --run-cot

Author: Zaryab Rahman
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import List

import torch
from tqdm.auto import tqdm
from transformers import AutoProcessor

from lbyl.auditing import GroundingDINOHelper, VLMInferenceEngine
from lbyl.benchmarks import grade_answer, load_benchmark
from lbyl.config import (
    BENCHMARK_REGISTRY,
    MODEL_REGISTRY,
    AuditConfig,
    WorkspacePaths,
)
from lbyl.utils import (
    atomic_save_pickle,
    configure_logging,
    crop_normalized_bbox,
    draw_visual_prompt_box,
    load_pickle,
    log_vram,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract LBYL white-box oracle caches.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Target VLM identifier from MODEL_REGISTRY.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=None,
        choices=list(BENCHMARK_REGISTRY.keys()),
        help="Benchmarks to evaluate (defaults to all 4 for Qwen, 3 VQA benchmarks for LLaVA).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./artifacts"),
        help="Root directory for caches, qualitative heatmaps, figures, and tables.",
    )
    parser.add_argument("--run-cot", action="store_true", help="Also evaluate text-CoT fallback route.")
    parser.add_argument("--no-gdino", action="store_true", help="Skip GroundingDINO-Tiny fallback pass.")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing caches from scratch.")
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging()
    seed_everything(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for VLM oracle extraction.")

    gpu_name = torch.cuda.get_device_name(0)
    spec = MODEL_REGISTRY[args.model]
    cfg = AuditConfig(seed=args.seed)
    paths = WorkspacePaths(args.output_dir)

    benchmarks: List[str] = args.benchmarks or (
        ["vstar", "hallusion", "pope_adv", "screenspot"]
        if spec.family == "qwen25vl"
        else ["vstar", "hallusion", "pope_adv"]
    )
    logger.info("GPU: %s | Model: %s | Benchmarks: %s", gpu_name, spec.display_name, benchmarks)

    engine = VLMInferenceEngine(spec, cfg)
    engine.warmup()
    gdino = GroundingDINOHelper(cfg)

    for bname in benchmarks:
        bmeta = BENCHMARK_REGISTRY[bname]
        samples = load_benchmark(bname, max_n=bmeta.default_max_n, seed=cfg.seed)
        tag = f"n{len(samples)}" if bmeta.default_max_n else f"full{len(samples)}"
        cpath = paths.caches / f"{spec.key}__{bname}_{tag}.pkl"
        qpath = paths.viz / f"qual__{spec.key}__{bname}.pkl"

        cache = {} if args.no_resume else load_pickle(cpath, default={})
        qviz = {} if args.no_resume else load_pickle(qpath, default={})

        # --- Pass A: Fast + White-Box Audit + Causal Counterfactuals + Zoom + Optional CoT + ReAct ---
        pending_a = [s for s in samples if s.sample_id not in cache]
        logger.info("[%s PASS A] %d/%d cached | %d pending", bname.upper(), len(cache), len(samples), len(pending_a))

        for idx, s in enumerate(tqdm(pending_a, desc=f"{bname} Pass A")):
            img = s.load_image()
            width, height = img.size
            need_2d = (len(qviz) < cfg.qual_viz_limit) and (s.sample_id not in qviz)
            max_tok = 18 if s.task_type == "grounding" else 10

            r_fast = engine.generate(
                img, s.prompt, max_new_tokens=max_tok, run_audit=True, save_2d=need_2d, task_type=s.task_type
            )
            cos_blind, cos_blur, blind_ms, blur_ms = engine.run_causal_counterfactual_prefills(
                img, s.prompt, r_fast["h_img"]
            )

            crop_bbox = r_fast["audit"]["foveated_crop_bbox"]
            zoom_crop = crop_normalized_bbox(img, crop_bbox, pad=0.05)
            if s.task_type == "grounding":
                z_prompt = (
                    f"Image 1 is the full screen. Image 2 is a zoomed crop of the candidate region. "
                    f"Give the click point in Image 1 coordinates. {s.prompt}"
                )
            else:
                z_prompt = (
                    f"Image 1 is the full scene. Image 2 is a zoomed high-resolution crop of the "
                    f"target region. {s.prompt}"
                )
            r_zoom = engine.generate(
                [img, zoom_crop], z_prompt, max_new_tokens=max_tok, run_audit=False, task_type=s.task_type
            )

            routes = {
                "fast": {
                    "pred": r_fast["pred"],
                    "correct": grade_answer(r_fast["pred"], s.gt, s.task_type, img_wh=(width, height)),
                    "latency_ms": r_fast["latency_ms"],
                    "vis_tokens": r_fast["vis_tokens"],
                    "gen_tokens": r_fast["gen_tokens"],
                },
                "zoom": {
                    "pred": r_zoom["pred"],
                    "correct": grade_answer(r_zoom["pred"], s.gt, s.task_type, img_wh=(width, height)),
                    "latency_ms": r_zoom["latency_ms"],
                    "vis_tokens": r_zoom["vis_tokens"],
                },
            }

            if args.run_cot and bmeta.supports_cot:
                end_fmt = (
                    "'Final Answer: Yes' or 'Final Answer: No'"
                    if s.task_type == "yes_no"
                    else "'Final Answer: A/B/C/D'"
                )
                cot_prompt = (
                    f"{s.raw_question}\nLook closely at the image. Describe ONLY the exact visual "
                    f"evidence you directly observe (2 concise sentences), then end strictly with {end_fmt}."
                )
                r_cot = engine.generate(
                    img, cot_prompt, max_new_tokens=cfg.cot_max_tokens, run_audit=False, task_type=s.task_type
                )
                routes["cot"] = {
                    "pred": r_cot["pred"],
                    "correct": grade_answer(r_cot["pred"], s.gt, s.task_type, is_cot=True, img_wh=(width, height)),
                    "latency_ms": r_cot["latency_ms"],
                    "gen_tokens": r_cot["gen_tokens"],
                }

            r_react = engine.run_verbalized_react(img, s.raw_question, s.task_type)

            cache[s.sample_id] = {
                "meta": {
                    "dataset": bname,
                    "subset": s.subset,
                    "gt": s.gt,
                    "task_type": s.task_type,
                    "target_phrase": s.target_phrase,
                    "img_wh": (width, height),
                    "downscale_ratio": round((width * height) / float(cfg.max_pixels), 3),
                    "gpu": gpu_name,
                },
                "audit": r_fast["audit"],
                "causal": {
                    "cos_blind": cos_blind,
                    "cos_blur": cos_blur,
                    "blind_ms": blind_ms,
                    "blur_ms": blur_ms,
                },
                "h_img_key": {l: r_fast["h_img"][l] for l in engine.key_rep_layers},
                "blackbox": {
                    "first_tok_entropy": r_fast["first_tok_entropy"],
                    "mean_seq_entropy": r_fast["mean_seq_entropy"],
                    "first_tok_maxprob": r_fast["first_tok_maxprob"],
                    "option_probs": r_fast["option_probs"],
                    "verbalized_conf": r_react["verbalized_conf"],
                    "react_called_tool": r_react["react_called_tool"],
                },
                "routes": routes,
            }

            if need_2d and r_fast["qual_maps"] is not None:
                qviz[s.sample_id] = {
                    "prompt": s.raw_question,
                    "gt": s.gt,
                    "fast_correct": routes["fast"]["correct"],
                    "crop_bbox": crop_bbox,
                    "maps": r_fast["qual_maps"],
                }

            if (idx + 1) % cfg.save_every == 0 or (idx + 1) == len(pending_a):
                atomic_save_pickle(cache, cpath)
                if qviz:
                    atomic_save_pickle(qviz, qpath)

        # --- Pass B: GroundingDINO-Tiny Visual Prompting Fallback ---
        if not args.no_gdino:
            pending_b = [s for s in samples if "gdino" not in cache[s.sample_id]["routes"]]
            for idx, s in enumerate(tqdm(pending_b, desc=f"{bname} Pass B GDINO")):
                img = s.load_image()
                width, height = img.size
                max_tok = 18 if s.task_type == "grounding" else 10
                bb, conf, det_ms = gdino.detect_top_box(img, s.target_phrase)

                if bb is not None:
                    vp_img = draw_visual_prompt_box(img, bb)
                    vp_crop = crop_normalized_bbox(img, bb, pad=0.08)
                    if s.task_type == "grounding":
                        gp = (
                            f"Image 1 highlights a candidate box for '{s.target_phrase}' in red. "
                            f"Image 2 is its zoomed crop. Give the exact click point in Image 1 coordinates. {s.prompt}"
                        )
                    else:
                        gp = (
                            f"Image 1 highlights '{s.target_phrase}' in a red box (conf {conf:.2f}). "
                            f"Image 2 is a zoomed crop of that box. {s.prompt}"
                        )
                    r_gd = engine.generate(
                        [vp_img, vp_crop], gp, max_new_tokens=max_tok, run_audit=False, task_type=s.task_type
                    )
                else:
                    r_gd = engine.generate(img, s.prompt, max_new_tokens=max_tok, run_audit=False, task_type=s.task_type)

                cache[s.sample_id]["routes"]["gdino"] = {
                    "pred": r_gd["pred"],
                    "correct": grade_answer(r_gd["pred"], s.gt, s.task_type, img_wh=(width, height)),
                    "latency_ms": round(det_ms + r_gd["latency_ms"], 1),
                    "gdino_det_ms": round(det_ms, 1),
                    "gdino_vlm_ms": r_gd["latency_ms"],
                    "gdino_conf": round(conf, 4),
                    "gdino_bbox": bb,
                }
                if s.sample_id in qviz:
                    qviz[s.sample_id]["gdino_bbox"] = bb
                if (idx + 1) % cfg.save_every == 0 or (idx + 1) == len(pending_b):
                    atomic_save_pickle(cache, cpath)
                    if qviz:
                        atomic_save_pickle(qviz, qpath)

        # --- Pass C: Native High-Res Single-Image Fallback (Qwen2.5-VL on ScreenSpot) ---
        if bmeta.supports_highres and spec.family == "qwen25vl":
            pending_c = [s for s in samples if "highres" not in cache[s.sample_id]["routes"]]
            if pending_c:
                hr_proc = AutoProcessor.from_pretrained(
                    spec.hf_id, min_pixels=cfg.min_pixels, max_pixels=cfg.highres_max_pixels
                )
                for idx, s in enumerate(tqdm(pending_c, desc=f"{bname} Pass C High-Res")):
                    img = s.load_image()
                    width, height = img.size
                    r_hr = engine.generate_highres_qwen(img, s.prompt, hr_proc, max_new_tokens=18)
                    cache[s.sample_id]["routes"]["highres"] = {
                        "pred": r_hr["pred"],
                        "correct": grade_answer(
                            r_hr["pred"],
                            s.gt,
                            s.task_type,
                            img_wh=(width, height),
                            max_pixels=cfg.highres_max_pixels,
                        ),
                        "latency_ms": r_hr["latency_ms"],
                        "vis_tokens": r_hr["vis_tokens"],
                    }
                    if (idx + 1) % cfg.save_every == 0 or (idx + 1) == len(pending_c):
                        atomic_save_pickle(cache, cpath)
                del hr_proc
                gc.collect()
                torch.cuda.empty_cache()

        atomic_save_pickle(cache, cpath)
        logger.info("[DONE] %s complete (%d samples) -> %s", bname.upper(), len(cache), cpath)

    gdino.unload()
    log_vram(logger, "End of Extraction")


if __name__ == "__main__":
    main()
