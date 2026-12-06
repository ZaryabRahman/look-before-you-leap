"""Unified VLM inference, causal counterfactual prefill, and GroundingDINO fallback engine.

Author: Zaryab Rahman
"""

from __future__ import annotations

import gc
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaNextForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.utils import logging as hf_logging

from lbyl.auditing.hooks import BaseWhiteBoxAuditor, LlavaNextAuditor, Qwen25VLAuditor, build_auditor
from lbyl.config import AuditConfig, ModelSpec
from lbyl.utils import log_vram, make_heavy_blur

logger = logging.getLogger(__name__)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class VLMInferenceEngine:
    """Unified generation and white-box auditing harness for Qwen2.5-VL and LLaVA-NeXT."""

    def __init__(self, spec: ModelSpec, cfg: AuditConfig) -> None:
        self.spec = spec
        self.cfg = cfg

        quant_cfg = None
        if spec.load_in_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        load_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": torch.bfloat16,
        }
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg

        if spec.family == "qwen25vl":
            self.processor = AutoProcessor.from_pretrained(
                spec.hf_id, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels
            )
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                spec.hf_id, **load_kwargs
            )
            self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        elif spec.family == "llava_next":
            self.processor = AutoProcessor.from_pretrained(spec.hf_id)
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                spec.hf_id, **load_kwargs
            )
            hf_logging.set_verbosity_error()
            self.model.generation_config.max_length = None
            self.image_token_id = getattr(
                self.model.config, "image_token_index", None
            ) or self.processor.tokenizer.convert_tokens_to_ids("<image>")
        else:
            raise ValueError(f"Unsupported model family: {spec.family}")

        self.model.eval()
        self.opt_ids: Dict[str, List[int]] = {
            "yes_no": [
                self.processor.tokenizer.encode("Yes", add_special_tokens=False)[0],
                self.processor.tokenizer.encode("No", add_special_tokens=False)[0],
            ],
            "mcq": [
                self.processor.tokenizer.encode(c, add_special_tokens=False)[0]
                for c in ("A", "B", "C", "D")
            ],
        }
        self.auditor: BaseWhiteBoxAuditor = build_auditor(self.model, spec, cfg)
        logger.info(
            "Initialized %s (%d layers) | Rep layers: %s",
            spec.hf_id,
            len(self.auditor.layers),
            self.auditor.rep_layers,
        )
        log_vram(logger, spec.key)

    @property
    def key_rep_layers(self) -> List[int]:
        """Return the ~75% and ~85% depth layers used for PCA-32 RepE probing."""
        return [self.auditor.rep_layers[-3], self.auditor.rep_layers[-2]]

    def _prepare_inputs(
        self,
        images: Optional[Union[Image.Image, List[Image.Image]]],
        prompt_text: str,
        processor_override: Any = None,
    ) -> Dict[str, torch.Tensor]:
        proc = processor_override or self.processor

        if self.spec.family == "qwen25vl":
            from qwen_vl_utils import process_vision_info

            if images is None:
                messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
                txt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                return proc(text=[txt], return_tensors="pt").to(self.model.device)
            img_list = images if isinstance(images, list) else [images]
            content = [{"type": "image", "image": img} for img in img_list] + [
                {"type": "text", "text": prompt_text}
            ]
            messages = [{"role": "user", "content": content}]
            txt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            img_in, vid_in = process_vision_info(messages)
            return proc(
                text=[txt], images=img_in, videos=vid_in, padding=True, return_tensors="pt"
            ).to(self.model.device)

        # LLaVA-NeXT input preparation
        if getattr(proc, "chat_template", None):
            if images is None:
                conv = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
                txt = proc.apply_chat_template(conv, add_generation_prompt=True)
                return proc(text=txt, return_tensors="pt").to(self.model.device)
            img_list = images if isinstance(images, list) else [images]
            conv = [
                {
                    "role": "user",
                    "content": [{"type": "image"} for _ in img_list]
                    + [{"type": "text", "text": prompt_text}],
                }
            ]
            txt = proc.apply_chat_template(conv, add_generation_prompt=True)
        else:
            if images is None:
                txt = f"USER: {prompt_text}\nASSISTANT:"
                return proc(text=txt, return_tensors="pt").to(self.model.device)
            img_list = images if isinstance(images, list) else [images]
            txt = f"USER: {'<image>' * len(img_list)}\n{prompt_text}\nASSISTANT:"

        inp = proc(images=img_list, text=txt, return_tensors="pt").to(self.model.device)
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        return inp

    def warmup(self, n_steps: int = 3) -> None:
        """Warm up CUDA kernels before latency benchmarking."""
        dummy = Image.new("RGB", (336, 336), color=(128, 128, 128))
        for _ in range(n_steps):
            self.generate(dummy, "Answer Yes or No.", max_new_tokens=4, run_audit=False)
        logger.info("CUDA warmup complete (%d steps).", n_steps)

    @torch.no_grad()
    def generate(
        self,
        images: Union[Image.Image, List[Image.Image]],
        prompt_text: str,
        *,
        max_new_tokens: int = 12,
        run_audit: bool = False,
        save_2d: bool = False,
        task_type: str = "yes_no",
    ) -> Dict[str, Any]:
        """Run deterministic greedy decoding with optional pre-generation white-box auditing."""
        inputs = self._prepare_inputs(images, prompt_text)
        n_vis = int((inputs["input_ids"][0] == self.image_token_id).sum().item())

        if run_audit:
            if isinstance(self.auditor, Qwen25VLAuditor):
                self.auditor.prepare_visual_audit(
                    inputs["input_ids"], inputs["image_grid_thw"], self.image_token_id, save_2d=save_2d
                )
            elif isinstance(self.auditor, LlavaNextAuditor):
                self.auditor.prepare_visual_audit(
                    inputs["input_ids"], self.image_token_id, save_2d=save_2d
                )
        else:
            self.auditor.disable()

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if self.spec.family == "llava_next":
            gen_kwargs["pad_token_id"] = self.processor.tokenizer.eos_token_id

        _sync_cuda()
        t0 = time.perf_counter()
        out = self.model.generate(**inputs, **gen_kwargs)
        _sync_cuda()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        audit_dict, h_img, qual_maps = (
            self.auditor.collect_visual_audit() if run_audit else (None, None, None)
        )
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1] :]
        pred_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        seq_ents: List[float] = []
        for step_logits in out.scores[: min(8, len(out.scores))]:
            probs = F.softmax(step_logits[0].float(), dim=-1)
            top_p, _ = torch.topk(probs, k=50)
            seq_ents.append(float(-(top_p * torch.log(top_p + 1e-10)).sum().item() / math.log(50)))

        first_logits = out.scores[0][0].float()
        first_maxp = float(F.softmax(first_logits, dim=-1).max().item())

        opt_probs: Optional[List[float]] = None
        if task_type in self.opt_ids:
            op = F.softmax(first_logits[self.opt_ids[task_type]], dim=-1)
            opt_probs = [round(float(v), 5) for v in op.cpu().tolist()]

        return {
            "pred": pred_text,
            "latency_ms": round(lat_ms, 1),
            "vis_tokens": n_vis,
            "gen_tokens": int(len(gen_ids)),
            "first_tok_entropy": round(seq_ents[0], 5),
            "mean_seq_entropy": round(float(np.mean(seq_ents)), 5),
            "first_tok_maxprob": round(first_maxp, 5),
            "option_probs": opt_probs,
            "audit": audit_dict,
            "h_img": h_img,
            "qual_maps": qual_maps,
        }

    @torch.no_grad()
    def run_causal_counterfactual_prefills(
        self,
        image: Image.Image,
        prompt_text: str,
        h_img: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, float], Dict[int, float], float, float]:
        """Measure 9-layer cosine invariance against (1) text-only blind prefill and (2) same-length blur."""
        self.auditor.prepare_hidden_only()
        inp_blind = self._prepare_inputs(None, prompt_text)
        _sync_cuda()
        t0 = time.perf_counter()
        _ = self.model(**inp_blind, use_cache=False)
        _sync_cuda()
        blind_ms = (time.perf_counter() - t0) * 1000.0
        h_blind = dict(self.auditor.hidden_cache)

        self.auditor.prepare_hidden_only()
        inp_blur = self._prepare_inputs(make_heavy_blur(image), prompt_text)
        _sync_cuda()
        t1 = time.perf_counter()
        _ = self.model(**inp_blur, use_cache=False)
        _sync_cuda()
        blur_ms = (time.perf_counter() - t1) * 1000.0
        h_blur = dict(self.auditor.hidden_cache)
        self.auditor.disable()

        cos_blind: Dict[int, float] = {}
        cos_blur: Dict[int, float] = {}
        for l_idx in self.auditor.rep_layers:
            hi = h_img[l_idx].astype(np.float32)
            hb = h_blind[l_idx].astype(np.float32)
            hl = h_blur[l_idx].astype(np.float32)
            ni = float(np.linalg.norm(hi)) + 1e-8
            cos_blind[l_idx] = float(np.dot(hi, hb) / (ni * (float(np.linalg.norm(hb)) + 1e-8)))
            cos_blur[l_idx] = float(np.dot(hi, hl) / (ni * (float(np.linalg.norm(hl)) + 1e-8)))

        return cos_blind, cos_blur, round(blind_ms, 1), round(blur_ms, 1)

    def run_verbalized_react(
        self,
        image: Image.Image,
        raw_question: str,
        task_type: str,
    ) -> Dict[str, Any]:
        """Query the model for verbalized confidence (0-100) and ReAct tool-call decision."""
        ans_fmt = (
            "Yes or No"
            if task_type == "yes_no"
            else ("A, B, C, or D" if task_type == "mcq" else "(x, y)")
        )
        prompt = (
            f"{raw_question}\nRespond strictly in this format:\n"
            f"Answer: {ans_fmt}\nConfidence: <0-100>\nNeedTool: Yes or No"
        )
        res = self.generate(image, prompt, max_new_tokens=28, run_audit=False, task_type=task_type)
        txt = res["pred"]
        cm = re.search(r"confidence\s*:\s*(\d+)", txt, flags=re.IGNORECASE)
        tm = re.search(r"needtool\s*:\s*(yes|no)", txt, flags=re.IGNORECASE)
        return {
            "verbalized_conf": min(100, max(0, int(cm.group(1)))) / 100.0 if cm else 0.90,
            "react_called_tool": (tm.group(1).lower() == "yes") if tm else False,
        }

    @torch.no_grad()
    def generate_highres_qwen(
        self,
        image: Image.Image,
        prompt_text: str,
        hr_processor: Any,
        max_new_tokens: int = 18,
    ) -> Dict[str, Any]:
        """Run native High-Res (1600 visual tokens) fallback route for GUI grounding."""
        self.auditor.disable()
        inp = self._prepare_inputs(image, prompt_text, processor_override=hr_processor)
        n_vis_hr = int((inp["input_ids"][0] == self.image_token_id).sum().item())
        _sync_cuda()
        t0 = time.perf_counter()
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        _sync_cuda()
        hr_ms = (time.perf_counter() - t0) * 1000.0
        pred = hr_processor.tokenizer.decode(
            out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        return {"pred": pred, "latency_ms": round(hr_ms, 1), "vis_tokens": n_vis_hr}


class GroundingDINOHelper:
    """Lazy-loaded open-vocabulary GroundingDINO-Tiny detector for Route 3B visual prompting."""

    def __init__(self, cfg: AuditConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        self.device = device
        self.processor: Any = None
        self.model: Any = None

    def ensure_loaded(self) -> None:
        if self.model is None:
            self.processor = AutoProcessor.from_pretrained(self.cfg.gdino_id)
            self.model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(self.cfg.gdino_id)
                .to(self.device)
                .eval()
            )
            log_vram(logger, "GroundingDINO-Tiny")

    @torch.no_grad()
    def detect_top_box(
        self, image: Image.Image, target_phrase: str
    ) -> Tuple[Optional[List[float]], float, float]:
        """Return (normalized_bbox, confidence, latency_ms) for the highest-scoring detection."""
        self.ensure_loaded()
        width, height = image.size
        _sync_cuda()
        t0 = time.perf_counter()
        gd_in = self.processor(images=image, text=target_phrase, return_tensors="pt").to(self.device)
        gd_out = self.model(**gd_in)
        det = self.processor.post_process_grounded_object_detection(
            gd_out,
            gd_in["input_ids"],
            threshold=self.cfg.gdino_box_thresh,
            text_threshold=self.cfg.gdino_text_thresh,
            target_sizes=[(height, width)],
        )[0]
        _sync_cuda()
        det_ms = (time.perf_counter() - t0) * 1000.0

        if len(det["scores"]) == 0:
            return None, 0.0, det_ms

        best_idx = int(torch.argmax(det["scores"]).item())
        conf = float(det["scores"][best_idx].item())
        b = det["boxes"][best_idx].cpu().tolist()
        bbox_norm = [
            max(0.0, b[0] / width),
            max(0.0, b[1] / height),
            min(1.0, b[2] / width),
            min(1.0, b[3] / height),
        ]
        return bbox_norm, conf, det_ms

    def unload(self) -> None:
        if self.model is not None:
            del self.model, self.processor
            self.model = None
            self.processor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
