"""Zero-overhead PyTorch forward hooks for pre-generation white-box VLM auditing.

Captures:
  1. Vision-encoder-only (1D ViT) self-similarity entropy baseline.
  2. Value-norm-weighted, attention-sink-filtered grounding-head attention maps
     and 2D spatial dispersion (plus foveated crop localization) during prefill.
  3. Last-prompt-token residual states across 9 relative depths for causal
     counterfactual probing and PCA-32 Representation Engineering (RepE).

Supports both Qwen2.5-VL (M-RoPE, dynamic native resolution) and LLaVA-NeXT
(1D RoPE, AnyRes + 24x24 CLIP ViT-L/14 base tile).

Author: Zaryab Rahman
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lbyl.config import AuditConfig, ModelSpec


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, seq_len, head_dim).reshape(
        bsz, n_kv * n_rep, seq_len, head_dim
    )


def _apply_mrope_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attn_module: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 4:
        rs = getattr(attn_module, "rope_scaling", None) or getattr(
            attn_module.config, "rope_scaling", {}
        )
        sections = list(rs.get("mrope_section", [16, 24, 24])) * 2
        cos = torch.cat(
            [m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1
        ).unsqueeze(1)
        sin = torch.cat(
            [m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1
        ).unsqueeze(1)
    elif cos.ndim == 3:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _apply_rope_1d(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class BaseWhiteBoxAuditor(ABC):
    """Abstract base class managing prefill-stage white-box hooks."""

    def __init__(
        self,
        model: nn.Module,
        attn_layers: Sequence[int],
        rep_fracs: Sequence[float],
        cfg: AuditConfig,
    ) -> None:
        self.layers = self._resolve_decoder_layers(model)
        self.visual = self._resolve_visual_module(model)
        n_layers = len(self.layers)
        self.attn_layers: List[int] = [l for l in attn_layers if l < n_layers]
        self.rep_layers: List[int] = sorted(
            {min(int(n_layers * frac), n_layers - 1) for frac in rep_fracs}
        )
        self.mid_attn_layer: int = self.attn_layers[len(self.attn_layers) // 2]
        self.sink_sigmas: List[float] = list(cfg.sink_sigmas)
        self.default_sigma: float = cfg.default_sink_sigma
        self.crop_ratio: float = cfg.zoom_crop_ratio

        self.audit_attn: bool = False
        self.capture_hidden: bool = False
        self.save_2d_maps: bool = False
        self.vis_mask: Optional[torch.Tensor] = None
        self.grid_hw: Optional[Tuple[int, int]] = None

        self.attn_cache: Dict[int, Dict[str, Any]] = {}
        self.hidden_cache: Dict[int, np.ndarray] = {}
        self.qual_maps: Optional[Dict[str, Any]] = None
        self.vit_only_entropy: Optional[float] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    @abstractmethod
    def _resolve_decoder_layers(self, model: nn.Module) -> nn.ModuleList:
        ...

    @abstractmethod
    def _resolve_visual_module(self, model: nn.Module) -> nn.Module:
        ...

    @abstractmethod
    def _extract_vit_patches(self, output: Any) -> torch.Tensor:
        ...

    @abstractmethod
    def _make_attn_hook(self, layer_idx: int):
        ...

    def _register_hooks(self) -> None:
        def vit_hook(module: nn.Module, args: Any, output: Any) -> None:
            if not self.audit_attn:
                return
            with torch.no_grad():
                vf = self._extract_vit_patches(output)
                z = F.normalize(vf.float(), dim=-1)
                probs = F.softmax(torch.matmul(z, z.transpose(-2, -1)) / 0.1, dim=-1)
                ent = -(probs * torch.log(probs + 1e-8)).sum(dim=-1) / math.log(
                    max(2, probs.shape[-1])
                )
                self.vit_only_entropy = float(ent.mean().item())

        self._handles.append(self.visual.register_forward_hook(vit_hook))
        for l_idx in self.attn_layers:
            self._handles.append(
                self.layers[l_idx].self_attn.register_forward_hook(
                    self._make_attn_hook(l_idx), with_kwargs=True
                )
            )
        for l_idx in self.rep_layers:
            self._handles.append(
                self.layers[l_idx].register_forward_hook(self._make_residual_hook(l_idx))
            )

    def _make_residual_hook(self, layer_idx: int):
        def hook_fn(module: nn.Module, args: Any, output: Any) -> None:
            if not self.capture_hidden:
                return
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1:
                self.hidden_cache[layer_idx] = (
                    h[0, -1, :].detach().float().cpu().numpy().astype(np.float16)
                )

        return hook_fn

    def _compute_desunk_metrics(
        self,
        layer_idx: int,
        p_raw: torch.Tensor,
        a_vis: torch.Tensor,
        v_vis_norms: torch.Tensor,
        eff_attn: torch.Tensor,
        sink_score: torch.Tensor,
        rho_heads: torch.Tensor,
        coords_x: torch.Tensor,
        coords_y: torch.Tensor,
        grid_hw: Tuple[int, int],
        n_vis: int,
    ) -> None:
        """Compute sink-masked entropy, 2D spatial dispersion, peak localization, and optional 2D dump."""
        h_raw = float((-(p_raw * torch.log(p_raw + 1e-8)).sum() / math.log(n_vis)).item())
        s_mean, s_std = sink_score.mean(), sink_score.std() + 1e-8

        h_desunk_map: Dict[float, float] = {}
        d_spatial_map: Dict[float, float] = {}
        p_def: Optional[torch.Tensor] = None
        clean_def: Optional[torch.Tensor] = None

        for sig in self.sink_sigmas:
            clean = sink_score <= (s_mean + sig * s_std)
            if clean.sum() < 4:
                clean = torch.ones_like(clean, dtype=torch.bool)
            ec = eff_attn[clean]
            pc = ec / (ec.sum() + 1e-8)
            h_desunk_map[sig] = float(
                (-(pc * torch.log(pc + 1e-8)).sum() / math.log(len(pc))).item()
            )
            cx, cy = coords_x[clean], coords_y[clean]
            mux, muy = (pc * cx).sum(), (pc * cy).sum()
            d_spatial_map[sig] = float(
                (2.0 * (pc * ((cx - mux) ** 2 + (cy - muy) ** 2)).sum()).item()
            )
            if abs(sig - self.default_sigma) < 1e-6:
                p_def, clean_def = pc, clean

        assert p_def is not None and clean_def is not None
        h_g, w_g = grid_hw
        if self.save_2d_maps and layer_idx == self.mid_attn_layer and (h_g * w_g == n_vis):
            desunk_full = torch.zeros_like(eff_attn)
            desunk_full[clean_def] = p_def
            self.qual_maps = {
                "grid_hw": (h_g, w_g),
                "raw_2d": p_raw.view(h_g, w_g).cpu().numpy().astype(np.float16),
                "desunk_2d": desunk_full.view(h_g, w_g).cpu().numpy().astype(np.float16),
                "sink_2d": (~clean_def).view(h_g, w_g).cpu().numpy().astype(np.bool_),
            }

        k_top = max(1, len(p_def) // 10)
        tvals, tidx = torch.topk(p_def, k=k_top)
        tw = tvals / (tvals.sum() + 1e-8)
        px = float((tw * coords_x[clean_def][tidx]).sum().item())
        py = float((tw * coords_y[clean_def][tidx]).sum().item())

        self.attn_cache[layer_idx] = {
            "H_raw": h_raw,
            "H_desunk": h_desunk_map,
            "D_spatial": d_spatial_map,
            "n_sinks_removed": int((~clean_def).sum().item()),
            "rho_vis_heads": rho_heads.cpu().numpy().astype(np.float16),
            "peak_xy": (px, py),
        }

    def prepare_hidden_only(self) -> None:
        self.hidden_cache = {}
        self.audit_attn = False
        self.capture_hidden = True

    def disable(self) -> None:
        self.audit_attn = False
        self.capture_hidden = False
        self.save_2d_maps = False

    def collect_visual_audit(
        self,
    ) -> Tuple[Dict[str, Any], Dict[int, np.ndarray], Optional[Dict[str, Any]]]:
        self.disable()
        peaks = [v["peak_xy"] for v in self.attn_cache.values() if "peak_xy" in v]
        px = float(np.median([p[0] for p in peaks])) if peaks else 0.5
        py = float(np.median([p[1] for p in peaks])) if peaks else 0.5
        half = self.crop_ratio / 2.0
        x1, y1 = max(0.0, px - half), max(0.0, py - half)
        x2, y2 = min(1.0, x1 + self.crop_ratio), min(1.0, y1 + self.crop_ratio)
        x1, y1 = max(0.0, x2 - self.crop_ratio), max(0.0, y2 - self.crop_ratio)
        audit_summary = {
            "vit_only_entropy": self.vit_only_entropy,
            "layers": dict(self.attn_cache),
            "foveated_crop_bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
        }
        return audit_summary, dict(self.hidden_cache), self.qual_maps

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class Qwen25VLAuditor(BaseWhiteBoxAuditor):
    """White-box auditor tailored to Qwen2.5-VL (M-RoPE + dynamic native patch grid)."""

    def _resolve_decoder_layers(self, model: nn.Module) -> nn.ModuleList:
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            return model.model.language_model.layers
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        raise AttributeError("Could not locate Qwen2.5-VL decoder layers.")

    def _resolve_visual_module(self, model: nn.Module) -> nn.Module:
        if hasattr(model, "visual"):
            return model.visual
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            return model.model.visual
        raise AttributeError("Could not locate Qwen2.5-VL visual encoder.")

    def _extract_vit_patches(self, output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            vf = output
        elif getattr(output, "pooler_output", None) is not None:
            vf = output.pooler_output
        elif getattr(output, "last_hidden_state", None) is not None:
            vf = output.last_hidden_state
        elif isinstance(output, (tuple, list)) and output:
            vf = output[0]
        else:
            raise TypeError(f"Unexpected Qwen visual output type: {type(output)}")
        if vf.ndim == 3:
            vf = vf[0]
        if vf.shape[0] > 512:
            vf = vf[:: max(1, vf.shape[0] // 512)]
        return vf

    def prepare_visual_audit(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        image_pad_id: int,
        save_2d: bool = False,
    ) -> None:
        self.attn_cache, self.hidden_cache = {}, {}
        self.qual_maps = None
        self.vit_only_entropy = None
        self.vis_mask = input_ids[0] == image_pad_id
        self.grid_hw = (
            int(image_grid_thw[0, 1].item()) // 2,
            int(image_grid_thw[0, 2].item()) // 2,
        )
        self.save_2d_maps = save_2d
        self.audit_attn = True
        self.capture_hidden = True

    def _make_attn_hook(self, layer_idx: int):
        def hook_fn(module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> None:
            if not self.audit_attn or self.vis_mask is None or self.grid_hw is None:
                return
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if hidden_states is None or pos_emb is None:
                return
            bsz, q_len, _ = hidden_states.shape
            if q_len <= 1:
                return

            with torch.no_grad():
                cfg = getattr(module.config, "text_config", module.config)
                n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
                h_dim = getattr(module, "head_dim", cfg.hidden_size // n_h)

                q = module.q_proj(hidden_states).view(bsz, q_len, n_h, h_dim).transpose(1, 2)
                k = module.k_proj(hidden_states).view(bsz, q_len, n_kv, h_dim).transpose(1, 2)
                v = module.v_proj(hidden_states).view(bsz, q_len, n_kv, h_dim).transpose(1, 2)

                cos, sin = pos_emb
                q, k = _apply_mrope_safe(q, k, cos, sin, module)
                k = _repeat_kv(k, n_h // n_kv)
                v = _repeat_kv(v, n_h // n_kv)

                logits = torch.matmul(q[:, :, -1:, :], k.transpose(-2, -1)) * (h_dim**-0.5)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).squeeze(1)

                vis_idx = torch.where(self.vis_mask)[0]
                non_vis_idx = torch.where(~self.vis_mask)[0]
                n_vis = len(vis_idx)
                if n_vis < 4:
                    return

                h_g, w_g = self.grid_hw
                ys = (torch.arange(h_g, device=hidden_states.device, dtype=torch.float32) + 0.5) / h_g
                xs = (torch.arange(w_g, device=hidden_states.device, dtype=torch.float32) + 0.5) / w_g
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                coords_x, coords_y = gx.reshape(-1)[:n_vis], gy.reshape(-1)[:n_vis]

                raw_a = probs[:, vis_idx].mean(dim=0)
                p_raw = raw_a / (raw_a.sum() + 1e-8)

                v_vis = v[0, :, vis_idx, :].float()
                v_txt = v[0, :, non_vis_idx, :].float()
                a_vis = probs[:, vis_idx]
                a_txt = probs[:, non_vis_idx]

                v_vis_norms = v_vis.norm(dim=-1)
                sink_score = a_vis.mean(dim=0) / (v_vis_norms.mean(dim=0) + 1e-6)
                s_mean, s_std = sink_score.mean(), sink_score.std() + 1e-8
                def_clean = sink_score <= (s_mean + self.default_sigma * s_std)
                if def_clean.sum() < 4:
                    def_clean = torch.ones_like(def_clean, dtype=torch.bool)

                vis_vec_n = (
                    a_vis[:, def_clean].unsqueeze(-1) * v_vis[:, def_clean, :]
                ).sum(dim=1).norm(dim=-1)
                txt_vec_n = (a_txt.unsqueeze(-1) * v_txt).sum(dim=1).norm(dim=-1)
                rho_heads = vis_vec_n / (vis_vec_n + txt_vec_n + 1e-8)

                head_w = (rho_heads**2) / ((rho_heads**2).sum() + 1e-8)
                eff_attn = (head_w.unsqueeze(-1) * a_vis * v_vis_norms).sum(dim=0)

                self._compute_desunk_metrics(
                    layer_idx=layer_idx,
                    p_raw=p_raw,
                    a_vis=a_vis,
                    v_vis_norms=v_vis_norms,
                    eff_attn=eff_attn,
                    sink_score=sink_score,
                    rho_heads=rho_heads,
                    coords_x=coords_x,
                    coords_y=coords_y,
                    grid_hw=self.grid_hw,
                    n_vis=n_vis,
                )

        return hook_fn


class LlavaNextAuditor(BaseWhiteBoxAuditor):
    """White-box auditor tailored to LLaVA-NeXT (1D RoPE + 24x24 CLIP ViT-L/14 base grid)."""

    BASE_GRID_HW = (24, 24)
    BASE_N_PATCHES = 576

    def _resolve_decoder_layers(self, model: nn.Module) -> nn.ModuleList:
        if hasattr(model, "model") and hasattr(model.model, "language_model"):
            return model.model.language_model.layers
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            return model.language_model.model.layers
        if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
            return model.language_model.layers
        raise AttributeError("Could not locate LLaVA-NeXT decoder layers.")

    def _resolve_visual_module(self, model: nn.Module) -> nn.Module:
        if hasattr(model, "model") and hasattr(model.model, "vision_tower"):
            return model.model.vision_tower
        if hasattr(model, "vision_tower"):
            return model.vision_tower
        raise AttributeError("Could not locate LLaVA-NeXT CLIP vision tower.")

    def _extract_vit_patches(self, output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            t = output
        elif getattr(output, "hidden_states", None) is not None:
            t = output.hidden_states[-2]
        elif getattr(output, "last_hidden_state", None) is not None:
            t = output.last_hidden_state
        elif isinstance(output, (tuple, list)):
            t = output[0]
        else:
            raise TypeError(f"Unexpected CLIP vision output type: {type(output)}")
        base = t[0] if t.ndim == 3 else t
        return base[1:] if base.shape[0] == (self.BASE_N_PATCHES + 1) else base

    def prepare_visual_audit(
        self,
        input_ids: torch.Tensor,
        image_token_id: int,
        save_2d: bool = False,
    ) -> None:
        self.attn_cache, self.hidden_cache = {}, {}
        self.qual_maps = None
        self.vit_only_entropy = None
        self.vis_mask = input_ids[0] == image_token_id
        self.grid_hw = self.BASE_GRID_HW
        self.save_2d_maps = save_2d
        self.audit_attn = True
        self.capture_hidden = True

    def _make_attn_hook(self, layer_idx: int):
        def hook_fn(module: nn.Module, args: Any, kwargs: Dict[str, Any], output: Any) -> None:
            if not self.audit_attn or self.vis_mask is None:
                return
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            if hidden_states is None or pos_emb is None:
                return
            bsz, q_len, _ = hidden_states.shape
            if q_len <= 1 or len(self.vis_mask) != q_len:
                return

            with torch.no_grad():
                cfg = getattr(module.config, "text_config", module.config)
                n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
                h_dim = getattr(module, "head_dim", cfg.hidden_size // n_h)

                q = module.q_proj(hidden_states).view(bsz, q_len, n_h, h_dim).transpose(1, 2)
                k = module.k_proj(hidden_states).view(bsz, q_len, n_kv, h_dim).transpose(1, 2)
                v = module.v_proj(hidden_states).view(bsz, q_len, n_kv, h_dim).transpose(1, 2)

                cos, sin = pos_emb
                q, k = _apply_rope_1d(q, k, cos, sin)
                k = _repeat_kv(k, n_h // n_kv)
                v = _repeat_kv(v, n_h // n_kv)

                logits = torch.matmul(q[:, :, -1:, :], k.transpose(-2, -1)) * (h_dim**-0.5)
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).squeeze(1)

                all_vis_idx = torch.where(self.vis_mask)[0]
                non_vis_idx = torch.where(~self.vis_mask)[0]
                if len(all_vis_idx) < self.BASE_N_PATCHES:
                    return

                vis_idx = all_vis_idx[: self.BASE_N_PATCHES]
                h_g, w_g = self.BASE_GRID_HW
                ys = (torch.arange(h_g, device=hidden_states.device, dtype=torch.float32) + 0.5) / h_g
                xs = (torch.arange(w_g, device=hidden_states.device, dtype=torch.float32) + 0.5) / w_g
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                coords_x, coords_y = gx.reshape(-1), gy.reshape(-1)

                raw_a = probs[:, vis_idx].mean(dim=0)
                p_raw = raw_a / (raw_a.sum() + 1e-8)

                v_vis = v[0, :, vis_idx, :].float()
                v_all_vis = v[0, :, all_vis_idx, :].float()
                v_txt = v[0, :, non_vis_idx, :].float()
                a_vis = probs[:, vis_idx]
                a_all_vis = probs[:, all_vis_idx]
                a_txt = probs[:, non_vis_idx]

                v_vis_norms = v_vis.norm(dim=-1)
                sink_score = a_vis.mean(dim=0) / (v_vis_norms.mean(dim=0) + 1e-6)

                vis_vec_n = (a_all_vis.unsqueeze(-1) * v_all_vis).sum(dim=1).norm(dim=-1)
                txt_vec_n = (a_txt.unsqueeze(-1) * v_txt).sum(dim=1).norm(dim=-1)
                rho_heads = vis_vec_n / (vis_vec_n + txt_vec_n + 1e-8)

                head_w = (rho_heads**2) / ((rho_heads**2).sum() + 1e-8)
                eff_attn = (head_w.unsqueeze(-1) * a_vis * v_vis_norms).sum(dim=0)

                self._compute_desunk_metrics(
                    layer_idx=layer_idx,
                    p_raw=p_raw,
                    a_vis=a_vis,
                    v_vis_norms=v_vis_norms,
                    eff_attn=eff_attn,
                    sink_score=sink_score,
                    rho_heads=rho_heads,
                    coords_x=coords_x,
                    coords_y=coords_y,
                    grid_hw=self.BASE_GRID_HW,
                    n_vis=self.BASE_N_PATCHES,
                )

        return hook_fn


def build_auditor(model: nn.Module, spec: ModelSpec, cfg: AuditConfig) -> BaseWhiteBoxAuditor:
    """Factory returning the appropriate architecture-specific white-box auditor."""
    if spec.family == "qwen25vl":
        return Qwen25VLAuditor(model, spec.attn_layers, spec.rep_fracs, cfg)
    if spec.family == "llava_next":
        return LlavaNextAuditor(model, spec.attn_layers, spec.rep_fracs, cfg)
    raise ValueError(f"Unknown model family: {spec.family}")
