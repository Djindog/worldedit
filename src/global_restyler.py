"""Phase 3 (Framework A v6 — Fast HD 768x512): DPM++ PnP Structure-Locked SDXL + 2-Phase Sharp HD Base SD2 VAE Decoder.

Single Unified Framework Architecture:
- Stream 1 (21-ch SD2 Rectified Flow World Model + SpatialMemoryBank) ALWAYS generates canonical
  world latents `z_t` (4, 32, 48) — spatial structure, collisions, walking animation, Phase 2 edits.
- Phase 3 Global World Restyling operates ENTIRELY inside the SD2 VAE Decoding stage:
    * NO external FastStyleUNet, NO styled_canvas cropping, NO 8px edge stripes, NO external upscaler!
    * Branches cleanly from the ORIGINAL pretrained `Manojb/stable-diffusion-2-base` VAE Decoder
      (ZERO pixel-art bias!) + residual 2x Sub-Pixel HD Head (`HDStyleDecoderHead`) -> native **768x512 HD**
      at ~20+ FPS via CUDA Graph!
    * **Fast DPM++ 2M Karras PnP Structure-Locked SDXL Teachers (~3.5-4.5s for 3 diverse views!):**
      Pure unadapted Base SDXL (`disable_adapter()`), injecting canonical Self-Attention Q/K + `up_blocks`
      spatial features during the first ~45-52% of active steps at `960x640` with cached CLIP embeddings.
    * **2-Phase Ultra-Fast Sharp HD Adaptation (~6.5-7.5s, total switch ~11-14s!):**
      - Phase A (110 steps, `256x384` HD crops matching VGG16 native RF, `AdamW(fused=True)`): fast
        translation-equivariant convergence across all diverse village views.
      - Phase B (35 steps, FULL `512x768` HD frames, zero latent noise, precomputed VGG16 target features
        & Gram matrices): razor-sharp micro-detail polish!

Strict CreativeGen Rule Compliance:
- Pretrained generative checkpoints: ONLY `Manojb/stable-diffusion-2-base` & `stabilityai/stable-diffusion-xl-base-1.0`.
- Non-generative perceptual loss: `torchvision.models.vgg16` (ImageNet classifier, CPU-staged when idle).
- Zero real game frames, zero external upscalers, zero external style/ControlNet weights.
"""

from __future__ import annotations

import contextlib
import glob
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
from PIL import Image

from src.paths import pretrained_snapshot, project_path
from src.spatial_memory import SpatialMemoryBank


class HDStyleDecoderHead(nn.Module):
    """Lightweight residual 2x sub-pixel HD head (256x384 -> 512x768) inside the Style-Adapted SD2 VAE Decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(128 + 3, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.res = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
        self.up = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 32 * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
        )
        # Zero-init final conv so adaptation starts cleanly from bilinear-upscaled pretrained SD2 VAE Decoder
        nn.init.zeros_(self.up[-1].weight)
        nn.init.zeros_(self.up[-1].bias)

    def forward(self, feat_256: torch.Tensor, rgb_256: torch.Tensor) -> torch.Tensor:
        base_512 = F.interpolate(rgb_256, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.stem(torch.cat([feat_256, rgb_256], dim=1))
        h = h + self.res(h)
        return base_512 + self.up(h)


def decode_sd2_with_features(vae: AutoencoderKL, z_unscaled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run SD2 VAE Decoder and return both penultimate 128-ch features and 256x384 RGB."""
    dec = vae.decoder
    h = vae.post_quant_conv(z_unscaled)
    h = dec.conv_in(h)
    h = dec.mid_block(h)
    for up_block in dec.up_blocks:
        h = up_block(h)
    h = dec.conv_norm_out(h)
    feat = dec.conv_act(h)
    rgb_256 = dec.conv_out(feat)
    return feat, rgb_256


# ---------------------------------------------------------------------------------------------------------------------
# Phase 3 Track A: open-vocabulary HD decoder. A frozen SD2 OpenCLIP text embedding of the style prompt drives FiLM
# (per-channel scale / bias) after a fixed set of convolutions; since FiLM follows a convolution, it folds exactly into
# that convolution's weight and bias, so a new prompt becomes three ordinary state dicts (same names and shapes as a
# preset) and the engine's captured CUDA graph is reused unchanged.
# ---------------------------------------------------------------------------------------------------------------------
FILM_DECODER_CONVS = [f"up_blocks.{i}.resnets.{j}.conv2" for i in range(4) for j in range(3)] + ["conv_out"]
FILM_HEAD_CONVS = ["stem.0", "res.0", "res.2", "up.1", "up.4", "up.6"]


class FiLMHyperNet(nn.Module):
    """text embedding (1024) -> (gamma, beta) for every FiLM channel; zero-initialised output = identity FiLM"""

    def __init__(self, channels: List[int], emb_dim: int = 1024, hidden: int = 512) -> None:
        super().__init__()
        self.channels = list(channels)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * sum(self.channels)))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, emb: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        out = self.mlp(emb)
        g, b = out.chunk(2, dim=-1)
        g = 1.0 + 0.75 * torch.tanh(g)
        res, k = [], 0
        for c in self.channels:
            res.append((g[:, k:k + c], b[:, k:k + c]))
            k += c
        return res


def fold_film(sd: Dict[str, torch.Tensor], convs: List[str], films: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """W' = gamma * W (per output channel), b' = gamma * b + beta: exact for FiLM applied right after the conv"""
    out = dict(sd)
    for name, (g, b) in zip(convs, films):
        w, bias = sd[name + ".weight"].float(), sd[name + ".bias"].float()
        g, b = g.reshape(-1).float().to(w.device), b.reshape(-1).float().to(w.device)
        out[name + ".weight"] = (w * g.view(-1, 1, 1, 1)).to(sd[name + ".weight"].dtype)
        out[name + ".bias"] = (bias * g + b).to(sd[name + ".bias"].dtype)
    return out


class OpenVocabHD:
    """Loads checkpoints/phase3_styles/openvocab/model.pt and turns any style prompt into a ready StyleDecoderSession."""

    def __init__(self, path: str, sd2_snapshot: str) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.base_dec, self.base_pq, self.base_hd = ck["decoder_sd"], ck["post_quant_sd"], ck["hd_head_sd"]
        self.hyper = FiLMHyperNet(ck["channels"]).eval()
        self.hyper.load_state_dict(ck["hyper_sd"])
        self.n_dec = len(FILM_DECODER_CONVS)
        self.seed = int(ck.get("seed", 42))
        self.tok = CLIPTokenizer.from_pretrained(sd2_snapshot, subfolder="tokenizer")
        self.text = CLIPTextModel.from_pretrained(sd2_snapshot, subfolder="text_encoder", torch_dtype=torch.float32).eval()

    @torch.no_grad()
    def embed(self, prompt: str) -> torch.Tensor:
        ids = self.tok([prompt], padding="max_length", max_length=self.tok.model_max_length, truncation=True,
                       return_tensors="pt").input_ids
        return self.text(ids).pooler_output

    @torch.no_grad()
    def session(self, prompt: str) -> StyleDecoderSession:
        films = self.hyper(self.embed(prompt))
        dec = fold_film(self.base_dec, FILM_DECODER_CONVS, films[:self.n_dec])
        hd = fold_film(self.base_hd, FILM_HEAD_CONVS, films[self.n_dec:])
        return StyleDecoderSession(style_prompt=prompt, seed=self.seed, decoder_sd=dec, post_quant_sd=self.base_pq,
                                   hd_head_sd=hd, switch_sec=0.0, num_teacher_tiles=0)


class _PnPAttnProcessor:
    """Zero-extra-weight Plug-and-Play Self-Attention Q/K Structure Injection for pure Base SDXL."""

    def __init__(self, state: Dict[str, float]) -> None:
        self.state = state

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, _, _ = hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_self = encoder_hidden_states is None
        if is_self:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        alpha_qk = self.state.get("alpha_qk", 0.0)
        if is_self and alpha_qk > 0.0 and batch_size == 3:
            query = torch.cat([query[:1], (1.0 - alpha_qk) * query[1:] + alpha_qk * query[:1]], dim=0)
            key = torch.cat([key[:1], (1.0 - alpha_qk) * key[1:] + alpha_qk * key[:1]], dim=0)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


class _VGGPerceptualStyleLoss(nn.Module):
    """Frozen non-generative VGG16 multi-layer perceptual + Gram texture loss with precomputed target support."""

    def __init__(self) -> None:
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features[:23].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([
            vgg[:4],    # relu1_2
            vgg[4:9],   # relu2_2
            vgg[9:16],  # relu3_3
            vgg[16:23], # relu4_2
        ])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.perc_weights = [1.3, 1.1, 0.75, 0.35]
        self.gram_weights = [1.6, 1.3, 0.9, 0.0]

    def extract(self, x_m11: torch.Tensor) -> List[torch.Tensor]:
        x = ((x_m11 + 1.0) * 0.5 - self.mean) / self.std
        feats: List[torch.Tensor] = []
        h = x
        for sl in self.slices:
            h = sl(h)
            feats.append(h)
        return feats

    @staticmethod
    def gram(f: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f.shape
        fm = f.float().view(b, c, h * w)
        return torch.bmm(fm, fm.transpose(1, 2)) / float(c * h * w)

    def precompute_targets(self, target_m11: torch.Tensor) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
        with torch.no_grad():
            f_tgt = [f.detach() for f in self.extract(target_m11)]
            g_tgt = [self.gram(f).detach() if wg > 0.0 else None for f, wg in zip(f_tgt, self.gram_weights)]
        return f_tgt, g_tgt

    def loss_against_cached(
        self,
        pred_m11: torch.Tensor,
        f_tgt: List[torch.Tensor],
        g_tgt: List[Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_pred = self.extract(pred_m11)
        l_perc = pred_m11.new_tensor(0.0, dtype=torch.float32)
        l_gram = pred_m11.new_tensor(0.0, dtype=torch.float32)
        for fp, ft, gt, wp, wg in zip(f_pred, f_tgt, g_tgt, self.perc_weights, self.gram_weights):
            l_perc = l_perc + wp * F.l1_loss(fp.float(), ft.float())
            if wg > 0.0 and gt is not None:
                l_gram = l_gram + wg * F.l1_loss(self.gram(fp), gt)
        return l_perc, l_gram

    def forward(self, pred_m11: torch.Tensor, target_m11: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f_tgt, g_tgt = self.precompute_targets(target_m11)
        return self.loss_against_cached(pred_m11, f_tgt, g_tgt)


@dataclass
class StyleDecoderSession:
    style_prompt: str
    seed: int
    decoder_sd: Dict[str, torch.Tensor]
    post_quant_sd: Dict[str, torch.Tensor]
    hd_head_sd: Dict[str, torch.Tensor]
    switch_sec: float
    num_teacher_tiles: int


class GlobalWorldRestyler:
    """Framework A v6: Fast DPM++ PnP Structure-Locked SDXL + 2-Phase Sharp HD 768x512 Base SD2 VAE Decoder."""

    def __init__(
        self,
        sd2_snapshot: Optional[str] = None,
        sdxl_pipe: Optional[StableDiffusionXLImg2ImgPipeline] = None,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.device = device
        self.dtype = dtype
        if sd2_snapshot is None:
            sd2_snapshot = pretrained_snapshot("sd2")
        self.sd2_snapshot = sd2_snapshot
        self._sdxl_pipe = sdxl_pipe

        # Load clean ORIGINAL pretrained SD2 VAE Decoder weights onto CPU (ZERO pixel-art bias!)
        base_vae = AutoencoderKL.from_pretrained(sd2_snapshot, subfolder="vae", torch_dtype=torch.float16)
        self._base_decoder_sd = {k: v.cpu().clone() for k, v in base_vae.decoder.state_dict().items()}
        self._base_post_quant_sd = {k: v.cpu().clone() for k, v in base_vae.post_quant_conv.state_dict().items()}
        self._vae_config = dict(base_vae.config)
        self.scaling_factor = float(base_vae.config.scaling_factor)
        del base_vae

        self._vgg_loss: Optional[_VGGPerceptualStyleLoss] = None
        self._cached_ref_embeds: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.sessions: Dict[str, StyleDecoderSession] = {}
        self.active_style: Optional[str] = None
        self.last_teacher_tile0: Optional[np.ndarray] = None
        # Phase 3 HD presets: checkpoints/phase3_styles/<name>.pt, read lazily on first use
        self.preset_paths: Dict[str, str] = {}
        self._preset_cache: Dict[str, StyleDecoderSession] = {}
        self.last_preset_load_sec: float = 0.0
        self.load_phase3_presets()
        self._openvocab: Optional[OpenVocabHD] = None
        self.openvocab_path = project_path("checkpoints/phase3_styles/openvocab/model.pt")

    def load_phase3_presets(self, preset_dir: Optional[str] = None) -> List[str]:
        """Index every `<preset_dir>/<name>.pt` (payload `{decoder_sd, post_quant_sd, hd_head_sd, style_prompt, seed}`).

        A preset answers to its file name and to its `style_prompt` (case-insensitive). Weights are read from disk the
        first time the preset is used, then kept on CPU like an adapted session. Returns the preset names found.
        """
        preset_dir = preset_dir or project_path("checkpoints/phase3_styles")
        names = []
        for path in sorted(glob.glob(os.path.join(preset_dir, "*.pt"))):
            name = os.path.splitext(os.path.basename(path))[0]
            self.preset_paths[name.lower()] = path
            try:      # memory-mapped: reads the prompt string, not the weights
                prompt = str(torch.load(path, map_location="cpu", mmap=True, weights_only=False)["style_prompt"])
                self.preset_paths.setdefault(prompt.strip().lower(), path)
            except Exception:
                pass
            names.append(name)
        return names

    def get_preset(self, prompt: str) -> Optional[StyleDecoderSession]:
        """Ready session for a preset name or preset style_prompt, or None. Disk read time -> `last_preset_load_sec`."""
        path = self.preset_paths.get(prompt.strip().lower())
        if path is None:
            return None
        if path not in self._preset_cache:
            t0 = time.perf_counter()
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self._preset_cache[path] = StyleDecoderSession(**payload, switch_sec=0.0, num_teacher_tiles=0)
            self.last_preset_load_sec = round(time.perf_counter() - t0, 3)
        else:
            self.last_preset_load_sec = 0.0
        return self._preset_cache[path]

    def set_sdxl_pipe(self, pipe: StableDiffusionXLImg2ImgPipeline) -> None:
        self._sdxl_pipe = pipe

    def _ensure_sdxl(self) -> StableDiffusionXLImg2ImgPipeline:
        if self._sdxl_pipe is None:
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                pretrained_snapshot("sdxl"), torch_dtype=self.dtype, variant="fp16"
            ).to(self.device)
            pipe.vae.to(torch.float32)
            pipe.set_progress_bar_config(disable=True)
            self._sdxl_pipe = pipe
        return self._sdxl_pipe

    def _ensure_vgg_cpu(self) -> _VGGPerceptualStyleLoss:
        if self._vgg_loss is None:
            self._vgg_loss = _VGGPerceptualStyleLoss().eval()
        return self._vgg_loss

    @staticmethod
    def _extract_style_phrase(prompt: str) -> str:
        s = prompt.strip().rstrip(".!")
        s = re.sub(
            r"^(?:transform|turn|change|convert|render|restyle|make)\s+(?:the\s+)?(?:entire\s+)?(?:world|village|scene|game)\s+(?:into|as|look\s+like|to)\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        return s if s else prompt.strip()

    @staticmethod
    def _add_organic_microtexture(img_f32: np.ndarray, strength: float, seed: int = 0) -> np.ndarray:
        """Controlled two-scale organic texture breaks up Paper Town's completely flat tiles without cross-tile noise."""
        H, W = img_f32.shape[:2]
        rng = np.random.default_rng(seed)
        n_coarse = cv2.resize(
            rng.normal(0.0, 1.0, (max(4, H // 16), max(4, W // 16), 1)).astype(np.float32),
            (W, H),
            interpolation=cv2.INTER_CUBIC,
        )
        n_fine = cv2.resize(
            rng.normal(0.0, 1.0, (max(8, H // 4), max(8, W // 4), 1)).astype(np.float32),
            (W, H),
            interpolation=cv2.INTER_LINEAR,
        )
        return img_f32 + (0.65 * n_coarse + 0.35 * n_fine)[..., None] * strength

    def _precondition_for_pnp(
        self,
        canon_rgb: np.ndarray,
        style_prompt: str,
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
        out_w: int = 960,
        out_h: int = 640,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (struct_up, init_up, pre_player_256) for fast PnP Structure-Locked SDXL."""
        sp_low = style_prompt.lower()
        is_3d_sculpted = any(k in sp_low for k in ["clay", "diorama", "miniature", "plasticine", "stop-motion", "3d", "plush", "lego"])
        is_dark = any(k in sp_low for k in ["cyberpunk", "night", "dark", "neon", "noir", "gothic"])
        is_water = any(k in sp_low for k in ["watercolor", "pastel", "sketch", "ink", "parchment"])

        smooth = cv2.bilateralFilter(canon_rgb, d=5, sigmaColor=42, sigmaSpace=5)
        struct_up = cv2.resize(smooth, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

        if is_3d_sculpted:
            s_bg = cv2.bilateralFilter(canon_rgb, d=7, sigmaColor=62, sigmaSpace=7)
            pre = cv2.resize(s_bg, (out_w, out_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            pre = pre * np.array([1.06, 1.00, 0.90], dtype=np.float32) + np.array([10.0, 5.0, 0.0], dtype=np.float32)
            pre = self._add_organic_microtexture(pre, strength=7.5, seed=seed + 11)
        elif is_dark:
            pre = struct_up.astype(np.float32) * np.array([0.44, 0.42, 0.66], dtype=np.float32) + np.array([6.0, 6.0, 22.0], dtype=np.float32)
            pre = self._add_organic_microtexture(pre, strength=8.0, seed=seed + 33)
        elif is_water:
            pre = struct_up.astype(np.float32) * np.array([0.74, 0.74, 0.72], dtype=np.float32) + np.array([72.0, 70.0, 62.0], dtype=np.float32)
            pre = self._add_organic_microtexture(pre, strength=8.0, seed=seed + 22)
        else:
            pre = struct_up.astype(np.float32) * np.array([1.05, 1.01, 0.89], dtype=np.float32) + np.array([8.0, 4.0, 0.0], dtype=np.float32)
            pre = self._add_organic_microtexture(pre, strength=7.5, seed=seed + 44)

        init_up = np.clip(pre, 0, 255).astype(np.uint8)

        pre_p = smooth.copy()
        if player_box_px is not None:
            px0, py0, px1, py1 = player_box_px
            H, W = canon_rgb.shape[:2]
            px0, py0 = max(0, px0), max(0, py0)
            px1, py1 = min(W, px1), min(H, py1)
            if px1 > px0 and py1 > py0:
                pre_p[py0:py1, px0:px1] = cv2.bilateralFilter(canon_rgb[py0:py1, px0:px1], d=3, sigmaColor=16, sigmaSpace=3)
        pre_p_f = pre_p.astype(np.float32)
        if is_dark:
            pre_p_f = pre_p_f * np.array([0.55, 0.52, 0.75], dtype=np.float32) + np.array([8.0, 8.0, 22.0], dtype=np.float32)
        elif is_water:
            pre_p_f = pre_p_f * 0.76 + 64.0
        elif is_3d_sculpted:
            pre_p_f = pre_p_f * np.array([1.05, 1.00, 0.90], dtype=np.float32) + np.array([8.0, 4.0, 0.0], dtype=np.float32)
        return struct_up, init_up, np.clip(pre_p_f, 0, 255).astype(np.uint8)

    def _build_style_prompts(
        self, style_prompt: str, extra_objects: List[str], strength: float
    ) -> Tuple[str, str, float, float, float, float]:
        sp_low = style_prompt.lower()
        is_3d_sculpted = any(k in sp_low for k in ["clay", "diorama", "miniature", "plasticine", "stop-motion", "3d", "plush", "lego"])
        is_dark = any(k in sp_low for k in ["cyberpunk", "night", "dark", "neon", "noir", "gothic"])

        core_style = self._extract_style_phrase(style_prompt)
        obj_clause = ", featuring " + ", ".join(sorted(set(extra_objects))) if extra_objects else ""

        if is_3d_sculpted:
            pos = (
                f"top-down RPG diorama, {core_style}, 3d polymer clay village{obj_clause}, "
                "sculpted moss grass, pebbled road, cute clay adventurer in blue cap, warm macro studio lighting, ultra detailed"
            )
            neg = (
                "2d drawing, flat vector, black outlines, ink lines, cartoon outline, "
                "pixel art, 8-bit, 16-bit, blurry, muddy, text, watermark"
            )
            return pos, neg, min(0.74, max(0.66, strength)), 0.60, 0.72, 0.50

        if is_dark:
            pos = (
                f"top-down RPG map, {core_style}{obj_clause}, glowing electric cyan and hot magenta neon signs, "
                "wet neon-reflecting dark asphalt roads, glowing cyber turf, cute cyberpunk boy in blue cap, razor sharp high contrast"
            )
            neg = (
                "side view, horizon, sky, daylight, bright green grass, flat purple tint, "
                "blurry, muddy, pixel art, 8-bit, 16-bit, low contrast, text, watermark"
            )
            return pos, neg, min(0.74, max(0.66, strength)), 0.62, 0.76, 0.54

        pos = (
            f"top-down RPG village illustration, {core_style}{obj_clause}, richly detailed architecture and stonework, "
            "textured painted meadow grass and sunlit road, cute adventurer in blue cap, crisp fine brushwork, vivid lighting"
        )
        neg = (
            "side view, horizon, sky, pixel art, 8-bit, 16-bit, blocky, "
            "flat digital fill, blurry, smeared, muddy, text, watermark"
        )
        return pos, neg, min(0.74, max(0.66, strength)), 0.60, 0.72, 0.50

    @torch.no_grad()
    def _pnp_sdedit_tile_hd(
        self,
        canon_rgb: np.ndarray,
        style_prompt: str,
        extra_objects: List[str],
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
        strength: float = 0.74,
        num_steps: int = 14,
        guidance_scale: float = 9.0,
        seed: int = 42,
        prompt_cache: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    ) -> np.ndarray:
        """Generate a sharp 768x512 HD teacher locked to `canon_rgb` via fast DPM++ 2M Karras PnP Base SDXL (~1.2s/tile!)."""
        pipe = self._ensure_sdxl()
        H_c, W_c = canon_rgb.shape[:2]  # 256, 384
        HD_H, HD_W = H_c * 2, W_c * 2   # 512, 768
        UP_H, UP_W = 640, 960           # 1.25x HD output -> razor-sharp AND 1.44x faster than 1152x768!

        struct_up, init_up, pre_player = self._precondition_for_pnp(
            canon_rgb, style_prompt, player_box_px=player_box_px, out_w=UP_W, out_h=UP_H, seed=seed
        )
        pos, neg, eff_s, pnp_frac, a_qk, a_feat = self._build_style_prompts(style_prompt, extra_objects, strength)
        core_style = self._extract_style_phrase(style_prompt)

        adapter_ctx = pipe.unet.disable_adapter() if hasattr(pipe.unet, "disable_adapter") else contextlib.nullcontext()
        with adapter_ctx:
            if pipe.vae.dtype != torch.float32:
                pipe.vae.to(torch.float32)

            def enc(arr: np.ndarray) -> torch.Tensor:
                t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
                return (pipe.vae.encode(t).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype=self.dtype)

            z_struct = enc(struct_up)
            z_init = enc(init_up)

            # Cache neutral reference CLIP embeddings ONCE across all styles, and style prompt embeds across tiles!
            if self._cached_ref_embeds is None:
                ref_prompt = "top-down overhead RPG village map with buildings roads grass trees and adventurer"
                p_ref, _, pool_ref, _ = pipe.encode_prompt(
                    prompt=ref_prompt, prompt_2=ref_prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False
                )
                self._cached_ref_embeds = (p_ref.to(dtype=self.dtype), pool_ref.to(dtype=self.dtype))
            p_ref, pool_ref = self._cached_ref_embeds

            cache_key = f"{pos}||{neg}"
            if prompt_cache is not None and cache_key in prompt_cache:
                p_pos, p_neg, pool_pos, pool_neg = prompt_cache[cache_key]
            else:
                p_pos, p_neg, pool_pos, pool_neg = pipe.encode_prompt(
                    prompt=pos,
                    prompt_2=pos,
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt=neg,
                    negative_prompt_2=neg,
                )
                p_pos, p_neg = p_pos.to(dtype=self.dtype), p_neg.to(dtype=self.dtype)
                pool_pos, pool_neg = pool_pos.to(dtype=self.dtype), pool_neg.to(dtype=self.dtype)
                if prompt_cache is not None:
                    prompt_cache[cache_key] = (p_pos, p_neg, pool_pos, pool_neg)

            cat_embeds_3 = torch.cat([p_ref, p_neg, p_pos], dim=0)
            cat_pooled_3 = torch.cat([pool_ref, pool_neg, pool_pos], dim=0)
            add_time_3 = torch.tensor([[UP_H, UP_W, 0, 0, UP_H, UP_W]], device=self.device, dtype=self.dtype).repeat(3, 1)

            cat_embeds_2 = torch.cat([p_neg, p_pos], dim=0)
            cat_pooled_2 = torch.cat([pool_neg, pool_pos], dim=0)
            add_time_2 = torch.tensor([[UP_H, UP_W, 0, 0, UP_H, UP_W]], device=self.device, dtype=self.dtype).repeat(2, 1)

            base_unet = pipe.unet.base_model.model if hasattr(pipe.unet, "base_model") else pipe.unet
            pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
            orig_procs = dict(base_unet.attn_processors)
            new_procs = {}
            for name, proc in orig_procs.items():
                if ("up_blocks.0." in name or "up_blocks.1." in name) and "attn1.processor" in name:
                    new_procs[name] = _PnPAttnProcessor(pnp_state)
                else:
                    new_procs[name] = proc
            base_unet.set_attn_processor(new_procs)

            def res_hook(module, inp, out):
                af = pnp_state["alpha_feat"]
                if af > 0.0 and out.shape[0] == 3:
                    return torch.cat([out[:1], (1.0 - af) * out[1:] + af * out[:1]], dim=0)
                return out

            hooks = [
                base_unet.up_blocks[0].resnets[1].register_forward_hook(res_hook),
                base_unet.up_blocks[1].resnets[0].register_forward_hook(res_hook),
            ]

            try:
                # 2nd-order DPM++ 2M Karras: 10-11 active steps matches 16-18 DDIM steps at ~1.6x speed!
                sched = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                    solver_order=2,
                )
                sched.set_timesteps(num_steps, device=self.device)
                init_ts = min(int(round(num_steps * eff_s)), num_steps)
                t_start = max(num_steps - init_ts, 0)
                timesteps = sched.timesteps[t_start:]
                n_active = len(timesteps)
                pnp_steps = int(round(n_active * pnp_frac))

                gen = torch.Generator(device=self.device).manual_seed(seed)
                eps = torch.randn(z_init.shape, device=self.device, dtype=self.dtype, generator=gen)
                z = sched.add_noise(z_init, eps, timesteps[0:1])

                for i, t in enumerate(timesteps):
                    if i < pnp_steps:
                        decay = 1.0 - (i / max(1, pnp_steps))
                        pnp_state["alpha_qk"] = a_qk * (0.4 + 0.6 * decay)
                        pnp_state["alpha_feat"] = a_feat * decay
                        z_ref_t = sched.add_noise(z_struct, eps, t.unsqueeze(0))
                        lat_in = torch.cat([z_ref_t, z, z], dim=0)
                        lat_in = sched.scale_model_input(lat_in, t)
                        pred = pipe.unet(
                            lat_in,
                            t,
                            encoder_hidden_states=cat_embeds_3,
                            added_cond_kwargs={"text_embeds": cat_pooled_3, "time_ids": add_time_3},
                        ).sample
                        _, eu, ec = pred.chunk(3)
                    else:
                        pnp_state["alpha_qk"] = 0.0
                        pnp_state["alpha_feat"] = 0.0
                        lat_in = torch.cat([z, z], dim=0)
                        lat_in = sched.scale_model_input(lat_in, t)
                        pred = pipe.unet(
                            lat_in,
                            t,
                            encoder_hidden_states=cat_embeds_2,
                            added_cond_kwargs={"text_embeds": cat_pooled_2, "time_ids": add_time_2},
                        ).sample
                        eu, ec = pred.chunk(2)

                    z = sched.step(eu + guidance_scale * (ec - eu), t, z).prev_sample

                if pipe.vae.dtype != torch.float32:
                    pipe.vae.to(torch.float32)
                rec = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
                styled_up = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            finally:
                for h in hooks:
                    h.remove()
                base_unet.set_attn_processor(orig_procs)

            styled_hd = cv2.resize(styled_up, (HD_W, HD_H), interpolation=cv2.INTER_AREA)
            styled_hd = cv2.addWeighted(styled_hd, 1.15, cv2.GaussianBlur(styled_hd, (0, 0), 0.7), -0.15, 0)

            # Fast exact-aligned crisp HD player preservation (accounts for 24px sprite top-pad, ~0.35s via DPM++!)
            if player_box_px is not None:
                px0, py0, px1, py1 = player_box_px
                pcx = (px0 + px1) // 2
                pcy = min(H_c - 12, py0 + 44)
                pside = 80
                sx0 = max(0, min(W_c - pside, pcx - pside // 2))
                sy0 = max(0, min(H_c - pside, pcy - pside // 2))
                sx1, sy1 = sx0 + pside, sy0 + pside
                p_pil = Image.fromarray(cv2.resize(pre_player[sy0:sy1, sx0:sx1], (512, 512), interpolation=cv2.INTER_CUBIC))

                orig_sched = pipe.scheduler
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    orig_sched.config, algorithm_type="dpmsolver++", use_karras_sigmas=True, solver_order=2
                )
                try:
                    if pipe.vae.dtype != torch.float32:
                        pipe.vae.to(torch.float32)
                    p_lat = pipe(
                        prompt=f"{core_style}, cute little chibi boy character wearing a blue baseball cap and orange shirt walking on path",
                        negative_prompt=f"house, hut, building, stall, roof, kiosk, window, door, plant, pot, bush, boat, rock, {neg}",
                        image=p_pil,
                        strength=0.28,
                        num_inference_steps=14,
                        guidance_scale=6.5,
                        generator=torch.Generator(device=self.device).manual_seed(seed),
                        output_type="latent",
                    ).images
                finally:
                    pipe.scheduler = orig_sched

                if pipe.vae.dtype != torch.float32:
                    pipe.vae.to(torch.float32)
                p_rec = pipe.vae.decode((p_lat / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
                p_arr = ((p_rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
                p_hd = cv2.resize(p_arr, (pside * 2, pside * 2), interpolation=cv2.INTER_AREA)

                yy, xx = np.mgrid[0 : pside * 2, 0 : pside * 2]
                dist = (((xx - (pcx - sx0) * 2) / 24.0) ** 2 + ((yy - (pcy - sy0) * 2) / 30.0) ** 2) ** 0.5
                alpha = np.clip(1.0 - dist, 0.0, 1.0)[..., None]
                styled_hd[sy0 * 2 : sy1 * 2, sx0 * 2 : sx1 * 2] = (
                    p_hd.astype(np.float32) * alpha
                    + styled_hd[sy0 * 2 : sy1 * 2, sx0 * 2 : sx1 * 2].astype(np.float32) * (1.0 - alpha)
                ).clip(0, 255).astype(np.uint8)

        return styled_hd

    @torch.enable_grad()
    def _adapt_base_vae_decoder_hd(
        self,
        canon_latents: List[torch.Tensor],
        styled_rgbs_hd: List[np.ndarray],
        player_center_lat: Tuple[int, int],
        crop_steps: int = 135,
        polish_steps: int = 55,
        lr: float = 3.2e-4,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """2-Phase Fast & Sharp HD Adaptation (~6.5-7.5s total!):
        Phase A: 115 fast steps on 256x384 HD crops (VGG16 native RF) with AdamW(fused=True).
        Phase B: 35 full-resolution 512x768 polish steps with ZERO latent jitter & precomputed VGG16 targets!
        """
        offloaded_sdxl = False
        if self._sdxl_pipe is not None and next(self._sdxl_pipe.unet.parameters()).device.type == "cuda":
            self._sdxl_pipe.unet.to("cpu")
            offloaded_sdxl = True
        torch.cuda.empty_cache()

        vae = AutoencoderKL.from_config(self._vae_config)
        vae.decoder.load_state_dict({k: v.float() for k, v in self._base_decoder_sd.items()})
        vae.post_quant_conv.load_state_dict({k: v.float() for k, v in self._base_post_quant_sd.items()})
        vae.decoder.to(self.device).train()
        vae.post_quant_conv.to(self.device).train()

        hd_head = HDStyleDecoderHead().to(self.device).train()
        vgg = self._ensure_vgg_cpu().to(self.device).eval()

        vae_params = list(vae.post_quant_conv.parameters()) + list(vae.decoder.parameters())
        hd_params = list(hd_head.parameters())
        total_steps = crop_steps + polish_steps
        opt = torch.optim.AdamW(
            [
                {"params": vae_params, "lr": lr},
                {"params": hd_params, "lr": lr * 3.5},
            ],
            weight_decay=1e-4,
            fused=True,
        )
        warmup = 12

        def lr_fn(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = (s - warmup) / max(1, total_steps - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        z_all = torch.cat(
            [(z.detach().float() / self.scaling_factor).to(self.device) for z in canon_latents], dim=0
        )  # (N, 4, 32, 48)
        y_hd_all = torch.stack(
            [torch.from_numpy(im).permute(2, 0, 1).float() / 127.5 - 1.0 for im in styled_rgbs_hd], dim=0
        ).to(self.device)  # (N, 3, 512, 768)
        y_256_all = F.interpolate(y_hd_all, scale_factor=0.5, mode="area")

        N, _, LH, LW = z_all.shape
        # Phase A: 16x24 latent crops -> 256x384 HD RGB (bs=4, exact VGG16 sweet spot & 1.6x faster!)
        crop_lh, crop_lw = 16, 24
        bs = 4
        plx, ply = player_center_lat
        rng = np.random.default_rng(42)

        for _ in range(crop_steps):
            zs, yhs, y2s = [], [], []
            for b in range(bs):
                if b == 0:
                    k = 0
                    ry = max(0, min(LH - crop_lh, ply - crop_lh // 2 + int(rng.integers(-2, 3))))
                    rx = max(0, min(LW - crop_lw, plx - crop_lw // 2 + int(rng.integers(-2, 3))))
                else:
                    k = int(rng.integers(0, N))
                    ry = int(rng.integers(0, LH - crop_lh + 1))
                    rx = int(rng.integers(0, LW - crop_lw + 1))

                zc = z_all[k, :, ry : ry + crop_lh, rx : rx + crop_lw]
                yhc = y_hd_all[k, :, ry * 16 : (ry + crop_lh) * 16, rx * 16 : (rx + crop_lw) * 16]
                y2c = y_256_all[k, :, ry * 8 : (ry + crop_lh) * 8, rx * 8 : (rx + crop_lw) * 8]
                if rng.random() < 0.5:
                    zc = torch.flip(zc, dims=[-1])
                    yhc = torch.flip(yhc, dims=[-1])
                    y2c = torch.flip(y2c, dims=[-1])
                zs.append(zc)
                yhs.append(yhc)
                y2s.append(y2c)

            zb = torch.stack(zs, dim=0)
            yb_hd = torch.stack(yhs, dim=0)
            yb_256 = torch.stack(y2s, dim=0)
            if rng.random() < 0.30:
                zb = zb + torch.randn_like(zb) * 0.01

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feat_256, rgb_256 = decode_sd2_with_features(vae, zb)
                rec_hd = hd_head(feat_256, rgb_256)
                l1_hd = F.l1_loss(rec_hd, yb_hd)
                l1_256 = F.l1_loss(rgb_256, yb_256)
                dx_r = rec_hd[:, :, :, 1:] - rec_hd[:, :, :, :-1]
                dx_y = yb_hd[:, :, :, 1:] - yb_hd[:, :, :, :-1]
                dy_r = rec_hd[:, :, 1:, :] - rec_hd[:, :, :-1, :]
                dy_y = yb_hd[:, :, 1:, :] - yb_hd[:, :, :-1, :]
                l_edge = F.l1_loss(dx_r, dx_y) + F.l1_loss(dy_r, dy_y)
                l_perc, l_gram = vgg(rec_hd, yb_hd)
                loss = 0.45 * l1_hd + 0.30 * l1_256 + 1.9 * l_edge + 0.34 * l_perc + 20.0 * l_gram

            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae_params + hd_params, 1.0)
            opt.step()
            sched.step()

        # Phase B: Precompute full-frame 512x768 target VGG16 features ONCE (normal & h-flipped) -> 2x faster polish!
        cached_full: List[Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]] = []
        cached_full_flip: List[Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]] = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for k in range(N):
                cached_full.append(vgg.precompute_targets(y_hd_all[k : k + 1]))
                cached_full_flip.append(vgg.precompute_targets(torch.flip(y_hd_all[k : k + 1], dims=[-1])))

        # 55 crisp FULL-RESOLUTION 512x768 polish steps (2x weight on current view tile 0!) with ZERO latent jitter!
        for step_p in range(polish_steps):
            k = 0 if (step_p % 2 == 0) else ((step_p // 2) % N)
            do_flip = (step_p >= 2 * N) and (rng.random() < 0.45)
            zb = torch.flip(z_all[k : k + 1], dims=[-1]) if do_flip else z_all[k : k + 1]
            yb_hd = torch.flip(y_hd_all[k : k + 1], dims=[-1]) if do_flip else y_hd_all[k : k + 1]
            yb_256 = torch.flip(y_256_all[k : k + 1], dims=[-1]) if do_flip else y_256_all[k : k + 1]
            f_t, g_t = cached_full_flip[k] if do_flip else cached_full[k]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feat_256, rgb_256 = decode_sd2_with_features(vae, zb)
                rec_hd = hd_head(feat_256, rgb_256)
                l1_hd = F.l1_loss(rec_hd, yb_hd)
                l1_256 = F.l1_loss(rgb_256, yb_256)
                dx_r = rec_hd[:, :, :, 1:] - rec_hd[:, :, :, :-1]
                dx_y = yb_hd[:, :, :, 1:] - yb_hd[:, :, :, :-1]
                dy_r = rec_hd[:, :, 1:, :] - rec_hd[:, :, :-1, :]
                dy_y = yb_hd[:, :, 1:, :] - yb_hd[:, :, :-1, :]
                l_edge = F.l1_loss(dx_r, dx_y) + F.l1_loss(dy_r, dy_y)
                l_perc, l_gram = vgg.loss_against_cached(rec_hd, f_t, g_t)
                loss = 0.40 * l1_hd + 0.25 * l1_256 + 2.2 * l_edge + 0.36 * l_perc + 22.0 * l_gram

            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae_params + hd_params, 1.0)
            opt.step()
            sched.step()

        dec_sd = {k: v.detach().half().cpu().clone() for k, v in vae.decoder.state_dict().items()}
        pq_sd = {k: v.detach().half().cpu().clone() for k, v in vae.post_quant_conv.state_dict().items()}
        hd_sd = {k: v.detach().half().cpu().clone() for k, v in hd_head.state_dict().items()}

        vgg.to("cpu")
        del vae, hd_head, opt, sched, z_all, y_hd_all, y_256_all, cached_full, cached_full_flip
        torch.cuda.empty_cache()
        if offloaded_sdxl and self._sdxl_pipe is not None:
            self._sdxl_pipe.unet.to(self.device)
        return dec_sd, pq_sd, hd_sd

    def activate_style(
        self,
        style_prompt: str,
        current_latent: torch.Tensor,
        current_canon_rgb: np.ndarray,
        memory_bank: SpatialMemoryBank,
        decode_canon_fn: Callable[[torch.Tensor], np.ndarray],
        lookahead_fn: Optional[Callable[[], List[Tuple[torch.Tensor, np.ndarray]]]] = None,
        seed: int = 42,
        strength: float = 0.72,
        crop_steps: int = 135,
        polish_steps: int = 55,
        adapt_lr: float = 3.2e-4,
        force_rebuild: bool = False,
        use_memory_views: bool = True,
        use_preset: bool = True,
        use_openvocab: bool = True,
    ) -> Dict[str, object]:
        """Adapt the clean Base SD2 VAE Decoder + HD Head to `style_prompt` (~11-15s warm, ~20+ FPS HD 768x512!).

        A Phase 3 preset with this name / style_prompt is used as is (no teacher, no adaptation), also when the engine
        asks for a rebuild on its cache miss. Otherwise, if the open-vocabulary decoder is installed, the prompt is
        turned into decoder weights directly (text embedding -> FiLM folded into the convolutions, no teacher).
        `use_preset=False, use_openvocab=False` forces the teacher path."""
        clean_prompt = style_prompt.strip()
        cl = clean_prompt.lower()
        if cl in ("", "pixel art", "pixel-art", "original", "default", "none", "reset") or any(
            k in cl for k in ["original pixel", "return to pixel", "pixel-art style", "reset style"]
        ):
            self.active_style = None
            return {"active_style": None, "switch_sec": 0.0, "reused": True}

        preset = self.get_preset(clean_prompt) if use_preset else None
        if preset is not None:
            self.sessions[clean_prompt] = preset
            self.active_style = clean_prompt
            return {
                "active_style": clean_prompt,
                "switch_sec": 0.0,
                "num_teacher_tiles": 0,
                "reused": True,
                "preset": True,
                "preset_load_sec": self.last_preset_load_sec,
                "session": preset,
            }

        if use_openvocab and os.path.exists(self.openvocab_path):
            t_ov = time.perf_counter()
            if self._openvocab is None:
                self._openvocab = OpenVocabHD(self.openvocab_path, self.sd2_snapshot)
            sess = self._openvocab.session(clean_prompt)
            sess.switch_sec = round(time.perf_counter() - t_ov, 3)
            self.sessions[clean_prompt] = sess
            self.active_style = clean_prompt
            return {"active_style": clean_prompt, "switch_sec": sess.switch_sec, "num_teacher_tiles": 0,
                    "reused": False, "openvocab": True, "session": sess}

        if (not force_rebuild) and clean_prompt in self.sessions:
            self.active_style = clean_prompt
            return {
                "active_style": clean_prompt,
                "switch_sec": 0.0,
                "reused": True,
                "session": self.sessions[clean_prompt],
            }

        t0 = time.perf_counter()

        def edits_in_view(cy: int, cx: int) -> List[str]:
            return [
                ed.target_desc
                for ed in memory_bank.edits
                if ed.y1 > cy and ed.y0 < cy + memory_bank.latent_h and ed.x1 > cx and ed.x0 < cx + memory_bank.latent_w
            ]

        canon_latents: List[torch.Tensor] = [current_latent.detach().clone()]
        styled_rgbs_hd: List[np.ndarray] = []
        prompt_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        py0, px0, py1, px1 = memory_bank._player_box_in_viewport(pad=0)
        p_box_px = (px0 * 8, py0 * 8, px1 * 8, py1 * 8)
        target_tiles = 3  # 3 maximally diverse tiles -> tighter cross-tile consistency + ~25% faster teachers!

        # 1) Teacher tile 0: current viewport (HD 768x512 PnP structure-locked!)
        cur_styled_hd = self._pnp_sdedit_tile_hd(
            current_canon_rgb,
            clean_prompt,
            extra_objects=edits_in_view(memory_bank.cam_y, memory_bank.cam_x),
            player_box_px=p_box_px,
            strength=strength,
            num_steps=16,
            seed=seed,
            prompt_cache=prompt_cache,
        )
        styled_rgbs_hd.append(cur_styled_hd)

        # 2) Teacher tiles 1..2: previously explored memory views (prioritizing Phase 2 edited objects!)
        ys, xs = torch.where(memory_bank.valid[0] > 0.5)
        if use_memory_views and len(ys) > 0:
            min_x, max_x = int(xs.min().item()), int(xs.max().item())
            min_y, max_y = int(ys.min().item()), int(ys.max().item())
            candidate_views: List[Tuple[int, int]] = []
            for ed in memory_bank.edits:
                ecy = max(0, min(memory_bank.canvas_h - memory_bank.latent_h, (ed.y0 + ed.y1) // 2 - memory_bank.latent_h // 2))
                ecx = max(0, min(memory_bank.canvas_w - memory_bank.latent_w, (ed.x0 + ed.x1) // 2 - memory_bank.latent_w // 2))
                if abs(ecy - memory_bank.cam_y) > 8 or abs(ecx - memory_bank.cam_x) > 12:
                    candidate_views.append((ecy, ecx))
            if max_x - min_x > memory_bank.latent_w + 8:
                far_x = min_x if abs(min_x - memory_bank.cam_x) > abs(max_x - memory_bank.latent_w - memory_bank.cam_x) else max(0, max_x - memory_bank.latent_w)
                candidate_views.append((memory_bank.cam_y, far_x))
            if max_y - min_y > memory_bank.latent_h + 6:
                far_y = min_y if abs(min_y - memory_bank.cam_y) > abs(max_y - memory_bank.latent_h - memory_bank.cam_y) else max(0, max_y - memory_bank.latent_h)
                candidate_views.append((far_y, memory_bank.cam_x))

            for vcy, vcx in candidate_views:
                if len(canon_latents) >= target_tiles:
                    break
                v_val = memory_bank.valid[0, vcy : vcy + memory_bank.latent_h, vcx : vcx + memory_bank.latent_w]
                if v_val.float().mean().item() < 0.60:
                    continue
                z_tile = memory_bank.canvas[:, vcy : vcy + memory_bank.latent_h, vcx : vcx + memory_bank.latent_w].unsqueeze(0)
                v_canon = decode_canon_fn(z_tile)
                v_styled_hd = self._pnp_sdedit_tile_hd(
                    v_canon,
                    clean_prompt,
                    extra_objects=edits_in_view(vcy, vcx),
                    player_box_px=None,
                    strength=strength,
                    num_steps=16,
                    seed=seed,
                    prompt_cache=prompt_cache,
                )
                canon_latents.append(z_tile.detach().clone())
                styled_rgbs_hd.append(v_styled_hd)

        # 3) Fill up to 3 diverse self-generated teacher views via Stream 1 lookahead (with consistent player preservation!)
        if len(canon_latents) < target_tiles and lookahead_fn is not None:
            for z_la, rgb_la in lookahead_fn():
                if len(canon_latents) >= target_tiles:
                    break
                la_styled_hd = self._pnp_sdedit_tile_hd(
                    rgb_la,
                    clean_prompt,
                    extra_objects=[],
                    player_box_px=p_box_px,
                    strength=strength,
                    num_steps=16,
                    seed=seed,
                    prompt_cache=prompt_cache,
                )
                canon_latents.append(z_la.detach().clone())
                styled_rgbs_hd.append(la_styled_hd)

        # 4) 2-Phase Fast & Sharp HD Adaptation (~6.5-7.5s!)
        p_center_lat = ((px0 + px1) // 2, (py0 + py1) // 2)
        dec_sd, pq_sd, hd_sd = self._adapt_base_vae_decoder_hd(
            canon_latents=canon_latents,
            styled_rgbs_hd=styled_rgbs_hd,
            player_center_lat=p_center_lat,
            crop_steps=crop_steps,
            polish_steps=polish_steps,
            lr=adapt_lr,
        )

        elapsed = round(time.perf_counter() - t0, 2)
        sess = StyleDecoderSession(
            style_prompt=clean_prompt,
            seed=seed,
            decoder_sd=dec_sd,
            post_quant_sd=pq_sd,
            hd_head_sd=hd_sd,
            switch_sec=elapsed,
            num_teacher_tiles=len(canon_latents),
        )
        self.sessions[clean_prompt] = sess
        self.active_style = clean_prompt
        self.last_teacher_tile0 = cur_styled_hd.copy()
        return {
            "active_style": clean_prompt,
            "switch_sec": elapsed,
            "num_teacher_tiles": len(canon_latents),
            "reused": False,
            "session": sess,
        }
