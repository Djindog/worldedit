"""Unified Inference Engine for CreativeGen — WorldEdit v2 (Framework A + WorldMem Cross-Attention + 2-Knob Disentanglement).

Architecture:
  [Knob 1 — Generative World Architecture & WorldMem Dynamics (SD2 Rectified Flow UNet, ~19-21 FPS)]
    • 21-ch SD2 Rectified Flow UNet (3 Euler steps, CUDAGraph)
    • ThemeConditioner (frozen SD2 OpenCLIP text embedding -> Modern / Medieval Kingdom / Edo / Cyberpunk)
      + instant 4-step `ACTION_SWITCH_THEME` (~60 ms mid-session architectural transformation!)
    • WorldMem-2D StateAwareMemoryTokenizer (`K=3` dynamically retrieved keyframes/edit units with 2D
      relative pose embeddings in SD2 UNet Cross-Attention -> replaces hard RePaint patch-pasting!)
    • LatentOdometryNet (engine-free relative pose & collision tracking across all 4 themes & 3 zones)
        │
        ▼  z_t (4, 32, 48)
  [Knob 2 — Unified SD2 VAE Decoder Interface (16-bit Pixel Art <-> HD 768x512 Arbitrary Surface Styles)]
    • Pixel Art mode: 4-Theme Multi-Town Adapted SD2 VAE Decoder (384x256, ~20+ FPS)
    • HD Global Style mode: Test-Time VGG+Gram Style-Adapted Base SD2 VAE Decoder + 2x Sub-Pixel
      `HDStyleDecoderHead` (native 768x512 HD, ~19-20 FPS, composes orthogonally over ANY Knob 1 Architecture!)

STRICT RULE COMPLIANCE (CreativeGen Section 5.3):
- NEVER imports `tuxemon_sim` or loads any original game screenshots, maps, tilesets, or sprites.
- Session always starts at t=0 purely from Gaussian noise + user seed (ACTION_START), with an EMPTY
  Spatial Memory Bank.
"""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLImg2ImgPipeline
from transformers import CLIPTextModel, CLIPTokenizer

from src.global_restyler import GlobalWorldRestyler, HDStyleDecoderHead, decode_sd2_with_features
from src.object_editor import NaturalLanguageObjectEditor
from src.odometry import DELTA_TO_CLASS, LatentOdometryNet
from src.open_vocab_arch import OpenVocabArchDistiller, OpenVocabArchSession
from src.paths import pretrained_snapshot, project_path
from src.spatial_memory import SpatialMemoryBank
from src.world_model import (
    ACTION_START,
    ACTION_SWITCH_THEME,
    EditableWorldModel,
    StateAwareMemoryTokenizer,
)


class WorldEditEngine:
    """Single Unified Framework Engine (WorldEdit v2 — Multi-Theme + WorldMem Cross-Attention + HD 2-Knob Style)."""

    def __init__(
        self,
        world_model_ckpt: Optional[str] = None,
        odometry_ckpt: str = project_path("checkpoints/odometry/odometry.pt"),
        vae_decoder_ckpt: str = project_path("checkpoints/vae_decoder_pixelart/decoder_fp16.pt"),
        sd2_snapshot: Optional[str] = None,
        compile_fast_path: bool = True,
        num_steps: int = 3,
        use_repaint: Optional[bool] = None,
        memory_mode: Optional[str] = None,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.dtype = torch.float16
        self.num_steps = num_steps
        self.latent_h = 32
        self.latent_w = 48

        if sd2_snapshot is None:
            sd2_snapshot = pretrained_snapshot("sd2")
        self.sd2_snapshot = sd2_snapshot

        if world_model_ckpt is None:
            v2_path = project_path("checkpoints/world_model/world_model_worldmem_v2.pt")
            world_model_ckpt = v2_path if os.path.exists(v2_path) else project_path("checkpoints/world_model/world_model_best.pt")
        self.world_model_ckpt = world_model_ckpt

        # Auto-detect WorldMem Cross-Attention v2 vs legacy RePaint v1 checkpoint!
        ckpt_meta = {}
        if os.path.exists(world_model_ckpt):
            ckpt_header = torch.load(world_model_ckpt, map_location="cpu", weights_only=False)
            use_worldmem_attn = bool(ckpt_header.get("use_worldmem_attn", False))
            max_mem_k = int(ckpt_header.get("max_mem_k", 3))
            ckpt_meta = ckpt_header.get("extra", {})
            del ckpt_header
        else:
            use_worldmem_attn = False
            max_mem_k = 3

        self.use_worldmem_attn = use_worldmem_attn
        self.max_mem_k = max_mem_k
        # Memory fusion mode:
        #   - "soft_worldmem" (v2 default): WorldMem Cross-Attn + Feathered Early-Step Guidance (alpha=0 at final step -> smooth borders & 100% OOD edit recall!)
        #   - "cross_attn_only" (ablation): Pure Cross-Attention tokens only (no spatial memory guidance)
        #   - "hard_repaint" (v1 baseline): Hard binary RePaint overwrite through final step t=0
        if memory_mode is not None:
            self.memory_mode = memory_mode
        elif use_repaint is True:
            self.memory_mode = "hard_repaint"
        elif use_repaint is False and use_worldmem_attn:
            self.memory_mode = "cross_attn_only"
        else:
            self.memory_mode = "soft_worldmem" if use_worldmem_attn else "hard_repaint"
        self.use_repaint = self.memory_mode == "hard_repaint"

        torch.backends.cudnn.benchmark = True

        # 1) Unified SD2 VAE (encoder ALWAYS frozen SD2; decoder swaps in-place between Pixel-Art & HD Global Styles!)
        self.vae = AutoencoderKL.from_pretrained(sd2_snapshot, subfolder="vae", torch_dtype=self.dtype)
        if os.path.exists(vae_decoder_ckpt):
            ft = torch.load(vae_decoder_ckpt, map_location="cpu", weights_only=False)
            self.vae.decoder.load_state_dict(ft["decoder"])
            self.vae.post_quant_conv.load_state_dict(ft["post_quant_conv"])
        self._pixelart_dec_sd = {k: v.detach().half().cpu().clone() for k, v in self.vae.decoder.state_dict().items()}
        self._pixelart_pq_sd = {k: v.detach().half().cpu().clone() for k, v in self.vae.post_quant_conv.state_dict().items()}
        self._loaded_decoder_tag: Optional[str] = None

        self.vae = self.vae.to(self.device, memory_format=torch.channels_last).eval()
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.hd_head = HDStyleDecoderHead().to(self.device, dtype=self.dtype, memory_format=torch.channels_last).eval()

        # 2) Phase 1+2+5 SD2 Rectified Flow World Model (v2 WorldMem Cross-Attn OR v1 RePaint baseline)
        self.world_model = EditableWorldModel(
            sd2_snapshot=sd2_snapshot,
            use_worldmem_attn=self.use_worldmem_attn,
            max_mem_k=self.max_mem_k,
        )
        if os.path.exists(world_model_ckpt):
            self.world_model.load_checkpoint(world_model_ckpt, map_location="cpu")
        self.world_model = self.world_model.to(self.device, dtype=self.dtype).eval()
        self.world_model.unet = self.world_model.unet.to(memory_format=torch.channels_last)

        # Load cached SD2 OpenCLIP theme embeddings for instant 0.06s architectural switching!
        self.theme_cache: Dict[str, torch.Tensor] = {}
        cache_path = project_path("checkpoints/world_model/theme_clip_cache.pt")
        if os.path.exists(cache_path):
            tc = torch.load(cache_path, map_location="cpu", weights_only=False)
            for idx, name in enumerate(tc["theme_names"]):
                self.theme_cache[name] = tc["embeddings"][idx : idx + 1].to(device=self.device, dtype=self.dtype)
        self._clip_tok: Optional[CLIPTokenizer] = None
        self._clip_txt: Optional[CLIPTextModel] = None
        self.active_arch: str = "original"
        self._active_theme_emb: torch.Tensor = self.theme_cache.get(
            "original", torch.zeros((1, 1024), device=self.device, dtype=self.dtype)
        )

        # 3) Engine-free Learned Odometry/Collision Predictor
        self.odometry = LatentOdometryNet().to(self.device)
        if os.path.exists(odometry_ckpt):
            self.odometry.load_state_dict(torch.load(odometry_ckpt, map_location="cpu", weights_only=False))
        self.odometry = self.odometry.to(dtype=self.dtype).eval()

        # Lightweight manual CUDA Graphs (<0.35 GB VRAM overhead -> 19-22 FPS!)
        self._use_cuda_graph = compile_fast_path
        self._unet_graph: Optional[torch.cuda.CUDAGraph] = None
        self._dec_graph: Optional[torch.cuda.CUDAGraph] = None
        self._hd_dec_graph: Optional[torch.cuda.CUDAGraph] = None
        self._g_x_in: Optional[torch.Tensor] = None
        self._g_t: Optional[torch.Tensor] = None
        self._g_enc: Optional[torch.Tensor] = None
        self._g_v_out: Optional[torch.Tensor] = None
        self._g_z_dec: Optional[torch.Tensor] = None
        self._g_img_out: Optional[torch.Tensor] = None
        self._g_hd_img_out: Optional[torch.Tensor] = None

        # 4) Self-Generated 2D Spatial Memory Bank + WorldMem Keyframe/Edit Unit Pool (always starts 100% empty!)
        self.memory = SpatialMemoryBank(
            latent_h=self.latent_h,
            latent_w=self.latent_w,
            device=self.device,
            dtype=self.dtype,
        )

        # 5) Single shared SDXL pipeline (lazily loaded once on first Phase 2 edit or Phase 3 HD style switch!)
        self._shared_sdxl: Optional[StableDiffusionXLImg2ImgPipeline] = None
        self.editor = NaturalLanguageObjectEditor(sdxl_pipe=None, device=self.device, dtype=self.dtype)
        self.restyler = GlobalWorldRestyler(
            sd2_snapshot=sd2_snapshot, sdxl_pipe=None, device=self.device, dtype=self.dtype
        )

        # Live rollout state
        self.hist: List[torch.Tensor] = []
        self.current_canon_rgb: Optional[np.ndarray] = None
        self.current_display_rgb: Optional[np.ndarray] = None
        self.step_count = 0
        self.use_memory = True
        self._gen = torch.Generator(device=self.device)

        # Open-Vocabulary Knob 1 (Frozen SDXL Prior -> UNet LoRA + Paired HD Decoder) cache
        self._open_vocab_distiller: Optional[OpenVocabArchDistiller] = None
        self._open_vocab_sessions: Dict[str, OpenVocabArchSession] = {}
        self._base_unet_backup: Optional[Dict[str, torch.Tensor]] = None
        self._active_open_vocab_key: Optional[str] = None
        self._active_ov_session: Optional[OpenVocabArchSession] = None
        self._prev_cam_xy: Optional[Tuple[int, int]] = None

    def _ensure_shared_sdxl(self) -> StableDiffusionXLImg2ImgPipeline:
        if self._shared_sdxl is None:
            snapshot = pretrained_snapshot("sdxl")
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                snapshot, torch_dtype=self.dtype, variant="fp16"
            ).to(self.device)
            pipe.vae.to(torch.float32)
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.set_progress_bar_config(disable=True)
            self._shared_sdxl = pipe
            self.editor.set_sdxl_pipe(pipe)
            self.restyler.set_sdxl_pipe(pipe)
        return self._shared_sdxl

    @torch.no_grad()
    def _resolve_theme_embedding(self, arch_prompt: str) -> Tuple[str, torch.Tensor]:
        """Map any architectural prompt to a cached or freshly OpenCLIP-encoded 1024-dim SD2 theme embedding."""
        p = arch_prompt.strip().lower()
        if p in ("", "original", "modern", "default", "none", "reset", "pixel art") or any(
            k in p for k in ["원래", "기본", "현대", "모던"]
        ):
            key = "original"
        elif any(k in p for k in ["medieval", "castle", "kingdom", "knight", "fortress", "중세", "왕국", "성채", "기사"]):
            key = "medieval"
        elif any(k in p for k in ["edo", "japan", "japanese", "pagoda", "shrine", "samurai", "kyoto", "sakura", "에도", "일본", "신사", "벚꽃", "교토"]):
            key = "edo"
        elif any(k in p for k in ["cyberpunk", "sci-fi", "scifi", "futuristic", "neon", "megacity", "사이버펑크", "네온", "미래"]):
            key = "cyberpunk"
        else:
            key = p

        if key in self.theme_cache:
            return key, self.theme_cache[key]

        # Encode arbitrary custom theme prompt via SD2's own frozen OpenCLIP text encoder (CPU -> 0 extra VRAM!)
        if self._clip_tok is None:
            self._clip_tok = CLIPTokenizer.from_pretrained(self.sd2_snapshot, subfolder="tokenizer")
            self._clip_txt = CLIPTextModel.from_pretrained(self.sd2_snapshot, subfolder="text_encoder", torch_dtype=torch.float32).eval()
        inp = self._clip_tok(
            arch_prompt, padding="max_length", max_length=self._clip_tok.model_max_length, truncation=True, return_tensors="pt"
        )
        out = self._clip_txt(inp.input_ids)[0].float()
        mask = inp.attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, dim=-1) * math.sqrt(1024.0) * 0.25
        emb = pooled.to(device=self.device, dtype=self.dtype)
        self.theme_cache[key] = emb
        return key, emb

    @torch.no_grad()
    def _swap_vae_decoder_inplace(
        self,
        dec_sd: Dict[str, torch.Tensor],
        pq_sd: Dict[str, torch.Tensor],
        tag: Optional[str],
        hd_sd: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        if self._loaded_decoder_tag == tag:
            return
        for name, param in self.vae.decoder.named_parameters():
            param.data.copy_(dec_sd[name].to(device=self.device, dtype=param.dtype, non_blocking=True))
        for name, buf in self.vae.decoder.named_buffers():
            if name in dec_sd:
                buf.data.copy_(dec_sd[name].to(device=self.device, dtype=buf.dtype, non_blocking=True))
        for name, param in self.vae.post_quant_conv.named_parameters():
            param.data.copy_(pq_sd[name].to(device=self.device, dtype=param.dtype, non_blocking=True))
        if hd_sd is not None:
            for name, param in self.hd_head.named_parameters():
                param.data.copy_(hd_sd[name].to(device=self.device, dtype=param.dtype, non_blocking=True))
        torch.cuda.synchronize()
        self._loaded_decoder_tag = tag

    def _activate_pixelart_decoder(self) -> None:
        self._swap_vae_decoder_inplace(self._pixelart_dec_sd, self._pixelart_pq_sd, tag=None, hd_sd=None)

    def _activate_active_style_decoder(self) -> None:
        st = self.restyler.active_style
        if st is None or st not in self.restyler.sessions:
            self._activate_pixelart_decoder()
        else:
            sess = self.restyler.sessions[st]
            self._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag=st, hd_sd=sess.hd_head_sd)

    @torch.no_grad()
    def _decode_active(self, z: torch.Tensor) -> np.ndarray:
        z_dec = (z / self.scaling_factor).to(dtype=self.dtype, memory_format=torch.channels_last)
        use_hd = self._loaded_decoder_tag is not None
        if use_hd:
            if self._hd_dec_graph is not None:
                self._g_z_dec.copy_(z_dec)
                self._hd_dec_graph.replay()
                img = self._g_hd_img_out.float().clamp(-1.0, 1.0)
            else:
                feat_256, rgb_256 = decode_sd2_with_features(self.vae, z_dec)
                img = self.hd_head(feat_256, rgb_256).float().clamp(-1.0, 1.0)
        else:
            if self._dec_graph is not None:
                self._g_z_dec.copy_(z_dec)
                self._dec_graph.replay()
                img = self._g_img_out.float().clamp(-1.0, 1.0)
            else:
                img = self.vae.decoder(self.vae.post_quant_conv(z_dec)).float().clamp(-1.0, 1.0)
        return ((img[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    @torch.no_grad()
    def _decode_canonical(self, z: torch.Tensor) -> np.ndarray:
        prev_tag = self._loaded_decoder_tag
        if prev_tag is not None:
            self._activate_pixelart_decoder()
        rgb = self._decode_active(z)
        if prev_tag is not None:
            self._activate_active_style_decoder()
        return rgb

    @torch.no_grad()
    def _encode_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.dtype) / 127.5 - 1.0
        return self.vae.encode(x).latent_dist.mode() * self.scaling_factor

    @torch.no_grad()
    def warmup(self) -> None:
        """Warm up and capture single-step CUDA Graphs for UNet (WorldMem Cross-Attn) and unified SD2 VAE Decoder."""
        enc_seq_len = (4 + 2 + self.max_mem_k * StateAwareMemoryTokenizer.TOKENS_PER_UNIT) if self.use_worldmem_attn else 4
        x_in = torch.zeros((1, 21, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype).to(memory_format=torch.channels_last)
        t_in = torch.tensor([500.0], device=self.device, dtype=self.dtype)
        enc_in = torch.zeros((1, enc_seq_len, 1024), device=self.device, dtype=self.dtype)
        z_dec = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype).to(memory_format=torch.channels_last)

        if self._use_cuda_graph and self._unet_graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = self.world_model.unet(x_in, t_in, encoder_hidden_states=enc_in).sample
                    _ = self.vae.decoder(self.vae.post_quant_conv(z_dec))
                    _f256, _r256 = decode_sd2_with_features(self.vae, z_dec)
                    _ = self.hd_head(_f256, _r256)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            self._g_x_in = x_in.clone()
            self._g_t = t_in.clone()
            self._g_enc = enc_in.clone()
            self._unet_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._unet_graph):
                self._g_v_out = self.world_model.unet(
                    self._g_x_in, self._g_t, encoder_hidden_states=self._g_enc
                ).sample

            self._g_z_dec = z_dec.clone()
            self._dec_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._dec_graph):
                self._g_img_out = self.vae.decoder(self.vae.post_quant_conv(self._g_z_dec))

            self._hd_dec_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._hd_dec_graph):
                _gf, _gr = decode_sd2_with_features(self.vae, self._g_z_dec)
                self._g_hd_img_out = self.hd_head(_gf, _gr)
            torch.cuda.synchronize()

    @torch.no_grad()
    def _run_unet_step(self, x_in: torch.Tensor, t_tensor: torch.Tensor, enc_hidden: torch.Tensor) -> torch.Tensor:
        if self._unet_graph is not None:
            self._g_x_in.copy_(x_in)
            self._g_t.copy_(t_tensor)
            self._g_enc.copy_(enc_hidden)
            self._unet_graph.replay()
            return self._g_v_out.clone()
        return self.world_model.unet(x_in, t_tensor, encoder_hidden_states=enc_hidden).sample

    @torch.no_grad()
    def _fast_sample(
        self,
        hist_z: torch.Tensor,
        z_mem: torch.Tensor,
        m_mem: torch.Tensor,
        action: int,
        shift_cls: int,
        has_mem_flag: int,
        steps: int,
        z_pinned: Optional[torch.Tensor] = None,
        m_pinned: Optional[torch.Tensor] = None,
        theme_clip_emb: Optional[torch.Tensor] = None,
        mem_z: Optional[torch.Tensor] = None,
        mem_edit_mask: Optional[torch.Tensor] = None,
        mem_rel_xy: Optional[torch.Tensor] = None,
        mem_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-overhead CUDAGraph Euler Rectified Flow sampler (WorldMem Cross-Attention OR legacy RePaint)."""
        act_t = torch.tensor([action], device=self.device, dtype=torch.long)
        nb_t = torch.zeros((1,), device=self.device, dtype=torch.long)
        sh_t = torch.tensor([shift_cls], device=self.device, dtype=torch.long)
        hm_t = torch.tensor([has_mem_flag], device=self.device, dtype=torch.long)

        enc_hidden = self.world_model.build_conditioning_tokens(
            action=act_t,
            noise_bucket=nb_t,
            shift_cls=sh_t,
            has_mem=hm_t,
            theme_clip_emb=self._active_theme_emb if theme_clip_emb is None else theme_clip_emb,
            mem_z=mem_z,
            mem_edit_mask=mem_edit_mask,
            mem_rel_xy=mem_rel_xy,
            mem_valid=mem_valid,
        ).to(dtype=self.dtype)

        cond_cat = torch.cat([hist_z, z_mem, m_mem], dim=1)
        eps = torch.randn((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype, generator=self._gen)
        z = eps.clone()

        has_pinned = (z_pinned is not None) and (m_pinned is not None) and (self.memory_mode in ("hard_repaint", "soft_worldmem"))
        # For Soft-Timestep WorldMem Guidance: feather boundary ring (3x3 avg pool) so edges harmonize smoothly
        # while the interior core preserves 100% OOD edited-object identity!
        m_soft = None
        if has_pinned and self.memory_mode == "soft_worldmem":
            m_soft = F.avg_pool2d(m_pinned.float(), kernel_size=3, stride=1, padding=1).to(dtype=self.dtype)

        dt = 1.0 / steps
        for i in range(steps):
            t_val = 1.0 - i * dt
            t_tensor = torch.tensor([t_val * 999.0], device=self.device, dtype=self.dtype)
            x_in = torch.cat([z, cond_cat], dim=1).to(memory_format=torch.channels_last)
            v_pred = self._run_unet_step(x_in, t_tensor, enc_hidden)
            z = z - dt * v_pred

            if has_pinned:
                t_next = max(0.0, t_val - dt)
                z_pin_t = (1.0 - t_next) * z_pinned + t_next * eps
                if self.memory_mode == "hard_repaint":
                    # v1 Baseline: hard binary overwrite on ALL steps including t=0
                    z = z * (1.0 - m_pinned) + z_pin_t * m_pinned
                elif self.memory_mode == "soft_worldmem":
                    # v2 Soft-Feathered WorldMem Guidance:
                    # Early/mid steps lock structure across feathered mask; final step (t->0) locks interior
                    # while keeping boundary ring softly blended (m_soft) so UNet+CrossAttn harmonizes borders!
                    w_m = m_soft if (i == steps - 1) else torch.clamp(m_soft * 1.15, 0.0, 1.0)
                    z = z * (1.0 - w_m) + z_pin_t * w_m
        return z

    @torch.no_grad()
    def _generate_self_lookahead_views(self) -> List[Tuple[torch.Tensor, np.ndarray]]:
        """Generate 3 brief self-imagined lookahead views in the CURRENT active World Architecture (zero real data!)."""
        views: List[Tuple[torch.Tensor, np.ndarray]] = []
        z_zero = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        m_zero = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        for actions in ([4] * 18, [2] * 12 + [3] * 14, [1] * 10 + [4] * 10):
            tmp_hist = [h.clone() for h in self.hist]
            for a in actions:
                dcx, dcy, _, _ = self.odometry.predict_deltas(tmp_hist[0], tmp_hist[1], a)
                sh = DELTA_TO_CLASS.get((dcx, dcy), 0)
                z_n = self._fast_sample(
                    torch.cat(tmp_hist, dim=1), z_zero, m_zero, a, sh, 0, steps=self.num_steps
                )
                tmp_hist = [z_n, tmp_hist[0], tmp_hist[1]]
            rgb_n = self._decode_canonical(tmp_hist[0])
            views.append((tmp_hist[0], rgb_n))
        return views

    @torch.no_grad()
    def reset(self, seed: int = 42, use_memory: bool = True, arch_theme: str = "original") -> Dict[str, object]:
        """Start a fresh session purely from Gaussian noise + seed (ZERO real frames!)."""
        t0 = time.perf_counter()
        if self._base_unet_backup is not None:
            OpenVocabArchDistiller.restore_base_engine(self, self._base_unet_backup)
            self._base_unet_backup = None
            self._active_open_vocab_key = None
        self._active_ov_session = None
        self._prev_cam_xy = None
        self.memory.reset()
        self.restyler.sessions.clear()
        self.restyler.active_style = None
        self._activate_pixelart_decoder()
        self.use_memory = use_memory
        self.step_count = 0
        self._gen.manual_seed(seed)

        self.active_arch, self._active_theme_emb = self._resolve_theme_embedding(arch_theme)

        h0 = torch.zeros((1, 12, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        zm0 = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        mm0 = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)

        z_init = self._fast_sample(h0, zm0, mm0, ACTION_START, 5, has_mem_flag=0, steps=6)
        canon_rgb = self._decode_active(z_init)

        self.hist = [z_init, z_init.clone(), z_init.clone()]
        if self.use_memory:
            self.memory.write_observation(z_init, rgb_frame=None, ema_alpha=0.0)

        self.current_canon_rgb = canon_rgb
        self.current_display_rgb = canon_rgb
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame": canon_rgb,
            "canon_frame": canon_rgb,
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 0.1), 1),
            "cam_pos": (self.memory.cam_x, self.memory.cam_y),
            "active_arch": self.active_arch,
            "active_style": None,
            "worldmem_attn": self.use_worldmem_attn,
            "edits": [],
        }

    @torch.no_grad()
    def step(self, action: int, return_canon: bool = False) -> Dict[str, object]:
        """Advance the unified World Model by one smooth action step (~19-22 FPS across ALL architectures & styles!)."""
        assert self.hist, "Call reset() before step()."
        t0 = time.perf_counter()

        sess = self._active_ov_session
        if sess is not None and sess.z_grid_orig is not None:
            ox, oy = sess.anchor_origin_xy
            gh, gw = sess.z_grid_orig.shape[:2]
            cx, cy = self.memory.cam_x, self.memory.cam_y
            if ox <= cx < ox + gw and oy <= cy < oy + gh:
                px, py = self._prev_cam_xy if self._prev_cam_xy is not None else (cx, cy)
                px = max(ox, min(ox + gw - 1, px))
                py = max(oy, min(oy + gh - 1, py))
                z_o_cur = sess.z_grid_orig[cy - oy, cx - ox].unsqueeze(0).to(device=self.device, dtype=self.dtype)
                z_o_prev = sess.z_grid_orig[py - oy, px - ox].unsqueeze(0).to(device=self.device, dtype=self.dtype)
                dcx, dcy, dpx, dpy = self.odometry.predict_deltas(z_o_cur, z_o_prev, action)
            else:
                dcx, dcy, dpx, dpy = self.odometry.predict_deltas(self.hist[0], self.hist[1], action)
        else:
            dcx, dcy, dpx, dpy = self.odometry.predict_deltas(self.hist[0], self.hist[1], action)
        self._prev_cam_xy = (self.memory.cam_x, self.memory.cam_y)
        self.memory.advance_pose(dcx, dcy, dpx, dpy)
        shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)

        z_zero = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        m_zero = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)

        if self.use_worldmem_attn:
            # WorldEdit v2: WorldMem-2D State-Aware Cross-Attention Dynamic Memory!
            if self.use_memory:
                mem_z, mem_em, mem_xy, mem_v = self.memory.query_memory_units(max_k=self.max_mem_k)
                has_mem_flag = 1 if mem_v.max().item() > 0.5 else 0
                if self.memory_mode == "soft_worldmem":
                    has_pin = bool(self.memory.edits or getattr(self.memory, "has_arch_anchor", False))
                    z_pin, m_pin = self.memory.query_pinned(mask_player=True) if has_pin else (None, None)
                else:
                    z_pin, m_pin = None, None
            else:
                mem_z = mem_em = mem_xy = mem_v = None
                z_pin = m_pin = None
                has_mem_flag = 0
            z_mem, m_mem = z_zero, m_zero
        else:
            # Legacy Phase 4 RePaint baseline (kept intact for Ablation 3!)
            mem_z = mem_em = mem_xy = mem_v = None
            if self.use_memory:
                z_mem, m_mem = self.memory.query(mask_player=True)
                z_pin, m_pin = self.memory.query_pinned(mask_player=True) if self.memory.edits else (None, None)
                has_mem_flag = 1
            else:
                z_mem, m_mem = z_zero, m_zero
                z_pin, m_pin = None, None
                has_mem_flag = 0

        hist_cat = torch.cat(self.hist, dim=1)
        z_next = self._fast_sample(
            hist_cat,
            z_mem,
            m_mem,
            action,
            shift_cls,
            has_mem_flag,
            steps=self.num_steps,
            z_pinned=z_pin,
            m_pinned=m_pin,
            mem_z=mem_z,
            mem_edit_mask=mem_em,
            mem_rel_xy=mem_xy,
            mem_valid=mem_v,
        )

        # Single Unified VAE Decode (Pixel-Art Decoder OR HD Style-Adapted Base SD2 VAE Decoder, CUDAGraph!)
        disp_rgb = self._decode_active(z_next)

        self.hist = [z_next, self.hist[0], self.hist[1]]
        if self.use_memory:
            self.memory.write_observation(z_next, rgb_frame=None, ema_alpha=0.10)

        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        self.step_count += 1
        self.current_display_rgb = disp_rgb

        if self.restyler.active_style is None:
            canon_rgb = disp_rgb
            self.current_canon_rgb = canon_rgb
        elif return_canon:
            canon_rgb = self._decode_canonical(z_next)
            self.current_canon_rgb = canon_rgb
        else:
            canon_rgb = None

        return {
            "frame": disp_rgb,
            "canon_frame": canon_rgb,
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 0.1), 1),
            "cam_pos": (self.memory.cam_x, self.memory.cam_y),
            "player_vpos": (self.memory.player_vx, self.memory.player_vy),
            "moved": (dpx != 0 or dpy != 0),
            "active_arch": self.active_arch,
            "active_style": None if self.restyler.active_style is None else self.restyler.active_style.split("::")[-1],
            "worldmem_attn": self.use_worldmem_attn,
            "num_edits": len(self.memory.edits),
        }

    def _normalize_open_vocab_arch(self, arch_prompt: str) -> Tuple[bool, str, str]:
        """Return (is_builtin_4theme, short_key, full_english_prompt)."""
        p = arch_prompt.strip().lower()
        if p in ("", "original", "modern", "default", "none", "reset", "pixel art") or any(
            k in p for k in ["원래", "기본", "현대", "모던"]
        ):
            return True, "original", arch_prompt
        if any(k in p for k in ["medieval", "castle", "kingdom", "knight", "fortress", "중세", "왕국", "성채", "기사"]):
            return True, "medieval", arch_prompt
        if any(k in p for k in ["edo", "japan", "japanese", "pagoda", "shrine", "samurai", "kyoto", "sakura", "에도", "일본", "신사", "벚꽃", "교토"]):
            return True, "edo", arch_prompt
        if any(k in p for k in ["cyberpunk", "sci-fi", "scifi", "futuristic", "neon", "megacity", "사이버펑크", "네온", "미래"]):
            return True, "cyberpunk", arch_prompt

        if any(k in p for k in ["사막", "이집트", "피라미드", "오아시스"]):
            full = (
                "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, sandy plazas, "
                "and sunlit turquoise oasis, rich painterly top-down RPG game art, crisp architectural details"
            )
            return False, "egypt_desert", full
        if any(k in p for k in ["설원", "알프스", "겨울", "눈", "통나무"]):
            full = (
                "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, "
                "warm glowing lantern windows, and icy cobblestone paths, rich painterly top-down RPG game art, crisp details"
            )
            return False, "winter_alpine", full
        if any(k in p for k in ["아틀란티스", "수중", "바다", "산호"]):
            full = (
                "underwater Atlantis coral palace city with pearlescent sea-shell domes, glowing bioluminescent kelp gardens, "
                "and sunken marble walkways, rich painterly top-down RPG game art, luminous details"
            )
            return False, "atlantis_coral", full
        return False, p[:32], arch_prompt.strip()

    @torch.no_grad()
    def set_world_architecture(self, arch_prompt: str, seed: int = 42) -> Dict[str, object]:
        """Knob 1: Generative World Architecture Transformation.

        Supports BOTH:
          - Built-In Themes (`original / medieval / edo / cyberpunk`): Instant ~70 ms 4-step `ACTION_SWITCH_THEME`
          - Arbitrary Open-Vocabulary Prompts (e.g. 'snowy winter alpine village', 'ancient Egyptian desert'):
            Frozen SDXL Prior -> Rectified Flow World-Model LoRA + Soft WorldMem + Paired HD 768x512 Decoder (~20 FPS).
        """
        assert self.hist, "Call reset() before set_world_architecture()."
        t0 = time.perf_counter()

        is_builtin, arch_key, full_prompt = self._normalize_open_vocab_arch(arch_prompt)
        if not is_builtin:
            sess_key = f"{seed}::{full_prompt.lower()}"
            if self._base_unet_backup is not None and self._active_open_vocab_key != sess_key:
                OpenVocabArchDistiller.restore_base_engine(self, self._base_unet_backup)
                self._base_unet_backup = None
                self._active_open_vocab_key = None

            distiller = self._open_vocab_distiller
            if distiller is None:
                distiller = OpenVocabArchDistiller(device=self.device, dtype=self.dtype)
                self._open_vocab_distiller = distiller

            if sess_key in self._open_vocab_sessions:
                session = self._open_vocab_sessions[sess_key]
            else:
                sdxl_pipe = self._ensure_shared_sdxl()
                pano_orig, f_center_orig, player_alpha, _z0, player_box = distiller.build_self_imagined_panorama(
                    self, seed=seed
                )
                pano_hd, pano_canon_arch, player_hd, player_canon_fg = distiller.generate_sdxl_arch_panorama(
                    canon_pano_448x576=pano_orig,
                    f_center=f_center_orig,
                    player_alpha=player_alpha,
                    player_lat_box=player_box,
                    arch_prompt=full_prompt,
                    sdxl_pipe=sdxl_pipe,
                    seed=seed,
                )
                session = distiller.distill_world_model_lora(
                    engine=self,
                    canon_pano_orig=pano_orig,
                    pano_canon_arch=pano_canon_arch,
                    pano_hd_arch=pano_hd,
                    f_center_orig=f_center_orig,
                    player_canon_fg=player_canon_fg,
                    player_hd_fg=player_hd,
                    player_alpha=player_alpha,
                    player_lat_box=player_box,
                    arch_prompt=full_prompt,
                    lora_steps=200,
                    hd_steps=185,
                    seed=seed,
                )
                self._open_vocab_sessions[sess_key] = session

            if self._active_open_vocab_key != sess_key:
                self._base_unet_backup = OpenVocabArchDistiller.apply_session_to_engine(self, session)
                self._active_open_vocab_key = sess_key
            else:
                OpenVocabArchDistiller.activate_hd_decoder(self, session)

            res = OpenVocabArchDistiller.seed_session_start(self, session)
            self.active_arch = arch_key
            res["active_arch"] = arch_key
            res["switch_sec"] = round(time.perf_counter() - t0, 3)
            return res

        if self._base_unet_backup is not None:
            OpenVocabArchDistiller.restore_base_engine(self, self._base_unet_backup)
            self._base_unet_backup = None
            self._active_open_vocab_key = None
        self._active_ov_session = None
        self._prev_cam_xy = None

        new_arch, new_emb = self._resolve_theme_embedding(arch_prompt)
        if not self.use_worldmem_attn:
            return {
                "active_arch": "original",
                "active_style": self.restyler.active_style,
                "switch_sec": 0.0,
                "frame": self.current_display_rgb,
                "canon_frame": self._decode_canonical(self.hist[0]),
            }

        self.active_arch = new_arch
        self._active_theme_emb = new_emb

        z_zero = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        m_zero = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        cur_z = self.hist[0]
        hist_switch = torch.cat([cur_z, cur_z, cur_z], dim=1)

        # Generative 4-step Rectified Flow switch from current architecture -> target architecture at EXACT same (x, y)!
        z_switched = self._fast_sample(
            hist_switch, z_zero, m_zero,
            action=ACTION_SWITCH_THEME,
            shift_cls=0,
            has_mem_flag=0,
            steps=4,
            theme_clip_emb=new_emb,
        )

        # Keep player/camera coordinates intact while clearing old-architecture keyframes from memory!
        saved_pose = (self.memory.cam_x, self.memory.cam_y, self.memory.player_vx, self.memory.player_vy)
        self.memory.reset()
        self.memory.cam_x, self.memory.cam_y, self.memory.player_vx, self.memory.player_vy = saved_pose
        self.hist = [z_switched, z_switched.clone(), z_switched.clone()]
        if self.use_memory:
            self.memory.write_observation(z_switched, rgb_frame=None, ema_alpha=0.0)

        canon_rgb = self._decode_canonical(z_switched)
        self.current_canon_rgb = canon_rgb
        self.current_display_rgb = self._decode_active(z_switched)
        dt = time.perf_counter() - t0
        return {
            "active_arch": self.active_arch,
            "active_style": None if self.restyler.active_style is None else self.restyler.active_style.split("::")[-1],
            "switch_sec": round(dt, 3),
            "frame": self.current_display_rgb,
            "canon_frame": canon_rgb,
        }

    @torch.no_grad()
    def edit_object(
        self,
        prompt: str,
        seed: int = 42,
        override_box_px: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, object]:
        """Phase 2: Contextual Masked Object Edit committed into WorldMem Cross-Attention Pool (~5-7s warm)."""
        assert self.hist, "Call reset() before edit_object()."
        self._ensure_shared_sdxl()

        canon_cur = self._decode_canonical(self.hist[0])
        py0, px0, py1, px1 = self.memory._player_box_in_viewport(pad=1)
        player_box_px = (px0 * 8, py0 * 8, px1 * 8, py1 * 8)

        res = self.editor.edit_object(
            image_rgb=canon_cur,
            prompt=prompt,
            player_box_px=player_box_px,
            override_box_px=override_box_px,
            seed=seed,
        )
        edited_canon = res["edited_rgb"]
        mask_lat = res["mask_lat"].to(self.device)

        z_edit_full = self._encode_rgb(edited_canon)
        m4 = mask_lat[None, None].to(self.dtype)
        z_merged = z_edit_full * m4 + self.hist[0] * (1.0 - m4)

        rec = self.memory.write_edit(
            z_edited=z_merged,
            edit_mask_lat=mask_lat,
            prompt=prompt,
            target_desc=res["parsed"].target_desc,
            rgb_edited=None,
        )
        self.hist[0] = z_merged
        self.current_canon_rgb = edited_canon
        self.current_display_rgb = self._decode_active(z_merged)

        return {
            "frame": self.current_display_rgb,
            "canon_frame": edited_canon,
            "edit_id": rec.edit_id,
            "source_query": res["parsed"].source_query,
            "target_desc": res["parsed"].target_desc,
            "loc_method": res["loc_method"],
            "is_small_prop": res.get("is_small_prop", False),
            "box_px": res["box_px"],
            "total_sec": res["total_sec"],
            "active_arch": self.active_arch,
            "active_style": None if self.restyler.active_style is None else self.restyler.active_style.split("::")[-1],
        }

    def set_global_style(self, style_prompt: str, seed: int = 42, strength: float = 0.72) -> Dict[str, object]:
        """Knob 2 (Phase 3): Adapt HD 768x512 Base SD2 VAE Decoder to `style_prompt` over active World Architecture!"""
        assert self.hist, "Call reset() before set_global_style()."
        self._ensure_shared_sdxl()

        canon_cur = self._decode_canonical(self.hist[0])
        self.current_canon_rgb = canon_cur

        clean_prompt = style_prompt.strip()
        raw_key = clean_prompt.lower()
        is_reset = raw_key in ("", "pixel art", "pixel-art", "original", "default", "none", "reset") or any(
            k in raw_key for k in ["original pixel", "return to pixel", "pixel-art style", "reset style"]
        )
        if is_reset:
            self.restyler.active_style = None
            self._activate_pixelart_decoder()
            self.current_display_rgb = self._decode_active(self.hist[0])
            return {
                "active_arch": self.active_arch,
                "active_style": None,
                "switch_sec": 0.0,
                "num_teacher_tiles": 0,
                "reused": True,
                "frame": self.current_display_rgb,
                "canon_frame": canon_cur,
            }

        cache_key = f"{self.active_arch}::{raw_key}"
        if cache_key in self.restyler.sessions:
            self.restyler.active_style = cache_key
            info = {"active_style": cache_key, "switch_sec": 0.0, "num_teacher_tiles": 0, "reused": True}
        else:
            if clean_prompt in self.restyler.sessions:
                del self.restyler.sessions[clean_prompt]
            info = self.restyler.activate_style(
                style_prompt=clean_prompt,
                current_latent=self.hist[0],
                current_canon_rgb=canon_cur,
                memory_bank=self.memory,
                decode_canon_fn=self._decode_canonical,
                lookahead_fn=self._generate_self_lookahead_views,
                seed=seed,
                strength=strength,
                force_rebuild=True,
            )
            if clean_prompt in self.restyler.sessions:
                self.restyler.sessions[cache_key] = self.restyler.sessions.pop(clean_prompt)
                self.restyler.active_style = cache_key
                info["active_style"] = cache_key

        self._activate_active_style_decoder()
        self.current_display_rgb = self._decode_active(self.hist[0])

        return {
            "active_arch": self.active_arch,
            "active_style": None if self.restyler.active_style is None else self.restyler.active_style.split("::")[-1],
            "switch_sec": info["switch_sec"],
            "num_teacher_tiles": info.get("num_teacher_tiles", 0),
            "reused": info.get("reused", False),
            "frame": self.current_display_rgb,
            "canon_frame": canon_cur,
        }
