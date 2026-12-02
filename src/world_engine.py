"""Unified Inference Engine for CreativeGen — WorldEdit (Framework A: Single Unified SD2 Pipeline).

Architecture:
  [Latent World State (Phases 1 & 2)]
    21-ch SD2 Rectified Flow UNet (3 Euler steps, CUDAGraph)
    + SpatialMemoryBank (self-generated, RePaint pinned edit persistence)
    + LatentOdometryNet (engine-free relative pose & collision tracking)
        │
        ▼  z_t (4, 32, 48)
  [Unified SD2 VAE Decoder Interface (Phase 1 Pixel Art <-> Phase 3 Arbitrary Styles)]
    • Default mode: Pixel-Art Adapted SD2 VAE Decoder (34.50 dB)
    • Global Style mode: Test-Time Style-Adapted Base SD2 VAE Decoder (branched from ORIGINAL
      pretrained SD2 Decoder — ZERO pixel-art bias, ZERO canvas cropping, ZERO FastStyleUNet!)
    • Weights are swapped IN-PLACE into the CUDA-Graphed SD2 VAE Decoder -> FULL 21+ FPS in ALL styles!

STRICT RULE COMPLIANCE (CreativeGen Section 5.3):
- NEVER imports `tuxemon_sim` or loads any original game screenshots, maps, tilesets, or sprites.
- Session always starts at t=0 purely from Gaussian noise + user seed (ACTION_START), with an EMPTY
  Spatial Memory Bank.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLImg2ImgPipeline

from src.global_restyler import GlobalWorldRestyler, HDStyleDecoderHead, decode_sd2_with_features
from src.object_editor import NaturalLanguageObjectEditor
from src.odometry import DELTA_TO_CLASS, LatentOdometryNet
from src.spatial_memory import SpatialMemoryBank
from src.world_model import ACTION_START, EditableWorldModel

from src.paths import project_path, pretrained_snapshot


class WorldEditEngine:
    """Single Unified Framework Engine for Phases 1, 2, and 3."""

    def __init__(
        self,
        world_model_ckpt: str = project_path('checkpoints/world_model/world_model_best.pt'),
        odometry_ckpt: str = project_path('checkpoints/odometry/odometry.pt'),
        vae_decoder_ckpt: str = project_path('checkpoints/vae_decoder_pixelart/decoder_fp16.pt'),
        sd2_snapshot: Optional[str] = None,
        compile_fast_path: bool = True,
        num_steps: int = 3,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.dtype = torch.float16
        self.num_steps = num_steps
        self.latent_h = 32
        self.latent_w = 48

        if sd2_snapshot is None:
            snapshot = pretrained_snapshot("sd2")
            sd2_snapshot = snapshot
        self.sd2_snapshot = sd2_snapshot

        torch.backends.cudnn.benchmark = True

        # 1) Unified SD2 VAE (encoder ALWAYS frozen SD2; decoder swaps in-place between Pixel-Art & Global Styles!)
        self.vae = AutoencoderKL.from_pretrained(sd2_snapshot, subfolder="vae", torch_dtype=self.dtype)
        if os.path.exists(vae_decoder_ckpt):
            ft = torch.load(vae_decoder_ckpt, map_location="cpu", weights_only=False)
            self.vae.decoder.load_state_dict(ft["decoder"])
            self.vae.post_quant_conv.load_state_dict(ft["post_quant_conv"])
        # Keep CPU copy of pixel-art decoder weights for instant 0.005s in-place switching!
        self._pixelart_dec_sd = {k: v.detach().half().cpu().clone() for k, v in self.vae.decoder.state_dict().items()}
        self._pixelart_pq_sd = {k: v.detach().half().cpu().clone() for k, v in self.vae.post_quant_conv.state_dict().items()}
        self._loaded_decoder_tag: Optional[str] = None  # None == pixel-art decoder currently loaded on GPU

        self.vae = self.vae.to(self.device, memory_format=torch.channels_last).eval()
        self.scaling_factor = float(self.vae.config.scaling_factor)
        # Tiny 0.28M 2x Sub-Pixel HD Head (used ONLY in Phase 3 Global Style mode -> native 768x512 HD!)
        self.hd_head = HDStyleDecoderHead().to(self.device, dtype=self.dtype, memory_format=torch.channels_last).eval()

        # 2) Phase 1+2 SD2 Rectified Flow World Model
        self.world_model = EditableWorldModel(sd2_snapshot=sd2_snapshot)
        if os.path.exists(world_model_ckpt):
            self.world_model.load_checkpoint(world_model_ckpt, map_location="cpu")
        self.world_model = self.world_model.to(self.device, dtype=self.dtype).eval()
        self.world_model.unet = self.world_model.unet.to(memory_format=torch.channels_last)

        # 3) Engine-free Learned Odometry/Collision Predictor
        self.odometry = LatentOdometryNet().to(self.device)
        if os.path.exists(odometry_ckpt):
            self.odometry.load_state_dict(torch.load(odometry_ckpt, map_location="cpu", weights_only=False))
        self.odometry = self.odometry.to(dtype=self.dtype).eval()

        # Lightweight manual CUDA Graphs (captures 1 UNet step + 1 VAE decode with <0.3 GB VRAM overhead!)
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

        # 4) Self-Generated 2D Spatial Memory Bank (always starts 100% empty!)
        self.memory = SpatialMemoryBank(
            latent_h=self.latent_h,
            latent_w=self.latent_w,
            device=self.device,
            dtype=self.dtype,
        )

        # 5) Single shared SDXL pipeline (lazily loaded once on first edit or global style switch!)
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

    def _ensure_shared_sdxl(self) -> StableDiffusionXLImg2ImgPipeline:
        if self._shared_sdxl is None:
            snapshot = pretrained_snapshot("sdxl")
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                snapshot, torch_dtype=self.dtype, variant="fp16"
            ).to(self.device)
            # SDXL VAE MUST run in fp32 to prevent fp16 NaN overflow during encode/decode!
            pipe.vae.to(torch.float32)
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.set_progress_bar_config(disable=True)
            self._shared_sdxl = pipe
            self.editor.set_sdxl_pipe(pipe)
            self.restyler.set_sdxl_pipe(pipe)
        return self._shared_sdxl

    @torch.no_grad()
    def _swap_vae_decoder_inplace(
        self,
        dec_sd: Dict[str, torch.Tensor],
        pq_sd: Dict[str, torch.Tensor],
        tag: Optional[str],
        hd_sd: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Copy decoder + optional HD head weights IN-PLACE into GPU tensors so CUDA Graphs stay valid!"""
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
        """Decode `z` through active SD2 VAE Decoder (384x256 Pixel Art OR native 768x512 HD Global Style!)."""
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
        """Always decode `z` in canonical Pixel-Art space (temporarily swapping decoder if in style mode)."""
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
        """Warm up and capture single-step CUDA Graphs for UNet and unified SD2 VAE Decoder (~21+ FPS!)."""
        x_in = torch.zeros((1, 21, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype).to(memory_format=torch.channels_last)
        t_in = torch.tensor([500.0], device=self.device, dtype=self.dtype)
        enc_in = torch.zeros((1, 4, 1024), device=self.device, dtype=self.dtype)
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
    ) -> torch.Tensor:
        """Zero-overhead CUDAGraph Euler Rectified Flow sampler with RePaint pinned-edit persistence."""
        act_t = torch.tensor([action], device=self.device, dtype=torch.long)
        nb_t = torch.zeros((1,), device=self.device, dtype=torch.long)
        sh_t = torch.tensor([shift_cls], device=self.device, dtype=torch.long)
        hm_t = torch.tensor([has_mem_flag], device=self.device, dtype=torch.long)

        enc_hidden = self.world_model.cond_embedder(act_t, nb_t, sh_t, hm_t).to(dtype=self.dtype)
        cond_cat = torch.cat([hist_z, z_mem, m_mem], dim=1)
        eps = torch.randn((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype, generator=self._gen)
        z = eps.clone()

        has_pinned = z_pinned is not None and m_pinned is not None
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
                z = z * (1.0 - m_pinned) + z_pin_t * m_pinned
        return z

    @torch.no_grad()
    def _generate_self_lookahead_views(self) -> List[Tuple[torch.Tensor, np.ndarray]]:
        """Generate 2 brief self-imagined lookahead views via Stream 1 (no live state mutation, zero real data!)
        so Style-Adapted VAE Decoder sees diverse village elements even when restyling right at t=0.
        """
        views: List[Tuple[torch.Tensor, np.ndarray]] = []
        z_zero = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        m_zero = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
        for actions in ([4] * 18, [2] * 12 + [3] * 14, [1] * 10 + [4] * 10):
            tmp_hist = [h.clone() for h in self.hist]
            for a in actions:
                dcx, dcy, _, _ = self.odometry.predict_deltas(tmp_hist[0], tmp_hist[1], a)
                sh = DELTA_TO_CLASS.get((dcx, dcy), 0)
                z_n = self._fast_sample(torch.cat(tmp_hist, dim=1), z_zero, m_zero, a, sh, 0, steps=self.num_steps)
                tmp_hist = [z_n, tmp_hist[0], tmp_hist[1]]
            rgb_n = self._decode_canonical(tmp_hist[0])
            views.append((tmp_hist[0], rgb_n))
        return views

    @torch.no_grad()
    def reset(self, seed: int = 42, use_memory: bool = True) -> Dict[str, object]:
        """Start a fresh session purely from Gaussian noise + seed (ZERO real frames!)."""
        t0 = time.perf_counter()
        self.memory.reset()
        self.restyler.sessions.clear()
        self.restyler.active_style = None
        self._activate_pixelart_decoder()
        self.use_memory = use_memory
        self.step_count = 0
        self._gen.manual_seed(seed)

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
            "active_style": None,
            "edits": [],
        }

    @torch.no_grad()
    def step(self, action: int, return_canon: bool = False) -> Dict[str, object]:
        """Advance the unified World Model by one smooth action step (21+ FPS in BOTH Pixel Art & Global Styles!)."""
        assert self.hist, "Call reset() before step()."
        t0 = time.perf_counter()

        dcx, dcy, dpx, dpy = self.odometry.predict_deltas(self.hist[0], self.hist[1], action)
        self.memory.advance_pose(dcx, dcy, dpx, dpy)
        shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)

        if self.use_memory:
            z_mem, m_mem = self.memory.query(mask_player=True)
            z_pin, m_pin = self.memory.query_pinned(mask_player=True) if self.memory.edits else (None, None)
            has_mem_flag = 1
        else:
            z_mem = torch.zeros((1, 4, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
            m_mem = torch.zeros((1, 1, self.latent_h, self.latent_w), device=self.device, dtype=self.dtype)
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
        )

        # Single unified VAE Decode (Pixel-Art Decoder OR Style-Adapted Base SD2 VAE Decoder, CUDAGraph!)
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
            canon_rgb = None  # lazily decoded only when split-view / edit / style switch requests it!

        return {
            "frame": disp_rgb,
            "canon_frame": canon_rgb,
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 0.1), 1),
            "cam_pos": (self.memory.cam_x, self.memory.cam_y),
            "player_vpos": (self.memory.player_vx, self.memory.player_vy),
            "moved": (dpx != 0 or dpy != 0),
            "active_style": self.restyler.active_style,
            "num_edits": len(self.memory.edits),
        }

    @torch.no_grad()
    def edit_object(
        self,
        prompt: str,
        seed: int = 42,
        override_box_px: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, object]:
        """Phase 2: Contextual Masked Object Edit committed into Latent Spatial Memory (~3-5s)."""
        assert self.hist, "Call reset() before edit_object()."
        self._ensure_shared_sdxl()

        # Always edit in canonical pixel-art space so Phase 2 edits work seamlessly even while restyled!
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

        # Encode edited image into SD2 latent space and splice strictly inside object mask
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

        # Decode merged latent with whichever decoder is currently active (Pixel Art OR Global Style!)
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
            "active_style": self.restyler.active_style,
        }

    def set_global_style(self, style_prompt: str, seed: int = 42, strength: float = 0.74) -> Dict[str, object]:
        """Phase 3 (Framework A): Adapt Base SD2 VAE Decoder to `style_prompt` & swap IN-PLACE (~12-16s)."""
        assert self.hist, "Call reset() before set_global_style()."
        self._ensure_shared_sdxl()

        canon_cur = self._decode_canonical(self.hist[0])
        self.current_canon_rgb = canon_cur

        info = self.restyler.activate_style(
            style_prompt=style_prompt,
            current_latent=self.hist[0],
            current_canon_rgb=canon_cur,
            memory_bank=self.memory,
            decode_canon_fn=self._decode_canonical,
            lookahead_fn=self._generate_self_lookahead_views,
            seed=seed,
            strength=strength,
        )

        # Swap weights IN-PLACE into CUDA-Graphed SD2 VAE Decoder -> FULL 21+ FPS immediately!
        self._activate_active_style_decoder()
        self.current_display_rgb = self._decode_active(self.hist[0])

        return {
            "active_style": info["active_style"],
            "switch_sec": info["switch_sec"],
            "num_teacher_tiles": info.get("num_teacher_tiles", 0),
            "reused": info.get("reused", False),
            "frame": self.current_display_rgb,
            "canon_frame": canon_cur,
        }
