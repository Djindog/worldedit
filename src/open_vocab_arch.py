"""Option 2: Open-Vocabulary Test-Time Generative World-Model LoRA (Frozen SDXL Prior -> Latent Dynamics + HD Decoder).

Completely breaks out of fixed 4-theme training:
  Given ANY open-vocabulary architectural prompt (e.g. 'ancient Egyptian desert pyramid town',
  'snowy winter alpine village', 'underwater Atlantis coral palace', 'medieval stone castle kingdom'):
  1. Generates a self-imagined canonical layout panorama (512x384 RGB / 64x48 latents) purely from
     the noise-started World Model (ZERO real game frames!).
  2. Uses Frozen Base SDXL (disable_adapter(), Architecture-Liberating Loose Early PnP) at native
     1024x768 HD to completely re-sculpt rooftops, facades, foliage, and paths into rich artistic
     architecture aligned to open road topology.
  3. Distills a lightweight Rank-16 Rectified Flow LoRA onto our World Model UNet over all overlapping
     viewport shifts (17x17 exact latent step grid) + paired Native HD 768x512 Base SD2 VAE Decoder
     adaptation (~30-45s total, cached per prompt for instant ~70 ms reuse & ~20 FPS live walk!).
"""

from __future__ import annotations

import contextlib
import copy
import gc
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image

from src.global_restyler import (
    GlobalWorldRestyler,
    HDStyleDecoderHead,
    StyleDecoderSession,
    _PnPAttnProcessor,
    decode_sd2_with_features,
)
from src.odometry import DELTA_TO_CLASS
from src.world_model import ACTION_SWITCH_THEME


@dataclass
class OpenVocabArchSession:
    """Cached open-vocabulary architecture bundle (UNet LoRA + Paired HD Decoder + Panorama Anchors)."""

    prompt: str
    seed: int
    lora_sd: Dict[str, torch.Tensor]
    decoder_sd: Dict[str, torch.Tensor]
    post_quant_sd: Dict[str, torch.Tensor]
    hd_head_sd: Dict[str, torch.Tensor]
    z_pano_bg_arch: torch.Tensor  # (1, 4, 56, 72) CPU fp16 player-free architecture panorama latent
    z_center_arch: torch.Tensor   # (1, 4, 32, 48) CPU fp16 crisp t=0 player-composited center latent
    z_grid_orig: torch.Tensor     # (25, 25, 4, 32, 48) CPU fp16 self-imagined canonical shadow physics grid
    pano_hd: np.ndarray           # (896, 1152, 3) uint8
    pano_canon: np.ndarray        # (448, 576, 3) uint8
    player_hd: np.ndarray         # (128, 64, 3) uint8
    adapt_sec: float
    anchor_origin_xy: Tuple[int, int] = (0, 0)


def _action_for_delta(dcx: int, dcy: int) -> int:
    if dcy < 0:
        return 1
    if dcy > 0:
        return 2
    if dcx < 0:
        return 3
    if dcx > 0:
        return 4
    return 0


class OpenVocabArchDistiller:
    """Distills arbitrary Frozen SDXL Prior architectural worlds into real-time WorldEdit LoRA + HD Decoder."""

    PANO_LAT_H = 56   # 448 px canonical height (+-12 latents around 32x48 center)
    PANO_LAT_W = 72   # 576 px canonical width  (+-12 latents around 32x48 center)
    MARGIN_LAT = 12

    def __init__(self, device: torch.device = torch.device("cuda"), dtype: torch.dtype = torch.float16) -> None:
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def build_self_imagined_panorama(
        self,
        engine,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Tuple[int, int, int, int]]:
        """Roll out short self-imagined branches (zero real data!) to stitch a clean player-free 384x512 panorama.

        Returns:
            pano_canon: (384, 512, 3) uint8 player-free canonical panorama
            f_center: (256, 384, 3) uint8 center frame with player
            player_alpha_u8: (64, 32, 1) float32 [0,1] matte of canonical adventurer sprite
            z_init_orig: (1, 4, 32, 48) center canonical latent
            player_lat_box: (py0, px0, py1, px1) in center viewport
        """
        # Reset cleanly or clone from seed
        res0 = engine.reset(seed=seed, use_memory=True, arch_theme="original")
        f_center = res0["frame"].copy()
        z_init_orig = engine.hist[0].detach().clone()

        cx0, cy0 = engine.memory.cam_x, engine.memory.cam_y
        pvx0, pvy0 = engine.memory.player_vx, engine.memory.player_vy
        ph, pw = engine.memory.player_lat_h, engine.memory.player_lat_w

        # Save live state so exploration branches are completely pure & non-destructive
        saved_hist = [h.clone() for h in engine.hist]
        saved_mem_canvas = engine.memory.canvas.clone()
        saved_mem_valid = engine.memory.valid.clone()
        saved_mem_units = list(engine.memory.memory_units)
        saved_last_kf = engine.memory._last_kf_cam

        pano_sum = np.zeros((self.PANO_LAT_H * 8, self.PANO_LAT_W * 8, 3), dtype=np.float32)
        pano_cnt = np.zeros((self.PANO_LAT_H * 8, self.PANO_LAT_W * 8, 1), dtype=np.float32)

        orig_y = cy0 - self.MARGIN_LAT
        orig_x = cx0 - self.MARGIN_LAT

        def stamp_frame(rgb: np.ndarray, c_x: int, c_y: int, pv_x: int, pv_y: int, mask_player: bool = True) -> None:
            dx_px = (c_x - orig_x) * 8
            dy_px = (c_y - orig_y) * 8
            h, w = rgb.shape[:2]  # 256, 384
            # Intersect with panorama bounds
            sx0 = max(0, -dx_px)
            sy0 = max(0, -dy_px)
            sx1 = min(w, self.PANO_LAT_W * 8 - dx_px)
            sy1 = min(h, self.PANO_LAT_H * 8 - dy_px)
            if sx1 <= sx0 or sy1 <= sy0:
                return
            w_mask = np.ones((h, w, 1), dtype=np.float32)
            # Softly downweight 2px viewport border to prevent seam lines
            w_mask[:2] *= 0.25
            w_mask[-2:] *= 0.25
            w_mask[:, :2] *= 0.25
            w_mask[:, -2:] *= 0.25
            if mask_player:
                # Zero out player box (+12 px pad) so player sprite never ghosts onto background panorama!
                py_a = max(0, pv_y * 8 - 8)
                py_b = min(h, (pv_y + ph) * 8 + 8)
                px_a = max(0, pv_x * 8 - 8)
                px_b = min(w, (pv_x + pw) * 8 + 8)
                w_mask[py_a:py_b, px_a:px_b] = 0.0

            sub_rgb = rgb[sy0:sy1, sx0:sx1].astype(np.float32)
            sub_w = w_mask[sy0:sy1, sx0:sx1]
            tx0, ty0 = dx_px + sx0, dy_px + sy0
            tx1, ty1 = dx_px + sx1, dy_px + sy1
            pano_sum[ty0:ty1, tx0:tx1] += sub_rgb * sub_w
            pano_cnt[ty0:ty1, tx0:tx1] += sub_w

        # Stamp center frame first (masked player)
        stamp_frame(f_center, cx0, cy0, pvx0, pvy0, mask_player=True)

        # Roll out 8 extended cardinal + diagonal branches so 100% of 448x576 is covered cleanly player-free
        branches = [
            [4] * 14,                   # East
            [3] * 14,                   # West
            [1] * 14,                   # North
            [2] * 14,                   # South
            [1] * 10 + [4] * 10,        # NE
            [2] * 10 + [3] * 10,        # SW
            [1] * 10 + [3] * 10,        # NW
            [2] * 10 + [4] * 10,        # SE
        ]
        for acts in branches:
            # Reset clone state to center
            engine.hist = [h.clone() for h in saved_hist]
            engine.memory.canvas.copy_(saved_mem_canvas)
            engine.memory.valid.copy_(saved_mem_valid)
            engine.memory.memory_units = list(saved_mem_units)
            engine.memory._last_kf_cam = saved_last_kf
            engine.memory.cam_x, engine.memory.cam_y = cx0, cy0
            engine.memory.player_vx, engine.memory.player_vy = pvx0, pvy0
            for act in acts:
                r = engine.step(act)
                stamp_frame(
                    r["frame"],
                    engine.memory.cam_x,
                    engine.memory.cam_y,
                    engine.memory.player_vx,
                    engine.memory.player_vy,
                    mask_player=True,
                )

        # Restore live engine cleanly
        engine.hist = saved_hist
        engine.memory.canvas.copy_(saved_mem_canvas)
        engine.memory.valid.copy_(saved_mem_valid)
        engine.memory.memory_units = saved_mem_units
        engine.memory._last_kf_cam = saved_last_kf
        engine.memory.cam_x, engine.memory.cam_y = cx0, cy0
        engine.memory.player_vx, engine.memory.player_vy = pvx0, pvy0
        engine.current_canon_rgb = f_center
        engine.current_display_rgb = f_center
        engine.step_count = 0

        # Fill any rare uncovered border holes by simple nearest-edge inpaint
        valid = pano_cnt[..., 0] > 1e-3
        pano_avg = np.zeros_like(pano_sum)
        pano_avg[valid] = pano_sum[valid] / pano_cnt[valid]
        if not np.all(valid):
            inpaint_mask = (~valid).astype(np.uint8) * 255
            pano_u8_tmp = pano_avg.clip(0, 255).astype(np.uint8)
            pano_u8_tmp = cv2.inpaint(pano_u8_tmp, inpaint_mask, 5, cv2.INPAINT_TELEA)
            pano_canon = pano_u8_tmp
        else:
            pano_canon = pano_avg.clip(0, 255).astype(np.uint8)

        # Extract tight silhouette matte of canonical adventurer sprite by comparing center vs clean road bg!
        y0p, y1p = pvy0 * 8, (pvy0 + ph) * 8
        x0p, x1p = pvx0 * 8, (pvx0 + pw) * 8
        bg_patch = pano_canon[self.MARGIN_LAT * 8 + y0p : self.MARGIN_LAT * 8 + y1p,
                              self.MARGIN_LAT * 8 + x0p : self.MARGIN_LAT * 8 + x1p].astype(np.float32)
        fg_patch = f_center[y0p:y1p, x0p:x1p].astype(np.float32)
        diff = np.linalg.norm(fg_patch - bg_patch, axis=-1)
        raw_mask = (diff > 24.0).astype(np.uint8)
        # Keep main connected component centered horizontally around x=16, y=38 and smooth feather 1px
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        raw_mask = cv2.dilate(raw_mask, np.ones((3, 3), np.uint8), iterations=1)
        # Trim top 14 px padding if spurious grass noise occurs above head
        alpha_f = cv2.GaussianBlur(raw_mask.astype(np.float32), (3, 3), 0.7)[..., None]
        player_alpha = np.clip(alpha_f, 0.0, 1.0)
        return pano_canon, f_center, player_alpha, z_init_orig, (pvy0, pvx0, pvy0 + ph, pvx0 + pw)

    @torch.no_grad()
    def generate_sdxl_arch_panorama(
        self,
        canon_pano_448x576: np.ndarray,
        f_center: np.ndarray,
        player_alpha: np.ndarray,
        player_lat_box: Tuple[int, int, int, int],
        arch_prompt: str,
        sdxl_pipe,
        seed: int = 42,
        strength: float = 0.84,
        num_steps: int = 20,
        pnp_frac: float = 0.25,
        guidance_scale: float = 7.8,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Use Pure Frozen SDXL + Architecture-Liberating Early PnP to redesign entire 1152x896 (1MP) panorama."""
        if next(sdxl_pipe.unet.parameters()).device.type != "cuda":
            sdxl_pipe.unet.to(self.device)
        if sdxl_pipe.vae.dtype != torch.float32:
            sdxl_pipe.vae.to(torch.float32)

        HD_H, HD_W = 896, 1152
        # Precondition flat pixel-art panorama: keep full-color struct_hd for early PnP layout,
        # but color-neutralize init_hd (HSV S *= 0.38) so blue Mart roof never forces blue swimming pools!
        bil = cv2.bilateralFilter(canon_pano_448x576, d=5, sigmaColor=24, sigmaSpace=24)
        struct_hd = cv2.resize(bil, (HD_W, HD_H), interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(struct_hd, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= 0.38
        neutral_hd = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
        init_f = GlobalWorldRestyler._add_organic_microtexture(neutral_hd.astype(np.float32), strength=8.5, seed=seed)
        init_hd = init_f.clip(0, 255).astype(np.uint8)

        pos = (
            f"top-down overhead 2D RPG map, {arch_prompt}, "
            "wide open unobstructed roads and central plaza, richly detailed buildings along roadsides"
        )
        neg = (
            "tower or pillar or monument in middle of road, blocked intersection, blurry, muddy, "
            "flat pixel grid, modern convenience store, blue mart sign, 45 degree diagonal isometric tilt, "
            "humans, watermark, text, washed out"
        )

        adapter_ctx = sdxl_pipe.unet.disable_adapter() if hasattr(sdxl_pipe.unet, "disable_adapter") else contextlib.nullcontext()
        with adapter_ctx:
            def enc_hd(arr: np.ndarray) -> torch.Tensor:
                t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
                return (sdxl_pipe.vae.encode(t).latent_dist.mode() * sdxl_pipe.vae.config.scaling_factor).to(dtype=self.dtype)

            z_struct = enc_hd(struct_hd)
            z_init = enc_hd(init_hd)

            ref_prompt = "top-down overhead RPG town map with clear paths, plaza, and distinct buildings"
            p_ref, _, pool_ref, _ = sdxl_pipe.encode_prompt(
                prompt=ref_prompt, prompt_2=ref_prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=False
            )
            p_pos, p_neg, pool_pos, pool_neg = sdxl_pipe.encode_prompt(
                prompt=pos,
                prompt_2=pos,
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=neg,
                negative_prompt_2=neg,
            )
            p_ref, pool_ref = p_ref.to(dtype=self.dtype), pool_ref.to(dtype=self.dtype)
            p_pos, p_neg = p_pos.to(dtype=self.dtype), p_neg.to(dtype=self.dtype)
            pool_pos, pool_neg = pool_pos.to(dtype=self.dtype), pool_neg.to(dtype=self.dtype)

            cat_embeds_3 = torch.cat([p_ref, p_neg, p_pos], dim=0)
            cat_pooled_3 = torch.cat([pool_ref, pool_neg, pool_pos], dim=0)
            add_time_3 = torch.tensor([[HD_H, HD_W, 0, 0, HD_H, HD_W]], device=self.device, dtype=self.dtype).repeat(3, 1)
            cat_embeds_2 = torch.cat([p_neg, p_pos], dim=0)
            cat_pooled_2 = torch.cat([pool_neg, pool_pos], dim=0)
            add_time_2 = torch.tensor([[HD_H, HD_W, 0, 0, HD_H, HD_W]], device=self.device, dtype=self.dtype).repeat(2, 1)

            base_unet = sdxl_pipe.unet.base_model.model if hasattr(sdxl_pipe.unet, "base_model") else sdxl_pipe.unet
            pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
            orig_procs = dict(base_unet.attn_processors)
            new_procs = {}
            for name, proc in orig_procs.items():
                # Lock ONLY coarse up_blocks.0 layout early so building exteriors/towers sculpt freely!
                if "up_blocks.0." in name and "attn1.processor" in name:
                    new_procs[name] = _PnPAttnProcessor(pnp_state)
                else:
                    new_procs[name] = proc
            base_unet.set_attn_processor(new_procs)

            def res_hook(module, inp, out):
                af = pnp_state["alpha_feat"]
                if af > 0.0 and out.shape[0] == 3:
                    return torch.cat([out[:1], (1.0 - af) * out[1:] + af * out[:1]], dim=0)
                return out

            hook = base_unet.up_blocks[0].resnets[1].register_forward_hook(res_hook)
            try:
                sched = DPMSolverMultistepScheduler.from_config(
                    sdxl_pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                    solver_order=2,
                )
                sched.set_timesteps(num_steps, device=self.device)
                init_ts = min(int(round(num_steps * strength)), num_steps)
                timesteps = sched.timesteps[max(num_steps - init_ts, 0) :]
                pnp_steps = int(round(len(timesteps) * pnp_frac))

                gen = torch.Generator(device=self.device).manual_seed(seed)
                eps = torch.randn(z_init.shape, device=self.device, dtype=self.dtype, generator=gen)
                z = sched.add_noise(z_init, eps, timesteps[0:1])

                for i, t in enumerate(timesteps):
                    if i < pnp_steps:
                        decay = 1.0 - (i / max(1, pnp_steps))
                        pnp_state["alpha_qk"] = 0.66 * (0.4 + 0.6 * decay)
                        pnp_state["alpha_feat"] = 0.28 * decay
                        z_ref_t = sched.add_noise(z_struct, eps, t.unsqueeze(0))
                        lat_in = sched.scale_model_input(torch.cat([z_ref_t, z, z], dim=0), t)
                        pred = sdxl_pipe.unet(
                            lat_in, t, encoder_hidden_states=cat_embeds_3,
                            added_cond_kwargs={"text_embeds": cat_pooled_3, "time_ids": add_time_3},
                        ).sample
                        _, eu, ec = pred.chunk(3)
                    else:
                        pnp_state["alpha_qk"] = 0.0
                        pnp_state["alpha_feat"] = 0.0
                        lat_in = sched.scale_model_input(torch.cat([z, z], dim=0), t)
                        pred = sdxl_pipe.unet(
                            lat_in, t, encoder_hidden_states=cat_embeds_2,
                            added_cond_kwargs={"text_embeds": cat_pooled_2, "time_ids": add_time_2},
                        ).sample
                        eu, ec = pred.chunk(2)
                    z = sched.step(eu + guidance_scale * (ec - eu), t, z).prev_sample

                rec = sdxl_pipe.vae.decode((z / sdxl_pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
                pano_hd = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            finally:
                hook.remove()
                base_unet.set_attn_processor(orig_procs)

            # Crisp artistic sharpen pass on HD panorama
            pano_hd = cv2.addWeighted(pano_hd, 1.15, cv2.GaussianBlur(pano_hd, (0, 0), 0.7), -0.15, 0)
            pano_canon_arch = cv2.resize(pano_hd, (self.PANO_LAT_W * 8, self.PANO_LAT_H * 8), interpolation=cv2.INTER_AREA)

            # Create matching stylized adventurer sprite patch (keeps crisp blue-cap identity!)
            py0, px0, py1, px1 = player_lat_box
            y0p, y1p, x0p, x1p = py0 * 8, py1 * 8, px0 * 8, px1 * 8
            # Composite canonical player onto styled center ground before short s=0.30 lighting harmonize pass
            bg_c = pano_canon_arch[self.MARGIN_LAT * 8 + y0p : self.MARGIN_LAT * 8 + y1p,
                                   self.MARGIN_LAT * 8 + x0p : self.MARGIN_LAT * 8 + x1p]
            fg_orig = f_center[y0p:y1p, x0p:x1p]
            comp_64 = (fg_orig.astype(np.float32) * player_alpha + bg_c.astype(np.float32) * (1.0 - player_alpha)).clip(0, 255).astype(np.uint8)
            p_pil = Image.fromarray(cv2.resize(comp_64, (256, 512), interpolation=cv2.INTER_CUBIC))

            orig_sched = sdxl_pipe.scheduler
            sdxl_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                orig_sched.config, algorithm_type="dpmsolver++", use_karras_sigmas=True, solver_order=2
            )
            try:
                p_lat = sdxl_pipe(
                    prompt=f"{arch_prompt}, cute little chibi adventurer boy wearing a blue cap and orange tunic",
                    negative_prompt="building, roof, house, ugly, blurry, deformed",
                    image=p_pil,
                    strength=0.26,
                    num_inference_steps=14,
                    guidance_scale=6.0,
                    generator=torch.Generator(device=self.device).manual_seed(seed),
                    output_type="latent",
                ).images
            finally:
                sdxl_pipe.scheduler = orig_sched
            if sdxl_pipe.vae.dtype != torch.float32:
                sdxl_pipe.vae.to(torch.float32)
            p_rec = sdxl_pipe.vae.decode((p_lat / sdxl_pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
            p_arr = ((p_rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            player_hd = cv2.resize(p_arr, (64, 128), interpolation=cv2.INTER_AREA)
            player_canon_fg = cv2.resize(p_arr, (32, 64), interpolation=cv2.INTER_AREA)

        return pano_hd, pano_canon_arch, player_hd, player_canon_fg

    @torch.enable_grad()
    def distill_world_model_lora(
        self,
        engine,
        canon_pano_orig: np.ndarray,
        pano_canon_arch: np.ndarray,
        pano_hd_arch: np.ndarray,
        f_center_orig: np.ndarray,
        player_canon_fg: np.ndarray,
        player_hd_fg: np.ndarray,
        player_alpha: np.ndarray,
        player_lat_box: Tuple[int, int, int, int],
        arch_prompt: str,
        lora_steps: int = 200,
        hd_steps: int = 185,
        seed: int = 42,
    ) -> OpenVocabArchSession:
        """Distill Frozen SDXL architectural panorama into UNet Rectified Flow LoRA + Paired HD Decoder."""
        t0 = time.perf_counter()

        # Offload SDXL UNet during training (~5.2 GB saved!)
        offloaded_sdxl = False
        if engine._shared_sdxl is not None and next(engine._shared_sdxl.unet.parameters()).device.type == "cuda":
            engine._shared_sdxl.unet.to("cpu")
            offloaded_sdxl = True
        torch.cuda.empty_cache()

        py0, px0, py1, px1 = player_lat_box
        y0p, y1p, x0p, x1p = py0 * 8, py1 * 8, px0 * 8, px1 * 8  # [80..144, 176..208]
        p_orig_fg = f_center_orig[y0p:y1p, x0p:x1p]

        # 1) Precompute full 25x25 grid (625 crops, 32x48 latents each) with crisp player compositing (~0.55s!)
        max_dy = self.PANO_LAT_H - engine.latent_h  # 24
        max_dx = self.PANO_LAT_W - engine.latent_w  # 24
        grid_n_y, grid_n_x = max_dy + 1, max_dx + 1

        engine._activate_pixelart_decoder()

        with torch.no_grad():
            t_bg = (
                torch.from_numpy(pano_canon_arch).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=engine.dtype)
                / 127.5
                - 1.0
            )
            z_pano_bg_arch = (engine.vae.encode(t_bg).latent_dist.mode() * engine.scaling_factor).detach().half().cpu()

        def encode_crop_grid(bg_pano: np.ndarray, p_fg: np.ndarray) -> torch.Tensor:
            crops = []
            for cy in range(grid_n_y):
                for cx in range(grid_n_x):
                    crop = bg_pano[cy * 8 : (cy + 32) * 8, cx * 8 : (cx + 48) * 8].copy()
                    bg_sub = crop[y0p:y1p, x0p:x1p].astype(np.float32)
                    crop[y0p:y1p, x0p:x1p] = (
                        p_fg.astype(np.float32) * player_alpha + bg_sub * (1.0 - player_alpha)
                    ).clip(0, 255).astype(np.uint8)
                    crops.append(crop)
            out_lat = []
            with torch.no_grad():
                for i in range(0, len(crops), 64):
                    batch = np.stack(crops[i : i + 64], axis=0)
                    t = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device, dtype=engine.dtype) / 127.5 - 1.0
                    z = engine.vae.encode(t).latent_dist.mode() * engine.scaling_factor
                    out_lat.append(z.half().cpu())
            return torch.cat(out_lat, dim=0).view(grid_n_y, grid_n_x, 4, 32, 48).to(self.device)  # ~7.7 MB VRAM!

        z_grid_arch = encode_crop_grid(pano_canon_arch, player_canon_fg)
        z_grid_orig = encode_crop_grid(canon_pano_orig, p_orig_fg)
        z_center_arch = z_grid_arch[self.MARGIN_LAT, self.MARGIN_LAT].unsqueeze(0).detach().half().cpu().clone()

        # Build crisp HD paired dataset for Part B (4 maximally diverse views across the +-12 panorama!)
        alpha_hd = cv2.resize(player_alpha, (64, 128), interpolation=cv2.INTER_LINEAR)[..., None]
        hd_lat_list: List[torch.Tensor] = []
        hd_rgb_list: List[np.ndarray] = []
        for cy, cx in [(self.MARGIN_LAT, self.MARGIN_LAT), (2, 2), (22, 22), (2, 22)]:
            hd_crop = pano_hd_arch[cy * 16 : (cy + 32) * 16, cx * 16 : (cx + 48) * 16].copy()
            sub = hd_crop[y0p * 2 : y1p * 2, x0p * 2 : x1p * 2].astype(np.float32)
            hd_crop[y0p * 2 : y1p * 2, x0p * 2 : x1p * 2] = (
                player_hd_fg.astype(np.float32) * alpha_hd + sub * (1.0 - alpha_hd)
            ).clip(0, 255).astype(np.uint8)
            hd_rgb_list.append(hd_crop)
            hd_lat_list.append(z_grid_arch[cy, cx].unsqueeze(0).detach().clone())

        # Resolve prompt SD2 OpenCLIP embedding (also serves as active theme conditioning!)
        _, arch_clip_emb = engine._resolve_theme_embedding(arch_prompt)
        orig_clip_emb = engine.theme_cache["original"]

        # Part A: Generative Rectified Flow LoRA on World Model UNet!
        base_unet = engine.world_model.unet
        base_unet_sd_backup = {k: v.detach().cpu().clone() for k, v in base_unet.state_dict().items()}
        for p in engine.world_model.parameters():
            p.requires_grad_(False)

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"],
        )
        peft_unet = get_peft_model(base_unet, lora_cfg).to(self.device)
        peft_unet.train()
        lora_params = [p for p in peft_unet.parameters() if p.requires_grad]

        opt = torch.optim.AdamW(lora_params, lr=3.5e-4, weight_decay=1e-4, fused=True)
        warmup = 16

        def lr_fn(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = (s - warmup) / max(1, lora_steps - warmup)
            return 0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        rng = np.random.default_rng(seed)

        bs = 8
        z_zero = torch.zeros((bs, 4, 32, 48), device=self.device, dtype=self.dtype)
        m_zero = torch.zeros((bs, 1, 32, 48), device=self.device, dtype=self.dtype)
        deltas = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]
        euler_grid = [0.25, 0.3333, 0.5, 0.6667, 0.75, 1.0]

        for step_i in range(lora_steps):
            hist_b = torch.empty((bs, 12, 32, 48), device=self.device, dtype=self.dtype)
            z0_b = torch.empty((bs, 4, 32, 48), device=self.device, dtype=self.dtype)
            act_b = torch.empty((bs,), device=self.device, dtype=torch.long)
            nb_b = torch.zeros((bs,), device=self.device, dtype=torch.long)
            sh_b = torch.empty((bs,), device=self.device, dtype=torch.long)
            th_b = torch.empty((bs, 1024), device=self.device, dtype=self.dtype)

            for b in range(bs):
                mode_r = rng.random()
                cy = int(rng.integers(1, grid_n_y - 1))
                cx = int(rng.integers(1, grid_n_x - 1))

                if mode_r < 0.80:
                    # Arch rollout walk step (exact shifted 3-frame trajectory!)
                    dcx, dcy = deltas[int(rng.integers(0, len(deltas)))]
                    a_id = _action_for_delta(dcx, dcy)
                    y_t, x_t = cy, cx
                    y_1, x_1 = max(0, min(grid_n_y - 1, cy - dcy)), max(0, min(grid_n_x - 1, cx - dcx))
                    y_2, x_2 = max(0, min(grid_n_y - 1, y_1 - dcy)), max(0, min(grid_n_x - 1, x_1 - dcx))
                    y_3, x_3 = max(0, min(grid_n_y - 1, y_2 - dcy)), max(0, min(grid_n_x - 1, x_2 - dcx))
                    h_frames = torch.cat(
                        [z_grid_arch[y_1, x_1], z_grid_arch[y_2, x_2], z_grid_arch[y_3, x_3]], dim=0
                    )
                    if rng.random() < 0.45:
                        nb = int(rng.integers(1, 5))
                        h_frames = h_frames + torch.randn_like(h_frames) * (nb * 0.025)
                    else:
                        nb = 0
                    z0_b[b] = z_grid_arch[y_t, x_t]
                    hist_b[b] = h_frames
                    act_b[b] = a_id
                    nb_b[b] = nb
                    sh_b[b] = DELTA_TO_CLASS.get((x_t - x_1, y_t - y_1), 0)
                    th_b[b] = arch_clip_emb[0]
                elif mode_r < 0.95:
                    # Instant 4-step cross-architecture switch: Original -> Open-Vocab Arch at same (cy, cx)
                    z_src = z_grid_orig[cy, cx]
                    z0_b[b] = z_grid_arch[cy, cx]
                    hist_b[b] = torch.cat([z_src, z_src, z_src], dim=0)
                    act_b[b] = ACTION_SWITCH_THEME
                    nb_b[b] = 0
                    sh_b[b] = 0
                    th_b[b] = arch_clip_emb[0]
                else:
                    # Regularization: preserve base original dynamics
                    dcx, dcy = deltas[int(rng.integers(0, len(deltas)))]
                    y_1, x_1 = max(0, min(grid_n_y - 1, cy - dcy)), max(0, min(grid_n_x - 1, cx - dcx))
                    y_2, x_2 = max(0, min(grid_n_y - 1, y_1 - dcy)), max(0, min(grid_n_x - 1, x_1 - dcx))
                    y_3, x_3 = max(0, min(grid_n_y - 1, y_2 - dcy)), max(0, min(grid_n_x - 1, x_2 - dcx))
                    z0_b[b] = z_grid_orig[cy, cx]
                    hist_b[b] = torch.cat(
                        [z_grid_orig[y_1, x_1], z_grid_orig[y_2, x_2], z_grid_orig[y_3, x_3]], dim=0
                    )
                    act_b[b] = _action_for_delta(dcx, dcy)
                    nb_b[b] = 0
                    sh_b[b] = DELTA_TO_CLASS.get((cx - x_1, cy - y_1), 0)
                    th_b[b] = orig_clip_emb[0]

            with torch.no_grad():
                enc_hidden = engine.world_model.build_conditioning_tokens(
                    action=act_b,
                    noise_bucket=nb_b,
                    shift_cls=sh_b,
                    has_mem=torch.zeros((bs,), device=self.device, dtype=torch.long),
                    theme_clip_emb=th_b,
                    mem_z=None,
                ).to(dtype=self.dtype)

            # Mix exact Euler timesteps + uniform/logit-normal Rectified Flow
            if step_i % 2 == 0:
                t_float = torch.tensor(rng.choice(euler_grid, size=bs), device=self.device, dtype=torch.float32)
            else:
                t_float = torch.sigmoid(torch.randn((bs,), device=self.device, dtype=torch.float32) * 0.9).clamp(0.02, 1.0)
            t_exp = t_float.view(bs, 1, 1, 1).to(dtype=self.dtype)
            eps = torch.randn_like(z0_b)
            z_t = (1.0 - t_exp) * z0_b + t_exp * eps
            v_tgt = (eps - z0_b).float()
            x_in = torch.cat([z_t, hist_b, z_zero, m_zero], dim=1).to(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = peft_unet(x_in, (t_float * 999.0).to(dtype=self.dtype), encoder_hidden_states=enc_hidden).sample
                loss = F.mse_loss(v_pred.float(), v_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

        # Extract CPU LoRA state dict cleanly and restore base UNet intact!
        lora_sd = {k: v.detach().half().cpu().clone() for k, v in get_peft_model_state_dict(peft_unet).items()}
        # Unload wrapper back to plain UNet2DConditionModel and invalidate stale CUDA Graphs!
        raw_unet = peft_unet.unload()
        raw_unet.load_state_dict(base_unet_sd_backup)
        raw_unet.eval()
        engine.world_model.unet = raw_unet.to(self.device, dtype=self.dtype, memory_format=torch.channels_last)
        engine._unet_graph = None
        engine._dec_graph = None
        engine._hd_dec_graph = None
        z_grid_orig_cpu = z_grid_orig.detach().half().cpu().clone()
        del peft_unet, opt, sched, base_unet_sd_backup, z_grid_arch, z_grid_orig
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Part B: Paired Native HD 768x512 Base SD2 VAE Decoder Adaptation (185 steps: 125 crop + 60 polish)
        crop_s = max(80, int(round(hd_steps * 0.675)))
        pol_s = max(40, hd_steps - crop_s)
        dec_sd, pq_sd, hd_sd = engine.restyler._adapt_base_vae_decoder_hd(
            canon_latents=hd_lat_list,
            styled_rgbs_hd=hd_rgb_list,
            player_center_lat=((px0 + px1) // 2, (py0 + py1) // 2),
            crop_steps=crop_s,
            polish_steps=pol_s,
            lr=3.2e-4,
        )

        if offloaded_sdxl and engine._shared_sdxl is not None:
            engine._shared_sdxl.unet.to(self.device)

        elapsed = round(time.perf_counter() - t0, 2)
        return OpenVocabArchSession(
            prompt=arch_prompt,
            seed=seed,
            lora_sd=lora_sd,
            decoder_sd=dec_sd,
            post_quant_sd=pq_sd,
            hd_head_sd=hd_sd,
            z_pano_bg_arch=z_pano_bg_arch,
            z_center_arch=z_center_arch,
            z_grid_orig=z_grid_orig_cpu,
            pano_hd=pano_hd_arch,
            pano_canon=pano_canon_arch,
            player_hd=player_hd_fg,
            adapt_sec=elapsed,
        )

    @staticmethod
    @torch.no_grad()
    def seed_session_start(engine, session: OpenVocabArchSession) -> Dict[str, object]:
        """Seed crisp t=0 hist & Soft-WorldMem panorama anchor + canonical shadow physics."""
        t0 = time.perf_counter()
        cx0, cy0 = engine.memory.cam_x, engine.memory.cam_y
        pvx0, pvy0 = engine.memory.player_vx, engine.memory.player_vy
        engine.memory.reset()
        engine.memory.cam_x, engine.memory.cam_y = cx0, cy0
        engine.memory.player_vx, engine.memory.player_vy = pvx0, pvy0

        session.anchor_origin_xy = (cx0 - OpenVocabArchDistiller.MARGIN_LAT, cy0 - OpenVocabArchDistiller.MARGIN_LAT)
        engine._active_ov_session = session
        engine._prev_cam_xy = (cx0, cy0)

        z_center = session.z_center_arch.to(device=engine.device, dtype=engine.dtype)
        z_bg = session.z_pano_bg_arch.to(device=engine.device, dtype=engine.dtype)
        engine.hist = [z_center, z_center.clone(), z_center.clone()]

        # Anchor player-free panorama into SpatialMemoryBank with Soft WorldMem pinned guidance
        # (`query_pinned(mask_player=True)` excludes player sprite; edges feather smoothly past +-12 latents!)
        ph_lat, pw_lat = z_bg.shape[-2], z_bg.shape[-1]
        py0 = cy0 - OpenVocabArchDistiller.MARGIN_LAT
        px0 = cx0 - OpenVocabArchDistiller.MARGIN_LAT
        py1 = py0 + ph_lat
        px1 = px0 + pw_lat

        cy_a = max(0, py0)
        cy_b = min(engine.memory.canvas_h, py1)
        cx_a = max(0, px0)
        cx_b = min(engine.memory.canvas_w, px1)
        sy_a, sy_b = cy_a - py0, ph_lat - (py1 - cy_b)
        sx_a, sx_b = cx_a - px0, pw_lat - (px1 - cx_b)
        if cy_b > cy_a and cx_b > cx_a:
            engine.memory.canvas[:, cy_a:cy_b, cx_a:cx_b] = z_bg[0, :, sy_a:sy_b, sx_a:sx_b]
            engine.memory.valid[:, cy_a:cy_b, cx_a:cx_b] = 1.0
            engine.memory.pinned[:, cy_a:cy_b, cx_a:cx_b] = True
            engine.memory.has_arch_anchor = True

        # Seed 5 spatially-spread WorldMem keyframe units across the +-12 panorama!
        m_lat = OpenVocabArchDistiller.MARGIN_LAT
        for dy, dx in [(0, 0), (0, 8), (0, -8), (8, 0), (-8, 0)]:
            yy, xx = m_lat + dy, m_lat + dx
            if 0 <= yy <= ph_lat - engine.latent_h and 0 <= xx <= pw_lat - engine.latent_w:
                engine.memory.cam_x = cx0 + dx
                engine.memory.cam_y = cy0 + dy
                u_z = z_bg[:, :, yy : yy + engine.latent_h, xx : xx + engine.latent_w]
                engine.memory.record_memory_unit(u_z, is_edit=False, min_cam_dist=0)
        engine.memory.cam_x, engine.memory.cam_y = cx0, cy0

        arch_key, new_emb = engine._resolve_theme_embedding(session.prompt)
        engine.active_arch = arch_key
        engine._active_theme_emb = new_emb

        canon_rgb = engine._decode_canonical(z_center)
        disp_rgb = engine._decode_active(z_center)
        engine.current_canon_rgb = canon_rgb
        engine.current_display_rgb = disp_rgb
        dt = time.perf_counter() - t0
        return {
            "active_arch": engine.active_arch,
            "active_style": None if engine.restyler.active_style is None else engine.restyler.active_style.split("::")[-1],
            "switch_sec": round(dt, 3),
            "frame": disp_rgb,
            "canon_frame": canon_rgb,
        }

    @staticmethod
    def activate_hd_decoder(engine, session: OpenVocabArchSession) -> str:
        """Register & activate Paired HD 768x512 Base SD2 VAE Decoder weights in restyler (safe after reset())."""
        tag = f"ov::{session.prompt[:24]}"
        engine.restyler.sessions[tag] = StyleDecoderSession(
            style_prompt=tag,
            seed=session.seed,
            decoder_sd=session.decoder_sd,
            post_quant_sd=session.post_quant_sd,
            hd_head_sd=session.hd_head_sd,
            switch_sec=session.adapt_sec,
            num_teacher_tiles=8,
        )
        engine.restyler.active_style = tag
        engine._swap_vae_decoder_inplace(
            session.decoder_sd,
            session.post_quant_sd,
            tag=tag,
            hd_sd=session.hd_head_sd,
        )
        return tag

    @staticmethod
    def apply_session_to_engine(engine, session: OpenVocabArchSession) -> Dict[str, torch.Tensor]:
        """Merge cached Open-Vocab LoRA directly into World Model UNet + recapture CUDA Graphs (~0.5s -> 20+ FPS!)."""
        base_backup = {k: v.detach().half().cpu().clone() for k, v in engine.world_model.unet.state_dict().items()}
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out"],
        )
        peft_unet = get_peft_model(engine.world_model.unet, lora_cfg).to(engine.device)
        set_peft_model_state_dict(peft_unet, {k: v.to(engine.device, dtype=engine.dtype) for k, v in session.lora_sd.items()})
        merged = peft_unet.merge_and_unload().to(engine.device, dtype=engine.dtype, memory_format=torch.channels_last).eval()
        engine.world_model.unet = merged
        engine._unet_graph = None
        engine._dec_graph = None
        engine._hd_dec_graph = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        engine.warmup()

        # Register & activate paired HD 768x512 VAE decoder weights in restyler so _decode_canonical preserves HD!
        OpenVocabArchDistiller.activate_hd_decoder(engine, session)
        return base_backup

    @staticmethod
    def restore_base_engine(engine, base_backup: Dict[str, torch.Tensor]) -> None:
        engine.restyler.active_style = None
        engine.world_model.unet.load_state_dict(
            {k: v.to(engine.device, dtype=engine.dtype) for k, v in base_backup.items()}
        )
        engine.world_model.unet = engine.world_model.unet.to(memory_format=torch.channels_last).eval()
        engine._activate_pixelart_decoder()
        engine._unet_graph = None
        engine._dec_graph = None
        engine._hd_dec_graph = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        engine.warmup()
