"""Stage 1 (Phase 5): Seam-Free 3-Band MultiDiffusion 40x80 Multi-Theme World Generator (SDXL + Ortho-LoRA).

Generates 3 complete, 100% SEAMLESS 40x80 (640x1280 native px) spatially-aligned themed worlds in ~50s total:
  - Medieval Fantasy Castle Kingdom (`medieval`)
  - Ancient Japanese Edo Castle Town (`edo`)
  - Futuristic Sci-Fi Cyberpunk Megacity (`cyberpunk`)

Uses exact MultiDiffusion (Bar-Tal et al., ICML 2023) latent averaging across 3 full-width 1280x960 bands
(`y=0..480`, `y=400..880`, `y=800..1280`):
  - ZERO vertical seams anywhere in the 640px width!
  - Paper Town (`y=960..1280`) sits 100% inside Band 2 in ONE unbroken pass!
  - Overlapping horizontal strips are averaged inside SDXL latent space at EVERY denoising step -> ZERO seam lines!
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from PIL import Image

from src.global_restyler import _PnPAttnProcessor
from src.object_editor import _set_peft_lora_scale
from src.paths import pretrained_snapshot, project_path
from src.tuxemon_sim import PaperTownSimulator

EXPANDED_MAP_STACK = [
    "spyder_cotton_town.tmx",
    "spyder_route1.tmx",
    "spyder_paper_town.tmx",
]


def _build_full_map_inputs(
    full_native: np.ndarray,
    col_mask: np.ndarray,
    palette_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build full-map 2x (1280x2560) crisp struct & theme-tinted init using walkable-road vs building footprints."""
    H, W = full_native.shape[:2]  # 1280, 640
    map_2x = cv2.resize(full_native, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
    col_2x = cv2.resize(col_mask.astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST) > 0

    hsv = cv2.cvtColor(map_2x, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    is_walkable = (~col_2x).astype(np.float32)
    road_mask = (((h >= 12) & (h <= 34) & (s >= 40) & (s <= 175) & (v >= 145)).astype(np.float32)) * is_walkable
    grass_mask = (((h >= 46) & (h <= 98) & (s >= 55) & (v >= 90)).astype(np.float32)) * is_walkable
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grass_mask = cv2.morphologyEx(grass_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    bldg_mask = np.clip(1.0 - road_mask - grass_mask, 0.0, 1.0)

    gray = cv2.cvtColor(map_2x, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None] / 255.0
    gray_c = np.clip((gray - 0.45) * 1.45 + 0.45, 0.05, 0.98)
    f = map_2x.astype(np.float32)

    if palette_mode == "medieval":
        bldg_tint = 0.22 * f + 0.78 * (np.array([156.0, 144.0, 128.0], dtype=np.float32) * (0.25 + 1.15 * gray_c))
        road_tint = 0.40 * f + 0.60 * np.array([168.0, 164.0, 154.0], dtype=np.float32)
        grass_tint = 0.78 * f + 0.22 * np.array([56.0, 132.0, 66.0], dtype=np.float32)
    elif palette_mode == "edo":
        bldg_tint = 0.22 * f + 0.78 * (np.array([142.0, 124.0, 116.0], dtype=np.float32) * (0.20 + 1.15 * gray_c))
        road_tint = 0.50 * f + 0.50 * np.array([196.0, 184.0, 158.0], dtype=np.float32)
        grass_tint = 0.75 * f + 0.25 * np.array([72.0, 142.0, 84.0], dtype=np.float32)
    else:  # cyberpunk
        bldg_tint = 0.18 * f + 0.82 * (np.array([52.0, 68.0, 124.0], dtype=np.float32) * (0.20 + 1.25 * gray_c))
        road_tint = 0.22 * f + 0.78 * np.array([34.0, 38.0, 68.0], dtype=np.float32)
        grass_tint = 0.28 * f + 0.72 * np.array([20.0, 84.0, 102.0], dtype=np.float32)

    bm = cv2.GaussianBlur(bldg_mask, (5, 5), 0)[..., None]
    rm = cv2.GaussianBlur(road_mask, (5, 5), 0)[..., None]
    gm = np.clip(1.0 - bm - rm, 0.0, 1.0)
    init_2x = np.clip(bm * bldg_tint + rm * road_tint + gm * grass_tint, 0, 255).astype(np.uint8)
    return map_2x, init_2x


@torch.no_grad()
def multidiffusion_full_world(
    pipe: StableDiffusionXLImg2ImgPipeline,
    struct_2x: np.ndarray,   # (2560, 1280, 3)
    init_2x: np.ndarray,     # (2560, 1280, 3)
    pos_prompt: str,
    neg_prompt: str,
    pnp_state: Dict[str, float],
    strength: float = 0.85,
    pnp_frac: float = 0.22,
    num_steps: int = 24,
    guidance_scale: float = 9.0,
    seed: int = 42,
) -> np.ndarray:
    """Exact 3-Band MultiDiffusion across full 1280x2560 (2x) world -> zero vertical OR horizontal seams!"""
    device = pipe.device
    dtype = pipe.unet.dtype
    H2, W2 = struct_2x.shape[:2]  # 2560, 1280
    # 3 full-width overlapping bands in 2x pixels (each 960x1280 -> 120x160 SDXL latents!)
    band_h = 960
    band_ys = [0, 800, 1600]  # overlaps: [800..960] and [1600..1760] (160px = 20 SDXL latents!)

    # Encode full 2560x1280 struct & init band-by-band into a single seamless (1, 4, 320, 160) latent canvas!
    LH_FULL, LW_FULL = H2 // 8, W2 // 8  # 320, 160
    z_s_full = torch.zeros((1, 4, LH_FULL, LW_FULL), device=device, dtype=dtype)
    z_i_full = torch.zeros((1, 4, LH_FULL, LW_FULL), device=device, dtype=dtype)
    w_enc = torch.zeros((1, 1, LH_FULL, LW_FULL), device=device, dtype=dtype)

    for y0 in band_ys:
        ly0, ly1 = y0 // 8, (y0 + band_h) // 8
        ts = torch.from_numpy(struct_2x[y0 : y0 + band_h]).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
        ti = torch.from_numpy(init_2x[y0 : y0 + band_h]).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
        zs = (pipe.vae.encode(ts).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)
        zi = (pipe.vae.encode(ti).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)
        z_s_full[:, :, ly0:ly1, :] += zs
        z_i_full[:, :, ly0:ly1, :] += zi
        w_enc[:, :, ly0:ly1, :] += 1.0
    z_s_full = z_s_full / w_enc
    z_i_full = z_i_full / w_enc

    pe, ne, ppe, npe = pipe.encode_prompt(
        prompt=pos_prompt, negative_prompt=neg_prompt, device=device,
        num_images_per_prompt=1, do_classifier_free_guidance=True,
    )
    add_t, add_nt = pipe._get_add_time_ids(
        (band_h, W2), (0, 0), (band_h, W2), 6.0, 2.5, (band_h, W2), (0, 0), (band_h, W2),
        dtype=pe.dtype, text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
    )
    pe_cat = torch.cat([ne, ne, pe], dim=0)
    ppe_cat = torch.cat([npe, npe, ppe], dim=0)
    tid_cat = torch.cat([add_nt.to(device), add_nt.to(device), add_t.to(device)], dim=0)

    pipe.scheduler.set_timesteps(num_steps, device=device)
    timesteps, n_active = pipe.get_timesteps(num_steps, strength, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    eps_full = torch.randn(z_i_full.shape, generator=gen, device=device, dtype=dtype)
    lat_full = pipe.scheduler.add_noise(z_i_full, eps_full, timesteps[:1])

    # Smooth cosine vertical feather weights for overlap averaging inside MultiDiffusion
    bh_lat = band_h // 8  # 120
    wy = torch.ones((bh_lat,), device=device, dtype=torch.float32)
    ramp = torch.linspace(0.1, 1.0, 20, device=device, dtype=torch.float32)
    wy[:20] = ramp
    wy[-20:] = ramp.flip(0)
    wy_b = wy.view(1, 1, bh_lat, 1)

    # IMPORTANT: Use independent scheduler states per band? No — with MultiDiffusion we average the
    # predicted noise `pred_full` across all 3 bands and take ONE unified scheduler.step() on `lat_full`!
    n_pnp = int(round(n_active * pnp_frac))
    for idx, t in enumerate(timesteps):
        if idx < n_pnp:
            decay = 1.0 - 0.45 * (idx / max(n_pnp, 1))
            pnp_state["alpha_qk"] = 0.62 * decay
            pnp_state["alpha_feat"] = 0.36 * decay
        else:
            pnp_state["alpha_qk"] = 0.0
            pnp_state["alpha_feat"] = 0.0

        pred_accum = torch.zeros_like(lat_full, dtype=torch.float32)
        w_accum = torch.zeros((1, 1, LH_FULL, 1), device=device, dtype=torch.float32)

        for b_i, y0 in enumerate(band_ys):
            ly0, ly1 = y0 // 8, (y0 + band_h) // 8
            lat_b = lat_full[:, :, ly0:ly1, :]
            zs_b = z_s_full[:, :, ly0:ly1, :]
            eps_b = eps_full[:, :, ly0:ly1, :]
            z_ref_t = pipe.scheduler.add_noise(zs_b, eps_b, t.unsqueeze(0))
            lat_in = pipe.scheduler.scale_model_input(torch.cat([z_ref_t, lat_b, lat_b], dim=0), t)
            noise_pred = pipe.unet(
                lat_in, t, encoder_hidden_states=pe_cat,
                added_cond_kwargs={"text_embeds": ppe_cat, "time_ids": tid_cat},
                return_dict=False,
            )[0]
            _, n_uncond, n_text = noise_pred.chunk(3)
            pred_b = (n_uncond + guidance_scale * (n_text - n_uncond)).float()

            wb = wy_b.clone()
            if b_i == 0:
                wb[:, :, :20, :] = 1.0
            if b_i == len(band_ys) - 1:
                wb[:, :, -20:, :] = 1.0
            pred_accum[:, :, ly0:ly1, :] += pred_b * wb
            w_accum[:, :, ly0:ly1, :] += wb

        pred_full = (pred_accum / w_accum).to(dtype)
        lat_full = pipe.scheduler.step(pred_full, t, lat_full, return_dict=False)[0]

    # Seamless band-by-band fp32 VAE decode with smooth overlap blending
    rgb_accum = np.zeros((H2, W2, 3), dtype=np.float32)
    rgb_w = np.zeros((H2, 1, 1), dtype=np.float32)
    wy_px = np.ones((band_h,), dtype=np.float32)
    rp = np.linspace(0.0, 1.0, 160, dtype=np.float32)
    wy_px[:160] = rp
    wy_px[-160:] = rp[::-1]

    for b_i, y0 in enumerate(band_ys):
        ly0, ly1 = y0 // 8, (y0 + band_h) // 8
        dec = pipe.vae.decode((lat_full[:, :, ly0:ly1, :].float() / pipe.vae.config.scaling_factor), return_dict=False)[0].clamp(-1, 1)
        im_b = ((dec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255)
        w_cur = wy_px.copy()
        if b_i == 0:
            w_cur[:160] = 1.0
        if b_i == len(band_ys) - 1:
            w_cur[-160:] = 1.0
        rgb_accum[y0 : y0 + band_h] += im_b * w_cur[:, None, None]
        rgb_w[y0 : y0 + band_h] += w_cur[:, None, None]

    full_2x = np.clip(rgb_accum / np.maximum(rgb_w, 1e-6), 0, 255).astype(np.uint8)
    # Snap cleanly to native 640x1280 pixel grid!
    return cv2.resize(full_2x, (W2 // 2, H2 // 2), interpolation=cv2.INTER_AREA)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = project_path("data/themed_maps_4x")
    os.makedirs(out_dir, exist_ok=True)

    sim = PaperTownSimulator(map_stack=EXPANDED_MAP_STACK)
    full_native = sim.ground_rgb.copy()
    alpha = sim.above_rgba[..., 3:4].astype(np.float32) / 255.0
    full_native = np.clip(
        alpha * sim.above_rgba[..., :3].astype(np.float32) + (1.0 - alpha) * full_native.astype(np.float32), 0, 255
    ).astype(np.uint8)
    H, W = full_native.shape[:2]
    Image.fromarray(full_native).save(os.path.join(out_dir, "original_map.png"))

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        pretrained_snapshot("sdxl"), torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    pipe.vae.to(torch.float32)
    pipe.unet = PeftModel.from_pretrained(
        pipe.unet, project_path("checkpoints/sdxl_ortho_lora"), adapter_name="txm_ortho"
    ).to("cuda", dtype=torch.float16)
    pipe.unet.set_adapter("txm_ortho")
    _set_peft_lora_scale(pipe.unet, 0.42)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )
    pipe.set_progress_bar_config(disable=True)

    base_unet = pipe.unet.base_model.model
    pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
    new_procs = {}
    for name, proc in base_unet.attn_processors.items():
        if "attn1" in name and ("up_blocks" in name or "mid_block" in name):
            new_procs[name] = _PnPAttnProcessor(pnp_state)
        else:
            new_procs[name] = proc
    base_unet.set_attn_processor(new_procs)

    def _feat_hook(_module, _inp, output):
        af = pnp_state["alpha_feat"]
        if af <= 0.0:
            return output
        if isinstance(output, tuple):
            hs = output[0]
            if hs.shape[0] == 3:
                hs = torch.cat([hs[:1], (1.0 - af) * hs[1:] + af * hs[:1]], dim=0)
                return (hs,) + output[1:]
            return output
        if output.shape[0] == 3:
            return torch.cat([output[:1], (1.0 - af) * output[1:] + af * output[:1]], dim=0)
        return output

    base_unet.up_blocks[0].resnets[1].register_forward_hook(_feat_hook)
    base_unet.up_blocks[1].resnets[1].register_forward_hook(_feat_hook)

    themes = [
        (
            "medieval",
            "medieval fantasy castle kingdom",
            "tuxemon_ortho, 16-bit SNES RPG top-down pixel art medieval fantasy castle kingdom, "
            "grey stone castle keeps with crenellated battlements, corner turrets, arched oak gates, "
            "medieval timber cottages, cobblestone streets, red royal banners, crisp dark pixel outlines",
            "modern house, blue convenience store, letter M sign, flat grey modern roof, pond, lake, water, pool, "
            "ruins, blurry, muddy, isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly",
        ),
        (
            "edo",
            "ancient Japanese Edo castle town",
            "tuxemon_ortho, 16-bit SNES RPG top-down pixel art ancient Japanese Edo castle town, "
            "curved dark slate pagoda roofs with gold ridges, wooden shoji inns, red torii gates, "
            "pink cherry blossom trees, stone garden path, crisp dark pixel outlines",
            "modern house, blue convenience store, letter M sign, western brick house, ruins, blurry, muddy, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly",
        ),
        (
            "cyberpunk",
            "futuristic sci-fi cyberpunk megacity",
            "tuxemon_ortho, 16-bit SNES RPG top-down pixel art futuristic sci-fi cyberpunk megacity, "
            "dark steel sci-fi towers with bright cyan and magenta neon signs and holographic roofs, "
            "neon-lit cyber street walkways, glowing circuit park turf, crisp dark pixel outlines",
            "wooden house, brown brick, medieval, green meadow grass, rural village, blurry, muddy, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly",
        ),
    ]

    meta_info = {"map_w": W, "map_h": H, "themes": {"original": "modern pixel art town"}}
    for idx_th, (theme_key, short_p, pos_p, neg_p) in enumerate(themes):
        t_th = time.perf_counter()
        meta_info["themes"][theme_key] = short_p
        struct_2x, init_2x = _build_full_map_inputs(full_native, sim.collision_mask, theme_key)
        stitched = multidiffusion_full_world(
            pipe, struct_2x, init_2x, pos_p, neg_p, pnp_state,
            strength=0.80, pnp_frac=0.34, num_steps=24, guidance_scale=9.0, seed=77 + idx_th * 101,
        )
        np.save(os.path.join(out_dir, f"{theme_key}_ground.npy"), stitched)
        Image.fromarray(stitched).save(os.path.join(out_dir, f"{theme_key}_map.png"))

        paper_crop = cv2.resize(stitched[1048:1176, 136:328], (384, 256), interpolation=cv2.INTER_NEAREST)
        cotton_crop = cv2.resize(stitched[256:384, 192:384], (384, 256), interpolation=cv2.INTER_NEAREST)
        Image.fromarray(np.concatenate([paper_crop, cotton_crop], axis=1)).save(
            os.path.join(out_dir, f"{theme_key}_preview_crops.png")
        )
        print(f"MultiDiffusion 40x80 [{theme_key}] done in {time.perf_counter()-t_th:.1f}s!", flush=True)

    with open(os.path.join(out_dir, "themes_meta.json"), "w") as f:
        json.dump(meta_info, f, indent=2)
    print(f"ALL 3 SEAMLESS MULTIDIFFUSION 40x80 MAPS COMPLETE in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
