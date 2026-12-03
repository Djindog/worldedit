"""Quick visual ablation of Structure-Relaxed Semantic Architecture Redesign Teachers.

Compares:
  Col 0: Canonical World Model frame (Paper Town & Cotton Town)
  Col 1: Baseline v6 Tight PnP (pnp_frac=0.60, s=0.72, Base SDXL) -> texture skin only!
  Col 2: Recipe A (Ortho-LoRA, loose PnP=0.22, s=0.84) -> architectural reshaping!
  Col 3: Recipe B (Semantic Layout Abstraction + Ortho-LoRA, loose PnP=0.18, s=0.88) -> full building redesign!

Tests 3 rich semantic world themes:
  1. Medieval Fantasy Kingdom (stone castles, turrets, battlements, cobblestone)
  2. Ancient Japanese Edo Castle Town (curved pagodas, wooden shrines, cherry blossoms)
  3. Sci-Fi Cyberpunk Megacity (futuristic neon towers, metal skyscrapers, cyber walkways)
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import contextlib
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from PIL import Image, ImageDraw

from src.global_restyler import _PnPAttnProcessor
from src.object_editor import _set_peft_lora_scale
from src.paths import pretrained_snapshot, project_path


def make_semantic_layout_canvas(canon_rgb: np.ndarray, theme: str, seed: int = 42) -> np.ndarray:
    """Pure image-space semantic abstraction (ZERO game engine!).

    Erases high-frequency modern building textures (flat brick roofs, blue Mart M sign) while
    preserving coarse walkable road vs grass vs building-footprint regions so SDXL freely
    redesigns buildings into medieval castles / pagodas / sci-fi towers without breaking roads!
    """
    H, W = canon_rgb.shape[:2]
    hsv = cv2.cvtColor(canon_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Classify coarse terrain vs structure pixels purely from HSV of the generated frame:
    # - Sandy road: warm yellow-tan (h in [14..32], moderate saturation, high value)
    road_mask = ((h >= 12) & (h <= 34) & (s >= 45) & (s <= 170) & (v >= 155)).astype(np.float32)
    # - Meadow grass: green (h in [52..92], medium-high saturation)
    grass_mask = ((h >= 50) & (h <= 96) & (s >= 65) & (v >= 100)).astype(np.float32)
    # Clean morphological masks
    k3 = np.ones((5, 5), np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, k3)
    grass_mask = cv2.morphologyEx(grass_mask, cv2.MORPH_CLOSE, k3)
    terrain_mask = np.clip(road_mask + grass_mask, 0.0, 1.0)
    building_mask = 1.0 - terrain_mask

    # Heavily simplify building regions (erase modern roof/Mart details -> clean semantic block!)
    small = cv2.resize(canon_rgb, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    coarse_bldg = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    smooth_terrain = cv2.bilateralFilter(canon_rgb, d=5, sigmaColor=35, sigmaSpace=5).astype(np.float32)

    # Theme-aligned base palette tinting so SDXL starts in the right semantic basin!
    if theme == "medieval":
        # Buildings -> warm castle limestone grey/tan; roads -> cool stone cobblestone; grass -> rich forest moss
        bldg_tint = coarse_bldg * 0.45 + np.array([138.0, 132.0, 124.0], dtype=np.float32) * 0.55
        road_tint = smooth_terrain * 0.45 + np.array([158.0, 152.0, 142.0], dtype=np.float32) * 0.55
        grass_tint = smooth_terrain * 0.70 + np.array([56.0, 135.0, 74.0], dtype=np.float32) * 0.30
    elif theme == "edo":
        # Buildings -> dark slate pagoda roofs & cream plaster; roads -> pale gravel; grass -> bamboo/sakura green
        bldg_tint = coarse_bldg * 0.40 + np.array([120.0, 108.0, 104.0], dtype=np.float32) * 0.60
        road_tint = smooth_terrain * 0.55 + np.array([186.0, 174.0, 150.0], dtype=np.float32) * 0.45
        grass_tint = smooth_terrain * 0.72 + np.array([76.0, 145.0, 88.0], dtype=np.float32) * 0.28
    else:  # cyberpunk_arch
        # Buildings -> dark steel/cyan skyscrapers; roads -> dark wet cyber boulevard; grass -> glowing neon grid turf
        bldg_tint = coarse_bldg * 0.32 + np.array([46.0, 56.0, 96.0], dtype=np.float32) * 0.68
        road_tint = smooth_terrain * 0.28 + np.array([34.0, 38.0, 62.0], dtype=np.float32) * 0.72
        grass_tint = smooth_terrain * 0.35 + np.array([24.0, 78.0, 92.0], dtype=np.float32) * 0.65

    # Soft feathering between terrain and building masks
    b_m = cv2.GaussianBlur(building_mask, (7, 7), 0)[..., None]
    r_m = cv2.GaussianBlur(road_mask, (5, 5), 0)[..., None]
    g_m = np.clip(1.0 - b_m - r_m, 0.0, 1.0)

    out = b_m * bldg_tint + r_m * road_tint + g_m * grass_tint
    # Mild organic variation inside buildings so SDXL creates distinct towers/turrets/windows
    rng = np.random.default_rng(seed)
    noise = cv2.resize(rng.normal(0.0, 1.0, (H // 8, W // 8, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    out = out + b_m * noise * 14.0
    return np.clip(out, 0, 255).astype(np.uint8)


@torch.no_grad()
def run_pnp_sdxl(
    pipe: StableDiffusionXLImg2ImgPipeline,
    struct_rgb: np.ndarray,
    init_rgb: np.ndarray,
    pos_prompt: str,
    neg_prompt: str,
    strength: float,
    pnp_frac: float,
    alpha_qk: float,
    alpha_feat: float,
    use_ortho_lora: bool,
    lora_scale: float = 0.56,
    num_steps: int = 20,
    guidance_scale: float = 8.5,
    seed: int = 42,
    up_h: int = 640,
    up_w: int = 960,
) -> np.ndarray:
    device = pipe.device
    dtype = pipe.unet.dtype
    orig_sched = pipe.scheduler
    base_unet = pipe.unet.base_model.model if isinstance(pipe.unet, PeftModel) else pipe.unet
    orig_procs = dict(base_unet.attn_processors)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        orig_sched.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
    )

    pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
    if pnp_frac > 0.0:
        new_procs = {}
        for name, proc in orig_procs.items():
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

        hooks = [
            base_unet.up_blocks[0].resnets[1].register_forward_hook(_feat_hook),
            base_unet.up_blocks[1].resnets[1].register_forward_hook(_feat_hook),
        ]
    else:
        hooks = []

    if use_ortho_lora and isinstance(pipe.unet, PeftModel):
        pipe.unet.set_adapter("txm_ortho")
        _set_peft_lora_scale(pipe.unet, lora_scale)
        lora_ctx = contextlib.nullcontext()
    elif isinstance(pipe.unet, PeftModel):
        lora_ctx = pipe.unet.disable_adapter()
    else:
        lora_ctx = contextlib.nullcontext()
    cross_kwargs = None

    try:
        with lora_ctx:
            s_up = cv2.resize(struct_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            i_up = cv2.resize(init_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            t_s = torch.from_numpy(s_up).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            t_i = torch.from_numpy(i_up).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            z_s = (pipe.vae.encode(t_s).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)
            z_i = (pipe.vae.encode(t_i).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)

            pe, ne, ppe, npe = pipe.encode_prompt(
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
            )
            add_time_ids, add_neg_time_ids = pipe._get_add_time_ids(
                (up_h, up_w), (0, 0), (up_h, up_w),
                6.0, 2.5, (up_h, up_w), (0, 0), (up_h, up_w),
                dtype=pe.dtype,
                text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
            )
            add_time_ids = add_time_ids.to(device)
            add_neg_time_ids = add_neg_time_ids.to(device)

            if pnp_frac > 0.0:
                pe_cat = torch.cat([ne, ne, pe], dim=0)
                ppe_cat = torch.cat([npe, npe, ppe], dim=0)
                tid_cat = torch.cat([add_neg_time_ids, add_neg_time_ids, add_time_ids], dim=0)
            else:
                pe_cat = torch.cat([ne, pe], dim=0)
                ppe_cat = torch.cat([npe, ppe], dim=0)
                tid_cat = torch.cat([add_neg_time_ids, add_time_ids], dim=0)

            pipe.scheduler.set_timesteps(num_steps, device=device)
            timesteps, n_active = pipe.get_timesteps(num_steps, strength, device)
            gen = torch.Generator(device=device).manual_seed(seed)
            eps = torch.randn(z_i.shape, generator=gen, device=device, dtype=dtype)
            lat = pipe.scheduler.add_noise(z_i, eps, timesteps[:1])

            n_pnp = int(round(n_active * pnp_frac))
            for idx, t in enumerate(timesteps):
                if pnp_frac > 0.0:
                    if idx < n_pnp:
                        decay = 1.0 - 0.5 * (idx / max(n_pnp, 1))
                        pnp_state["alpha_qk"] = alpha_qk * decay
                        pnp_state["alpha_feat"] = alpha_feat * decay
                    else:
                        pnp_state["alpha_qk"] = 0.0
                        pnp_state["alpha_feat"] = 0.0
                    z_ref_t = pipe.scheduler.add_noise(z_s, eps, t.unsqueeze(0))
                    lat_in = pipe.scheduler.scale_model_input(torch.cat([z_ref_t, lat, lat], dim=0), t)
                    noise_pred = pipe.unet(
                        lat_in, t, encoder_hidden_states=pe_cat,
                        added_cond_kwargs={"text_embeds": ppe_cat, "time_ids": tid_cat},
                        cross_attention_kwargs=cross_kwargs, return_dict=False,
                    )[0]
                    _, n_uncond, n_text = noise_pred.chunk(3)
                else:
                    lat_in = pipe.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                    noise_pred = pipe.unet(
                        lat_in, t, encoder_hidden_states=pe_cat,
                        added_cond_kwargs={"text_embeds": ppe_cat, "time_ids": tid_cat},
                        cross_attention_kwargs=cross_kwargs, return_dict=False,
                    )[0]
                    n_uncond, n_text = noise_pred.chunk(2)

                pred = n_uncond + guidance_scale * (n_text - n_uncond)
                lat = pipe.scheduler.step(pred, t, lat, return_dict=False)[0]

            dec = pipe.vae.decode((lat.float() / pipe.vae.config.scaling_factor), return_dict=False)[0].clamp(-1, 1)
            rgb_up = ((dec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            return cv2.resize(rgb_up, (384, 256), interpolation=cv2.INTER_AREA)
    finally:
        for h in hooks:
            h.remove()
        base_unet.set_attn_processor(orig_procs)
        pipe.scheduler = orig_sched


def label_tile(rgb: np.ndarray, title: str) -> np.ndarray:
    bar = Image.new("RGB", (rgb.shape[1], 28), (18, 22, 30))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 7), title, fill=(240, 245, 255))
    return np.concatenate([np.array(bar), rgb], axis=0)


def main() -> None:
    out_dir = project_path("outputs/verify_semantic_arch")
    os.makedirs(out_dir, exist_ok=True)

    # Load 2 canonical World Model generated frames (Paper Town start + Cotton Town plaza from verify_4x_world!)
    im_paper = np.array(Image.open(project_path("outputs/verify_4x_world/01_zeroshot_papertown.png")).convert("RGB"))
    im_cotton = np.array(Image.open(project_path("outputs/verify_4x_world/05_cotton_town_plaza.png")).convert("RGB"))
    # Also grab a Cotton Town buildings frame from eval strip (left top 384x256 of step_08000_strip_cotton_clean.png)
    strip_ct = np.array(Image.open(project_path("outputs/world_model_eval_4x/step_08000_strip_cotton_clean.png")).convert("RGB"))
    im_cotton_houses = strip_ct[512:768, 384:768].copy()  # generated Cotton Town houses row 3!

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        pretrained_snapshot("sdxl"), torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    pipe.vae.to(torch.float32)
    pipe.unet = PeftModel.from_pretrained(
        pipe.unet, project_path("checkpoints/sdxl_ortho_lora"), adapter_name="txm_ortho"
    ).to("cuda", dtype=torch.float16)
    pipe.set_progress_bar_config(disable=True)

    themes = [
        (
            "medieval",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art medieval fantasy kingdom, "
            "stone castle keeps with crenellated battlements and corner towers, medieval arched wooden gates, "
            "cobblestone streets, red heraldic banners, torches, flat 2D overhead RPG tileset, crisp pixel edges",
            "modern house, blue convenience store, letter M sign, flat grey roof, asphalt, cars, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
        (
            "edo",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art ancient Japanese Edo castle town, "
            "curved dark blue-grey pagoda tile roofs with golden finials, traditional wooden shoji inns, "
            "pink cherry blossom trees, stone torii lanterns, pale gravel road, flat 2D overhead RPG tileset",
            "modern house, blue convenience store, letter M sign, western brick house, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
        (
            "cyberpunk_arch",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art futuristic sci-fi cyberpunk megacity, "
            "sleek dark metallic skyscraper bases with glowing cyan and magenta neon roofs, holographic towers, "
            "high-tech steel plazas, glowing neon road walkways, flat 2D overhead RPG tileset",
            "wooden house, brown brick, medieval, green meadow grass, rural village, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
    ]

    for scene_name, img in [("papertown", im_paper), ("cottontown", im_cotton_houses)]:
        rows = []
        for theme_key, pos_p, neg_p in themes:
            t0 = time.perf_counter()
            # Col 1: Baseline Tight PnP (texture skin only!)
            base_out = run_pnp_sdxl(
                pipe, img, img, pos_p.replace("tuxemon_ortho, ", ""), neg_p,
                strength=0.72, pnp_frac=0.60, alpha_qk=0.72, alpha_feat=0.50,
                use_ortho_lora=False, num_steps=16, seed=42,
            )
            # Col 2: Recipe A — Ortho-LoRA + Loose PnP (0.22, s=0.84)
            rec_a = run_pnp_sdxl(
                pipe, img, img, pos_p, neg_p,
                strength=0.84, pnp_frac=0.22, alpha_qk=0.55, alpha_feat=0.35,
                use_ortho_lora=True, lora_scale=0.58, num_steps=20, seed=42,
            )
            # Col 3: Recipe B — Semantic Layout Abstraction + Ortho-LoRA + Loose PnP (0.18, s=0.88)
            sem_canvas = make_semantic_layout_canvas(img, theme_key, seed=42)
            rec_b = run_pnp_sdxl(
                pipe, img, sem_canvas, pos_p, neg_p,
                strength=0.88, pnp_frac=0.18, alpha_qk=0.45, alpha_feat=0.25,
                use_ortho_lora=True, lora_scale=0.60, num_steps=20, seed=42,
            )
            dt = time.perf_counter() - t0
            print(f"[{scene_name} | {theme_key}] done in {dt:.1f}s", flush=True)
            row = np.concatenate([
                label_tile(img, f"{scene_name}: Canonical"),
                label_tile(base_out, f"v6 Tight PnP ({theme_key})"),
                label_tile(rec_a, f"Recipe A: LoosePnP+LoRA"),
                label_tile(rec_b, f"Recipe B: SemLayout+LoRA"),
            ], axis=1)
            rows.append(row)
        grid = np.concatenate(rows, axis=0)
        out_path = os.path.join(out_dir, f"teacher_ablation_{scene_name}.png")
        Image.fromarray(grid).save(out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
