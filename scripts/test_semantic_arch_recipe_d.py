"""Test Recipe D: Crisp Architectural Redesign with Player-Erased Init + Balanced Ortho-LoRA (0.40) + Road-Aligned Layout."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from PIL import Image

from scripts.test_semantic_arch_recipe_c import composite_clean_player
from scripts.test_semantic_arch_teachers import label_tile, run_pnp_sdxl
from src.paths import pretrained_snapshot, project_path


def erase_player_from_canvas(rgb: np.ndarray, player_box_px: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """Inpaint player sprite box cleanly with surrounding road/grass so SDXL never hallucinates a ghost bench/knight behind the player!"""
    if player_box_px is None:
        return rgb
    px0, py0, px1, py1 = player_box_px
    H, W = rgb.shape[:2]
    cx = (px0 + px1) // 2
    cy = py0 + 44
    x0, x1 = max(0, cx - 18), min(W, cx + 18)
    y0, y1 = max(0, cy - 22), min(H, cy + 22)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return cv2.inpaint(rgb, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def make_recipe_d_inputs(
    canon_rgb: np.ndarray,
    theme: str,
    player_box_px: Optional[Tuple[int, int, int, int]] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crisp struct_rgb (player-erased, zero blur!) + high-contrast theme-tinted init_rgb."""
    clean_rgb = erase_player_from_canvas(canon_rgb, player_box_px)
    H, W = clean_rgb.shape[:2]
    hsv = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    road_mask = ((h >= 12) & (h <= 34) & (s >= 42) & (s <= 170) & (v >= 150)).astype(np.float32)
    grass_mask = ((h >= 48) & (h <= 96) & (s >= 60) & (v >= 95)).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    road_mask = cv2.morphologyEx(cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grass_mask = cv2.morphologyEx(cv2.morphologyEx(grass_mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    terrain_mask = np.clip(road_mask + grass_mask, 0.0, 1.0)
    bldg_mask = 1.0 - terrain_mask

    # Keep SHARP contrast & dark architectural edges inside buildings (only remove bright blue Mart hue!)
    gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None] / 255.0
    # Stretch contrast slightly inside buildings so walls/roofs stay super crisp!
    gray_c = np.clip((gray - 0.45) * 1.45 + 0.45, 0.05, 0.98)
    clean_f = clean_rgb.astype(np.float32)

    if theme == "medieval":
        # Rich medieval stone & warm oak roofs with crisp dark borders!
        bldg_tint = 0.25 * clean_f + 0.75 * (np.array([158.0, 146.0, 130.0], dtype=np.float32) * (0.25 + 1.15 * gray_c))
        road_tint = 0.40 * clean_f + 0.60 * np.array([170.0, 166.0, 156.0], dtype=np.float32)
        grass_tint = 0.78 * clean_f + 0.22 * np.array([58.0, 134.0, 68.0], dtype=np.float32)
    elif theme == "edo":
        bldg_tint = 0.25 * clean_f + 0.75 * (np.array([145.0, 128.0, 118.0], dtype=np.float32) * (0.20 + 1.15 * gray_c))
        road_tint = 0.50 * clean_f + 0.50 * np.array([196.0, 184.0, 158.0], dtype=np.float32)
        grass_tint = 0.75 * clean_f + 0.25 * np.array([72.0, 142.0, 84.0], dtype=np.float32)
    else:  # cyberpunk_arch
        bldg_tint = 0.20 * clean_f + 0.80 * (np.array([54.0, 72.0, 124.0], dtype=np.float32) * (0.20 + 1.25 * gray_c))
        road_tint = 0.22 * clean_f + 0.78 * np.array([34.0, 38.0, 68.0], dtype=np.float32)
        grass_tint = 0.28 * clean_f + 0.72 * np.array([20.0, 84.0, 102.0], dtype=np.float32)

    bm = cv2.GaussianBlur(bldg_mask, (5, 5), 0)[..., None]
    rm = cv2.GaussianBlur(road_mask, (5, 5), 0)[..., None]
    gm = np.clip(1.0 - bm - rm, 0.0, 1.0)
    init_rgb = np.clip(bm * bldg_tint + rm * road_tint + gm * grass_tint, 0, 255).astype(np.uint8)
    # CRISP struct_rgb (zero blur!)
    return clean_rgb, init_rgb


def main() -> None:
    out_dir = project_path("outputs/verify_semantic_arch")
    os.makedirs(out_dir, exist_ok=True)

    im_paper = np.array(Image.open(project_path("outputs/verify_4x_world/01_zeroshot_papertown.png")).convert("RGB"))
    strip_ct = np.array(Image.open(project_path("outputs/world_model_eval_4x/step_08000_strip_cotton_clean.png")).convert("RGB"))
    im_cotton = strip_ct[512:768, 384:768].copy()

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
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art medieval fantasy castle kingdom, "
            "grand grey stone castle keeps with crenellated battlements, tall corner turrets, red-tiled medieval tavern roofs, "
            "arched wooden castle gates, cobblestone town plaza, red royal banners, crisp dark pixel outlines, rich vivid detail",
            "modern house, blue convenience store, letter M sign, flat grey modern roof, ruins, rubble, blurry, muddy, washed out, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, knights, painterly, photorealistic",
        ),
        (
            "edo",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art ancient Japanese Edo castle town, "
            "ornate curved dark navy-slate pagoda roofs with golden roof ridges, traditional timber shoji houses, "
            "crimson wooden torii arches, blooming pink cherry blossom trees, stone garden path, crisp dark pixel outlines, vivid",
            "modern house, blue convenience store, letter M sign, western brick house, ruins, blurry, muddy, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic",
        ),
        (
            "cyberpunk_arch",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art futuristic sci-fi cyberpunk megacity, "
            "sleek dark steel sci-fi towers with bright glowing electric cyan and hot magenta neon signs and holographic rooftops, "
            "neon-lit cyber street walkways, glowing circuit park turf, crisp dark pixel outlines, high contrast",
            "wooden house, brown brick, medieval, green meadow grass, rural village, blurry, muddy, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic",
        ),
    ]

    paper_pbox = (168, 72, 216, 152)
    rows = []
    for scene_name, img, pbox in [("PaperTown", im_paper, paper_pbox), ("CottonTown", im_cotton, None)]:
        cols = [label_tile(img, f"{scene_name}: Canonical")]
        for theme_key, pos_p, neg_p in themes:
            struct_rgb, init_rgb = make_recipe_d_inputs(img, theme_key, player_box_px=pbox, seed=42)
            out = run_pnp_sdxl(
                pipe, struct_rgb, init_rgb, pos_p, neg_p,
                strength=0.84, pnp_frac=0.22, alpha_qk=0.52, alpha_feat=0.28,
                use_ortho_lora=True, lora_scale=0.40, num_steps=20, guidance_scale=9.0, seed=42,
            )
            out = composite_clean_player(out, img, pbox)
            cols.append(label_tile(out, f"Recipe D: {theme_key}"))
            print(f"[{scene_name} | {theme_key}] done!", flush=True)
        rows.append(np.concatenate(cols, axis=1))

    grid = np.concatenate(rows, axis=0)
    out_path = os.path.join(out_dir, "recipe_d_crisp_grid.png")
    Image.fromarray(grid).save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
