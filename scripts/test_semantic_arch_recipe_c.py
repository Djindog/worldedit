"""Refine & verify Recipe C (Sweet-Spot Semantic Architecture Redesign) with exact player protection & building-footprint preservation."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from PIL import Image, ImageDraw

from scripts.test_semantic_arch_teachers import label_tile, run_pnp_sdxl
from src.paths import pretrained_snapshot, project_path


def make_clean_arch_init(
    canon_rgb: np.ndarray,
    theme: str,
    player_box_px: Optional[Tuple[int, int, int, int]] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (struct_rgb, init_rgb) that:
      - Preserves EXACT walkable roads, grass yards, and building footprint silhouettes
      - Erases modern flat roofs / brick patterns / blue Mart M logo inside building footprints
      - Tints roads/grass/buildings into the target architectural theme palette
      - Protects the player sprite cleanly!
    """
    H, W = canon_rgb.shape[:2]
    hsv = cv2.cvtColor(canon_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Walkable sandy road & meadow grass in Tuxemon (pure image-space HSV, zero game engine!)
    road_mask = ((h >= 12) & (h <= 34) & (s >= 42) & (s <= 170) & (v >= 150)).astype(np.float32)
    grass_mask = ((h >= 48) & (h <= 96) & (s >= 60) & (v >= 95)).astype(np.float32)
    k3 = np.ones((3, 3), np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, k3)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grass_mask = cv2.morphologyEx(grass_mask, cv2.MORPH_OPEN, k3)
    grass_mask = cv2.morphologyEx(grass_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    # Exclude player sprite from building mask so player isn't turned into stone!
    if player_box_px is not None:
        px0, py0, px1, py1 = player_box_px
        road_mask[max(0, py0):min(H, py1), max(0, px0):min(W, px1)] = 1.0
        grass_mask[max(0, py0):min(H, py1), max(0, px0):min(W, px1)] = 0.0

    terrain_mask = np.clip(road_mask + grass_mask, 0.0, 1.0)
    bldg_mask = 1.0 - terrain_mask

    # Gently abstract building interiors (4x downsample keeps exact building box & walls, erases modern Mart logo & flat tiles!)
    bldg_abs = cv2.resize(
        cv2.resize(canon_rgb, (W // 4, H // 4), interpolation=cv2.INTER_AREA),
        (W, H),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32)
    # Preserve strong outer building silhouette contrast (luminance shading) so SDXL knows EVERY building's footprint!
    gray = cv2.cvtColor(bldg_abs.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None] / 255.0
    smooth_ter = cv2.bilateralFilter(canon_rgb, d=5, sigmaColor=32, sigmaSpace=5).astype(np.float32)

    if theme == "medieval":
        # Warm castle grey stone with preserved dark/light facade shading + warm terracotta/slate accents
        bldg_col = np.array([150.0, 140.0, 126.0], dtype=np.float32) * (0.55 + 0.85 * gray)
        bldg_tint = 0.30 * bldg_abs + 0.70 * bldg_col
        road_tint = 0.45 * smooth_ter + 0.55 * np.array([164.0, 158.0, 146.0], dtype=np.float32)
        grass_tint = 0.75 * smooth_ter + 0.25 * np.array([62.0, 138.0, 74.0], dtype=np.float32)
    elif theme == "edo":
        bldg_col = np.array([132.0, 118.0, 110.0], dtype=np.float32) * (0.50 + 0.90 * gray)
        bldg_tint = 0.30 * bldg_abs + 0.70 * bldg_col
        road_tint = 0.55 * smooth_ter + 0.45 * np.array([190.0, 178.0, 152.0], dtype=np.float32)
        grass_tint = 0.72 * smooth_ter + 0.28 * np.array([78.0, 146.0, 86.0], dtype=np.float32)
    else:  # cyberpunk_arch
        bldg_col = np.array([48.0, 62.0, 108.0], dtype=np.float32) * (0.45 + 1.05 * gray)
        bldg_tint = 0.25 * bldg_abs + 0.75 * bldg_col
        road_tint = 0.25 * smooth_ter + 0.75 * np.array([34.0, 38.0, 66.0], dtype=np.float32)
        grass_tint = 0.30 * smooth_ter + 0.70 * np.array([22.0, 80.0, 96.0], dtype=np.float32)

    bm = cv2.GaussianBlur(bldg_mask, (5, 5), 0)[..., None]
    rm = cv2.GaussianBlur(road_mask, (5, 5), 0)[..., None]
    gm = np.clip(1.0 - bm - rm, 0.0, 1.0)
    init_f = bm * bldg_tint + rm * road_tint + gm * grass_tint

    rng = np.random.default_rng(seed)
    noise = cv2.resize(rng.normal(0.0, 1.0, (H // 6, W // 6, 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    init_f = init_f + bm * noise * 11.0
    init_rgb = np.clip(init_f, 0, 255).astype(np.uint8)

    # Struct reference keeps exact road/building boundaries without modern logos!
    struct_rgb = np.clip(bm * bldg_abs + (1.0 - bm) * smooth_ter, 0, 255).astype(np.uint8)
    return struct_rgb, init_rgb


def composite_clean_player(out_rgb: np.ndarray, canon_rgb: np.ndarray, player_box_px: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """Keep the adventurer sprite crisp (extracting non-ground foreground pixels inside the centered player box)."""
    if player_box_px is None:
        return out_rgb
    px0, py0, px1, py1 = player_box_px
    H, W = canon_rgb.shape[:2]
    # Exact centered adventurer sprite (accounting for 24px transparent top padding in 32x64 display box)
    cx = (px0 + px1) // 2
    cy = py0 + 44
    rx, ry = 18, 22
    x0, x1 = max(0, cx - rx), min(W, cx + rx)
    y0, y1 = max(0, cy - ry), min(H, cy + ry)
    if x1 <= x0 or y1 <= y0:
        return out_rgb

    patch = canon_rgb[y0:y1, x0:x1]
    # Border pixels of the player patch represent local road/grass background
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(patch.astype(np.float32) - bg_med[None, None, :], axis=-1)
    fg = (dist > 28.0).astype(np.float32)
    # Keep largest connected component near patch center (pure adventurer sprite!)
    fg_u8 = (fg * 255).astype(np.uint8)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    best_fg = np.zeros_like(fg)
    ph, pw = fg.shape
    c_lbl = labels[ph // 2, pw // 2]
    if c_lbl > 0:
        best_fg = (labels == c_lbl).astype(np.float32)
    elif num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_fg = (labels == (1 + int(np.argmax(areas)))).astype(np.float32)

    alpha = cv2.GaussianBlur(best_fg, (3, 3), 0)[..., None]
    res = out_rgb.copy()
    res[y0:y1, x0:x1] = np.clip(alpha * patch.astype(np.float32) + (1.0 - alpha) * res[y0:y1, x0:x1].astype(np.float32), 0, 255).astype(np.uint8)
    return res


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
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art medieval fantasy kingdom, "
            "stone castle fortresses with crenellated battlements and stone corner turrets, arched oak gates, "
            "cobblestone road, red medieval banners, torches, flat 2D overhead game tileset, crisp pixel art",
            "modern house, blue convenience store, letter M sign, flat grey roof, pond, lake, water, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
        (
            "edo",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art ancient Japanese Edo castle town, "
            "curved dark slate pagoda tile roofs with gold ridges, traditional wooden shoji inns, "
            "pink cherry blossom trees, wooden torii lanterns, pale stone path, flat 2D overhead RPG tileset",
            "modern house, blue convenience store, letter M sign, western brick house, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
        (
            "cyberpunk_arch",
            "tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art futuristic sci-fi cyberpunk megacity, "
            "dark metallic skyscraper buildings with glowing cyan and magenta neon roofs and holographic signs, "
            "dark cybernetic street walkways, glowing neon circuit turf, flat 2D overhead RPG tileset",
            "wooden house, brown brick, medieval, green grass, rural village, "
            "isometric 45 degree, 3d perspective, diagonal walls, blurry, painterly, photorealistic",
        ),
    ]

    # Player box for Paper Town t=0: vx=22, vy=10 -> px0=168, py0=72, px1=216, py1=152
    paper_pbox = (168, 72, 216, 152)
    cotton_pbox = None

    rows = []
    for scene_name, img, pbox in [("PaperTown", im_paper, paper_pbox), ("CottonTown", im_cotton, cotton_pbox)]:
        cols = [label_tile(img, f"{scene_name}: Canonical")]
        for theme_key, pos_p, neg_p in themes:
            struct_rgb, init_rgb = make_clean_arch_init(img, theme_key, player_box_px=pbox, seed=42)
            out = run_pnp_sdxl(
                pipe, struct_rgb, init_rgb, pos_p, neg_p,
                strength=0.85, pnp_frac=0.28, alpha_qk=0.55, alpha_feat=0.32,
                use_ortho_lora=True, lora_scale=0.56, num_steps=20, seed=42,
            )
            out = composite_clean_player(out, img, pbox)
            cols.append(label_tile(out, f"Recipe C: {theme_key}"))
            print(f"[{scene_name} | {theme_key}] done!", flush=True)
        rows.append(np.concatenate(cols, axis=1))

    grid = np.concatenate(rows, axis=0)
    out_path = os.path.join(out_dir, "recipe_c_sweetspot_grid.png")
    Image.fromarray(grid).save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
