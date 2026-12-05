"""Visual verification for Phase 2 v3 (Orthogonal Tuxemon LoRA + 1024x1024 RePaint Harmonization).

Tests 5 diverse edits directly inside WorldEditEngine (zero real game frames):
1. Selected shop -> futuristic science laboratory (checks strict 0-deg flat orthogonal view!)
2. Selected shop -> medieval stone fortress
3. Small flower (box) -> pumpkin
4. Small prop near road (box) -> red sports car
5. Mart (box) -> futuristic laboratory
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.world_engine import WorldEditEngine

from src.paths import project_path


def main() -> None:
    out_dir = project_path('outputs/verify_phase2_v3')
    os.makedirs(out_dir, exist_ok=True)

    lora_path = os.environ.get("ORTHO_LORA_PATH", project_path('checkpoints/sdxl_ortho_lora'))
    lora_scale = float(os.environ.get("ORTHO_LORA_SCALE", "0.75"))
    print(f"Testing Phase 2 v3 with LoRA={lora_path} scale={lora_scale}")

    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.editor.ortho_lora_path = lora_path
    engine.editor.ortho_lora_scale = lora_scale
    engine.warmup()

    cases = [
        ("01_house_to_lab", "Turn the house on the right into a futuristic science laboratory", (223, 160, 381, 253), 42),
        ("02_house_to_fortress", "Turn the house on the right into a medieval stone fortress", (223, 160, 381, 253), 43),
        ("03_grass_to_pumpkin", "orange pumpkin", (236, 48, 280, 90), 44),
        ("04_road_to_red_car", "red sports car", (110, 148, 174, 200), 45),
        ("05_mart_to_cyber_lab", "futuristic science laboratory", (226, 114, 378, 244), 46),
    ]

    rows = []
    for tag, prompt, box, seed in cases:
        engine.reset(seed=42, use_memory=True)
        if tag in ("01_house_to_lab", "02_house_to_fortress"):
            for a in [1] * 6 + [4] * 6:
                engine.step(a)
        before = engine.current_canon_rgb.copy()
        res = engine.edit_region(prompt=prompt, seed=seed, box_px=box)
        after = res["frame"].copy()
        bx0, by0, bx1, by1 = res["box_px"]

        # Draw box on a copy of before for clarity
        before_vis = before.copy()
        cv2.rectangle(before_vis, (bx0, by0), (bx1, by1), (255, 220, 40), 2)

        # 2x zoom crop centered on edited object (pad to 128x128 -> resize to 256x256)
        H, W = after.shape[:2]
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        zside = max(96, min(220, int(max(bx1 - bx0, by1 - by0) * 1.6)))
        zx0 = max(0, min(W - zside, cx - zside // 2))
        zy0 = max(0, min(H - zside, cy - zside // 2))
        zoom = cv2.resize(after[zy0 : zy0 + zside, zx0 : zx0 + zside], (256, 256), interpolation=cv2.INTER_NEAREST)

        # Save individual after image
        Image.fromarray(after).save(os.path.join(out_dir, f"{tag}.png"))

        # Assemble row: before (384x256) | after (384x256) | zoom (256x256)
        row_img = Image.new("RGB", (384 + 384 + 256 + 16, 256 + 26), (18, 20, 26))
        draw = ImageDraw.Draw(row_img)
        draw.text((8, 5), f"{tag} | {prompt} | loc={res['loc_method']} | {res['total_sec']}s", fill=(235, 238, 245))
        row_img.paste(Image.fromarray(before_vis), (4, 24))
        row_img.paste(Image.fromarray(after), (392, 24))
        row_img.paste(Image.fromarray(zoom), (780, 24))
        rows.append(row_img)
        print(f"  [{tag}] loc={res['loc_method']} box={res['box_px']} sec={res['total_sec']}s", flush=True)

    grid_h = sum(r.height + 6 for r in rows) + 6
    grid = Image.new("RGB", (rows[0].width, grid_h), (12, 14, 18))
    y = 6
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 6
    grid_path = os.path.join(out_dir, "phase2_v3_grid.png")
    grid.save(grid_path)
    print(f"Saved Phase 2 v3 visual grid to {grid_path}")


if __name__ == "__main__":
    main()
