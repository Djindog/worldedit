"""Visual verification of Semantic Object-Aware Partial-Box SAM Expansion.

Tests the exact user feedback case:
  1. Small partial box covering ONLY the inner center of a pine tree -> "giant red spotted mushroom"
     (must expand to replace the ENTIRE pine tree with ZERO leftover tree branches behind the mushroom!)
  2. Half-size partial box inside the Blue Mart -> "futuristic science laboratory"
  3. Half-size partial box inside the upper wooden house -> "medieval stone fortress"
  4. Box on empty dirt road -> "red sports car" (must NOT expand onto road!)
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.world_engine import WorldEditEngine

from src.paths import project_path


def main() -> None:
    out_dir = project_path('outputs/verify_partial_box')
    os.makedirs(out_dir, exist_ok=True)

    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()

    # Case 1: Pine tree forest scene (walk [UP]*6 + [RIGHT]*54 -> crisp pine trees on bottom-right!)
    cases = [
        ("01_partial_tree_to_mushroom", [1]*6 + [4]*54, (242, 168, 272, 198), "giant red spotted mushroom", 42),
        ("02_partial_mart_to_lab", [1]*6 + [4]*6, (268, 162, 336, 214), "futuristic science laboratory", 43),
        ("03_partial_house_to_fortress", [1]*6 + [4]*6, (230, 12, 300, 48), "medieval stone fortress", 44),
        ("04_empty_road_to_red_car", [], (110, 148, 174, 200), "red sports car", 45),
    ]

    rows = []
    for tag, actions, ubox, prompt, seed in cases:
        engine.reset(seed=42, use_memory=True)
        for a in actions:
            engine.step(a)
        before = engine.current_canon_rgb.copy()

        # Run full edit_object (with mask inspect)
        py0, px0, py1, px1 = engine.memory._player_box_in_viewport(pad=1)
        p_box = (px0 * 8, py0 * 8, px1 * 8, py1 * 8)
        raw_res = engine.editor.edit_object(before, prompt, player_box_px=p_box, override_box_px=ubox, seed=seed)
        # Also run through SD2 VAE encode->decode so we inspect the EXACT live engine output!
        z_ed = engine._encode_rgb(raw_res["edited_rgb"])
        m4 = raw_res["mask_lat"].to(engine.device)[None, None].to(engine.dtype)
        z_m = z_ed * m4 + engine.hist[0] * (1.0 - m4)
        after = engine._decode_canonical(z_m)

        # Panel 1: Before + Yellow User Box
        p1 = before.copy()
        cv2.rectangle(p1, (ubox[0], ubox[1]), (ubox[2], ubox[3]), (255, 220, 40), 2)

        # Panel 2: Expanded SAM Mask Overlay (Cyan) + Yellow User Box + Green Expanded Box
        p2 = before.copy().astype(np.float32)
        mk = raw_res["mask_px"]
        p2[mk] = p2[mk] * 0.45 + np.array([40, 220, 255], dtype=np.float32) * 0.55
        p2 = p2.clip(0, 255).astype(np.uint8)
        ex0, ey0, ex1, ey1 = raw_res["box_px"]
        cv2.rectangle(p2, (ex0, ey0), (ex1, ey1), (80, 255, 120), 1)
        cv2.rectangle(p2, (ubox[0], ubox[1]), (ubox[2], ubox[3]), (255, 220, 40), 2)

        row = Image.new("RGB", (384 * 3 + 16, 256 + 26), (18, 20, 26))
        draw = ImageDraw.Draw(row)
        draw.text(
            (8, 5),
            f"{tag} | user_box={ubox} -> expanded={raw_res['box_px']} | {raw_res['loc_method']} | {raw_res['total_sec']}s",
            fill=(235, 240, 248),
        )
        row.paste(Image.fromarray(p1), (4, 24))
        row.paste(Image.fromarray(p2), (392, 24))
        row.paste(Image.fromarray(after), (780, 24))
        rows.append(row)
        print(f"  [{tag}] user={ubox} -> expanded={raw_res['box_px']} ({raw_res['loc_method']}, {raw_res['total_sec']}s)", flush=True)

    grid = Image.new("RGB", (rows[0].width, sum(r.height + 6 for r in rows) + 6), (12, 14, 18))
    y = 6
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 6
    out_p = os.path.join(out_dir, "partial_box_sam_grid.png")
    grid.save(out_p)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
