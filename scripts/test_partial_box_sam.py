"""Compare partial user selections, Fast Region Edit footprints and rendered results."""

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

        result = engine.edit_region(prompt, ubox, seed=seed)
        after = result["frame"]

        # Panel 1: Before + Yellow User Box
        p1 = before.copy()
        cv2.rectangle(p1, (ubox[0], ubox[1]), (ubox[2], ubox[3]), (255, 220, 40), 2)

        # Panel 2: cyan edit footprint with its green bounds and the yellow user box.
        p2 = before.copy().astype(np.float32)
        mk = result["footprint_px"]
        p2[mk] = p2[mk] * 0.45 + np.array([40, 220, 255], dtype=np.float32) * 0.55
        p2 = p2.clip(0, 255).astype(np.uint8)
        ys, xs = np.nonzero(mk)
        bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        ex0, ey0, ex1, ey1 = bounds
        cv2.rectangle(p2, (ex0, ey0), (ex1, ey1), (80, 255, 120), 1)
        cv2.rectangle(p2, (ubox[0], ubox[1]), (ubox[2], ubox[3]), (255, 220, 40), 2)

        row = Image.new("RGB", (384 * 3 + 16, 256 + 26), (18, 20, 26))
        draw = ImageDraw.Draw(row)
        draw.text(
            (8, 5),
            f"{tag} | user_box={ubox} -> footprint={bounds} | {result['loc_method']} | {result['total_sec']}s",
            fill=(235, 240, 248),
        )
        row.paste(Image.fromarray(p1), (4, 24))
        row.paste(Image.fromarray(p2), (392, 24))
        row.paste(Image.fromarray(after), (780, 24))
        rows.append(row)
        print(f"  [{tag}] user={ubox} -> footprint={bounds} ({result['loc_method']}, {result['total_sec']}s)", flush=True)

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
