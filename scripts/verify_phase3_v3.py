"""Visual verification for Phase 3 v3 (Framework A: Structure-Aligned 1152x768 SDXL + VGG16 Perceptual/Gram Base SD2 VAE Decoder).

Evaluates 4 diverse global styles on a live session with an edited fortress:
1. Clay diorama miniature
2. Watercolor painting
3. Cyberpunk neon night
4. Hand-drawn medieval fantasy

For each style, saves:
  [Canonical | SDXL Teacher Tile 0 | Adapted SD2 VAE Decoder (t=0, 21+ FPS) | Adapted Decoder (Far 20 steps right, unseen terrain!)]
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.world_engine import WorldEditEngine

from src.paths import project_path


def main() -> None:
    out_dir = project_path('outputs/verify_phase3_v3')
    os.makedirs(out_dir, exist_ok=True)

    strength = float(os.environ.get("P3_STRENGTH", "0.60"))
    adapt_steps = int(os.environ.get("P3_STEPS", "260"))
    adapt_lr = float(os.environ.get("P3_LR", "2e-4"))
    print(f"Testing Phase 3 v3: strength={strength}, adapt_steps={adapt_steps}, lr={adapt_lr}")

    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()

    # Build a rich session with a Phase 2 edited fortress so we also verify Phase 2+3 composition!
    engine.reset(seed=42, use_memory=True)
    ed = engine.edit_region("Turn the house on the right into a medieval stone fortress", box_px=(226, 114, 378, 244), seed=43)
    print(f"Phase 2 fortress edit done in {ed['total_sec']}s", flush=True)
    canon_t0 = engine.current_canon_rgb.copy()

    styles = [
        ("clay", "handcrafted stop-motion clay diorama miniature, soft tactile plasticine textures, studio tilt-shift lighting"),
        ("watercolor", "delicate hand-painted watercolor illustration on textured ivory paper, crisp ink contours and luminous pigment washes"),
        ("cyberpunk", "vibrant cyberpunk neon city at night, glowing cyan and magenta signs, dark rain-slicked roads, sharp futuristic architecture"),
        ("fantasy", "hand-drawn Studio Ghibli medieval fantasy storybook illustration, crisp pen ink lines, rich warm painterly sunlight"),
    ]

    rows = []
    for tag, prompt in styles:
        # Reset camera position back to start? We walk right 20 steps then left 20 steps per style!
        t_sw = time.perf_counter()
        info = engine.restyler.activate_style(
            style_prompt=prompt,
            current_latent=engine.hist[0],
            current_canon_rgb=engine._decode_canonical(engine.hist[0]),
            memory_bank=engine.memory,
            decode_canon_fn=engine._decode_canonical,
            lookahead_fn=engine._generate_self_lookahead_views,
            seed=42,
            strength=strength,
            adapt_steps=adapt_steps,
            adapt_lr=adapt_lr,
            force_rebuild=True,
        )
        engine._activate_active_style_decoder()
        dec_t0 = engine._decode_active(engine.hist[0])
        teacher0 = engine.restyler.last_teacher_tile0.copy()

        # Walk 20 steps right & measure live FPS in style mode!
        t_walk = time.perf_counter()
        for _ in range(20):
            st = engine.step(4)
        torch.cuda.synchronize()
        fps = 20.0 / max(1e-6, time.perf_counter() - t_walk)
        dec_far = st["frame"].copy()

        # Walk back 20 steps left to return to start for next style
        for _ in range(20):
            engine.step(3)

        # Save row: Canonical | Teacher0 | Adapted t=0 | Adapted Far 20 steps right
        row = Image.new("RGB", (384 * 4 + 20, 256 + 28), (18, 20, 26))
        draw = ImageDraw.Draw(row)
        draw.text(
            (8, 6),
            f"[{tag.upper()}] switch={info['switch_sec']}s | live={fps:.1f} FPS | tiles={info['num_teacher_tiles']} | Canonical -> SDXL Teacher -> Adapted Decoder (t=0) -> Far 20 Steps Right",
            fill=(235, 240, 248),
        )
        row.paste(Image.fromarray(canon_t0), (4, 24))
        row.paste(Image.fromarray(teacher0), (392, 24))
        row.paste(Image.fromarray(dec_t0), (780, 24))
        row.paste(Image.fromarray(dec_far), (1168, 24))
        row.save(os.path.join(out_dir, f"style_{tag}.png"))
        rows.append(row)
        print(f"  [{tag}] switch={info['switch_sec']}s | live={fps:.1f} FPS | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    grid_h = sum(r.height + 6 for r in rows) + 6
    grid = Image.new("RGB", (rows[0].width, grid_h), (12, 14, 18))
    y = 6
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 6
    grid_path = os.path.join(out_dir, "phase3_v3_grid.png")
    grid.save(grid_path)
    print(f"Saved Phase 3 v3 visual grid to {grid_path}")


if __name__ == "__main__":
    main()
