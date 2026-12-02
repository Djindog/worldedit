"""Visual verification for Phase 3 v5 HD (768x512): PnP Structure-Locked SDXL + HD Style-Adapted Base SD2 VAE Decoder.

Evaluates 4 diverse styles at native 768x512 HD on a live session with an edited medieval fortress:
  [Canon (2x nearest) | PnP-SDXL HD Teacher | HD Style Decoder (t=0, ~20 FPS) | HD Style Decoder (20 steps right along main road)]
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.world_engine import WorldEditEngine

from src.paths import project_path


def main() -> None:
    out_dir = project_path('outputs/verify_phase3_hd')
    os.makedirs(out_dir, exist_ok=True)

    strength = float(os.environ.get("P3_STRENGTH", "0.74"))
    adapt_steps = int(os.environ.get("P3_STEPS", "200"))
    adapt_lr = float(os.environ.get("P3_LR", "2.4e-4"))
    print(f"Testing Phase 3 v5 HD (768x512): strength={strength}, adapt_steps={adapt_steps}, lr={adapt_lr}")

    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()

    # Walk cleanly onto main horizontal road so both fortress AND far-east exploration are clean!
    engine.reset(seed=42, use_memory=True)
    for a in [1] * 6 + [4] * 6:
        engine.step(a)
    ed = engine.edit_object("Turn the house on the right into a medieval stone fortress", seed=42)
    print(f"Phase 2 fortress edit done in {ed['total_sec']}s", flush=True)
    canon_t0 = engine.current_canon_rgb.copy()
    canon_t0_hd = cv2.resize(canon_t0, (768, 512), interpolation=cv2.INTER_NEAREST)

    styles = [
        ("clay", "handcrafted Nintendo Link's Awakening 3d clay diorama miniature village, sculpted polymer clay textures, warm tilt-shift studio lighting"),
        ("watercolor", "Studio Ghibli hand-painted watercolor illustration on textured cold-press cotton paper, delicate ink linework and luminous pigment washes"),
        ("cyberpunk", "vibrant futuristic neon cyberpunk city at night, glowing cyan and magenta rooftop signs, rain-slicked dark asphalt roads"),
        ("fantasy", "hand-drawn Studio Ghibli medieval fantasy RPG town storybook illustration, ornate stone architecture, golden sunlight and rich gouache"),
    ]

    for tag, prompt in styles:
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
        dec_t0_hd = engine._decode_active(engine.hist[0])
        teacher0_hd = engine.restyler.last_teacher_tile0.copy()

        # Walk 20 steps right along main horizontal road & measure live HD FPS!
        t_walk = time.perf_counter()
        for _ in range(20):
            st = engine.step(4)
        torch.cuda.synchronize()
        fps = 20.0 / max(1e-6, time.perf_counter() - t_walk)
        dec_far_hd = st["frame"].copy()

        # Walk back 20 steps left to return to start for next style
        for _ in range(20):
            engine.step(3)

        # Save 2x2 full native 768x512 HD quad (1536x1024 total -> crystal clear pixel inspection!)
        quad = Image.new("RGB", (768 * 2 + 12, 512 * 2 + 60), (14, 16, 22))
        draw = ImageDraw.Draw(quad)
        draw.text((8, 6), f"[{tag.upper()} HD 768x512] switch={info['switch_sec']}s | live={fps:.1f} FPS | tiles={info['num_teacher_tiles']} | Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB", fill=(235, 240, 248))
        draw.text((8, 22), "Top-Left: Canonical (2x) | Top-Right: PnP-SDXL HD Teacher", fill=(150, 200, 255))
        draw.text((8, 512 + 34), "Bottom-Left: HD Adapted SD2 VAE Decoder (t=0, ~20 FPS) | Bottom-Right: Far 20 Steps Right (Unseen Terrain!)", fill=(150, 255, 180))
        quad.paste(Image.fromarray(canon_t0_hd), (4, 38))
        quad.paste(Image.fromarray(teacher0_hd), (776, 38))
        quad.paste(Image.fromarray(dec_t0_hd), (4, 512 + 52))
        quad.paste(Image.fromarray(dec_far_hd), (776, 512 + 52))

        out_p = os.path.join(out_dir, f"hd_{tag}.png")
        quad.save(out_p)
        print(f"  [{tag}] out={dec_t0_hd.shape} switch={info['switch_sec']}s | live={fps:.1f} FPS | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
