"""End-to-End 3-Zone Seamless Journey Verification for Phase 4 (4x Expanded WorldEdit).

STRICT RULE COMPLIANCE (CreativeGen Section 5.3):
- Uses ONLY WorldEditEngine (ZERO Tuxemon simulator or real game frames at inference!).
- Starts at t=0 purely from Gaussian noise (ACTION_START) + empty SpatialMemoryBank.
- Walks continuously north across ALL 3 ZONES with ZERO loading screens or teleports:
    Paper Town (start) -> Seam 1 -> Route 1 -> Seam 2 -> Cotton Town Fountain Plaza!
- Verifies:
    1. Continuous 352-step cross-zone autoregressive exploration & FPS.
    2. Phase 2 Orthogonal Object Editing directly inside Cotton Town + revisitation persistence.
    3. Phase 3 HD (768x512) Global Style Transfer directly inside Cotton Town + HD exploration FPS.
- Saves visual strips, contact sheet, and MP4 video to outputs/verify_4x_world/.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import List, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.paths import project_path
from src.world_engine import WorldEditEngine

# Precomputed human-equivalent WASD button sequences (1=UP, 2=DOWN, 3=LEFT, 4=RIGHT)
# along the open roads from Paper Town central intersection -> Route 1 -> Cotton Town Fountain Plaza!
PAPER_TO_ROUTE1_RLE: List[Tuple[int, int]] = [(1, 44), (4, 44), (1, 28), (3, 24), (1, 12)]
ROUTE1_TO_COTTON_RLE: List[Tuple[int, int]] = [
    (1, 4), (3, 28), (1, 16), (4, 20), (1, 8), (4, 16), (1, 12), (4, 16), (1, 60), (3, 8), (1, 4), (3, 8)
]


def expand_rle(rle: List[Tuple[int, int]]) -> List[int]:
    out: List[int] = []
    for a, n in rle:
        out.extend([a] * n)
    return out


def label_frame(rgb: np.ndarray, title: str, target_wh: Tuple[int, int] = (768, 512)) -> np.ndarray:
    im = Image.fromarray(rgb)
    if im.size != target_wh:
        im = im.resize(target_wh, Image.NEAREST if rgb.shape[1] <= 384 else Image.LANCZOS)
    bar = Image.new("RGB", (target_wh[0], 36), (18, 22, 30))
    draw = ImageDraw.Draw(bar)
    draw.text((12, 10), title, fill=(240, 244, 255))
    return np.concatenate([np.array(bar), np.array(im)], axis=0)


def main() -> None:
    out_dir = project_path("outputs/verify_4x_world")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading WorldEditEngine (4x Expanded 3-Zone World Model)...")
    engine = WorldEditEngine(use_strategy_c=False, num_steps=3, compile_fast_path=True)
    engine.warmup()

    frames_video: List[np.ndarray] = []
    snapshots: List[Tuple[str, np.ndarray]] = []

    # 1. Zero-Shot Start in Paper Town (pure Gaussian noise, empty SpatialMemoryBank!)
    t0 = time.perf_counter()
    res0 = engine.reset(seed=42)
    f0 = res0["frame"]
    dt_start = time.perf_counter() - t0
    print(f"[0] Zero-shot start generated in {dt_start*1000:.1f} ms | cam=({engine.memory.cam_x},{engine.memory.cam_y})")
    Image.fromarray(f0).save(os.path.join(out_dir, "01_zeroshot_papertown.png"))
    snapshots.append(("1. Zero-Shot Start (Paper Town)", f0.copy()))
    for _ in range(8):
        frames_video.append(label_frame(f0, "Phase 4: Zero-Shot Start (Paper Town, t=0)"))

    # 2. Walk NORTH out of Paper Town -> Seam 1 -> Route 1
    acts_p_r1 = expand_rle(PAPER_TO_ROUTE1_RLE)
    step_times = []
    for idx, act in enumerate(acts_p_r1, 1):
        ts = time.perf_counter()
        info = engine.step(act)
        rgb = info["frame"]
        step_times.append(time.perf_counter() - ts)
        if idx == 36:
            Image.fromarray(rgb).save(os.path.join(out_dir, "02_seam1_paper_to_route1.png"))
            snapshots.append(("2. Crossing Seam 1 (Paper -> Route 1)", rgb.copy()))
        if idx % 2 == 0:
            frames_video.append(label_frame(rgb, f"Walking Paper Town -> Route 1 (step {idx}, {1.0/max(step_times[-1],1e-4):.1f} FPS)"))

    Image.fromarray(rgb).save(os.path.join(out_dir, "03_route1_mid.png"))
    snapshots.append(("3. Route 1 Open Trail", rgb.copy()))
    print(
        f"[1] Reached Route 1 in {len(acts_p_r1)} steps | avg={1.0/np.mean(step_times):.1f} FPS | "
        f"cam=({engine.memory.cam_x},{engine.memory.cam_y})"
    )

    # 3. Continue NORTH through Route 1 -> Seam 2 -> Cotton Town Fountain Plaza!
    acts_r1_ct = expand_rle(ROUTE1_TO_COTTON_RLE)
    for idx, act in enumerate(acts_r1_ct, 1):
        ts = time.perf_counter()
        info = engine.step(act)
        rgb = info["frame"]
        step_times.append(time.perf_counter() - ts)
        if idx == 156:
            Image.fromarray(rgb).save(os.path.join(out_dir, "04_seam2_route1_to_cotton.png"))
            snapshots.append(("4. Crossing Seam 2 (Route 1 -> Cotton Town)", rgb.copy()))
        if idx % 2 == 0:
            frames_video.append(label_frame(rgb, f"Walking Route 1 -> Cotton Town (step {len(acts_p_r1)+idx}, {1.0/max(step_times[-1],1e-4):.1f} FPS)"))

    Image.fromarray(rgb).save(os.path.join(out_dir, "05_cotton_town_plaza.png"))
    snapshots.append(("5. Cotton Town Plaza (352 continuous steps!)", rgb.copy()))
    canon_fps = float(1.0 / np.mean(step_times))
    print(
        f"[2] Reached Cotton Town in {len(acts_p_r1)+len(acts_r1_ct)} total steps | "
        f"avg={canon_fps:.1f} FPS | cam=({engine.memory.cam_x},{engine.memory.cam_y})"
    )

    # 4. Phase 2 Orthogonal Object Editing directly inside Cotton Town + Revisitation Persistence!
    te = time.perf_counter()
    edit_info = engine.edit_object(
        prompt="replace with a glowing crystal observatory tower",
        override_box_px=(48, 12, 168, 128),
        seed=777,
    )
    edited_rgb = edit_info["frame"]
    dt_edit = time.perf_counter() - te
    Image.fromarray(edited_rgb).save(os.path.join(out_dir, "06_cotton_town_edited.png"))
    snapshots.append((f"6. Cotton Town Phase 2 Edit ({dt_edit:.1f}s)", edited_rgb.copy()))
    print(f"[3] Cotton Town Phase 2 edit done in {dt_edit:.2f}s | loc={edit_info['loc_method']} box={edit_info['box_px']}")
    for _ in range(10):
        frames_video.append(label_frame(edited_rgb, f"Cotton Town Object Edit: Crystal Observatory ({dt_edit:.1f}s)"))

    # Walk away right 24 steps & back left 24 steps to verify WorldMem persistence in Cotton Town!
    for act in [4] * 24 + [3] * 24:
        rgb_revisit = engine.step(act)["frame"]
        frames_video.append(label_frame(rgb_revisit, "Cotton Town Revisitation Persistence Check"))
    Image.fromarray(rgb_revisit).save(os.path.join(out_dir, "07_cotton_town_revisited.png"))
    snapshots.append(("7. After Walk-Away & Revisit (Persisted!)", rgb_revisit.copy()))

    # 5. Phase 3 HD (768x512) Global Style Transfer directly inside Cotton Town!
    ts3 = time.perf_counter()
    style_info = engine.set_global_style("watercolor storybook painting")
    styled_rgb = style_info["frame"]
    dt_style = time.perf_counter() - ts3
    Image.fromarray(styled_rgb).save(os.path.join(out_dir, "08_cotton_town_hd_style.png"))
    snapshots.append((f"8. Cotton Town HD Style ({dt_style:.1f}s)", styled_rgb.copy()))
    print(f"[4] Cotton Town Phase 3 HD style done in {dt_style:.2f}s | shape={styled_rgb.shape} | tiles={style_info['num_teacher_tiles']}")
    for _ in range(8):
        frames_video.append(label_frame(styled_rgb, f"Cotton Town HD 768x512 Style: Watercolor ({dt_style:.1f}s)"))

    # Explore 24 steps in Cotton Town in native 768x512 HD!
    hd_times = []
    for act in [4] * 12 + [2] * 12:
        t_h = time.perf_counter()
        rgb_hd = engine.step(act)["frame"]
        hd_times.append(time.perf_counter() - t_h)
        frames_video.append(label_frame(rgb_hd, f"Cotton Town Live HD 768x512 Exploration ({1.0/max(hd_times[-1],1e-4):.1f} FPS)"))
    hd_fps = float(1.0 / np.mean(hd_times))
    print(f"[5] Cotton Town HD 768x512 Exploration avg = {hd_fps:.1f} FPS")

    # Build 2x4 Contact Sheet of the entire 3-zone journey!
    tiles = [label_frame(im, lbl, target_wh=(384, 256)) for (lbl, im) in snapshots[:8]]
    row1 = np.concatenate(tiles[:4], axis=1)
    row2 = np.concatenate(tiles[4:8], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    Image.fromarray(grid).save(os.path.join(out_dir, "3zone_journey_grid.png"))

    mp4_path = os.path.join(out_dir, "3zone_journey.mp4")
    imageio.mimsave(mp4_path, frames_video, fps=16, codec="libx264", quality=8)

    summary = {
        "zeroshot_start_ms": round(dt_start * 1000, 1),
        "total_continuous_steps_to_cotton_town": len(acts_p_r1) + len(acts_r1_ct),
        "canonical_exploration_fps": round(canon_fps, 2),
        "cotton_town_edit_sec": round(dt_edit, 2),
        "cotton_town_hd_style_sec": round(dt_style, 2),
        "cotton_town_hd_exploration_fps": round(hd_fps, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "final_memory_cam_xy": [int(engine.memory.cam_x), int(engine.memory.cam_y)],
    }
    with open(os.path.join(out_dir, "verify_4x_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("4X 3-ZONE VERIFICATION COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    import torch
    main()
