"""Evaluate Option 2: Open-Vocabulary Test-Time Generative World-Model LoRA (Frozen SDXL Prior -> Latent LoRA + HD Decoder).

Evaluates 4 Open-Vocabulary prompts (first 3 NEVER seen in any training set + 1 medieval reference):
  1. egypt_desert
  2. winter_alpine
  3. atlantis_coral
  4. medieval_castle

For each prompt:
  - Starts at t=0 purely from Gaussian noise (`seed=42`, ZERO real game frames!).
  - Builds 384x512 self-imagined panorama -> generates 1024x768 Frozen SDXL Prior panorama ->
    distills Rank-16 Rectified Flow World Model LoRA + Paired HD 768x512 VAE Decoder.
  - Executes 24-step revisit loop (`RIGHT 12` -> `LEFT 12`) + 16-step unseen north walk (`UP 16`)
    with CUDA Graph replay (~20 FPS!).
  - Computes setup/switch latency, walk FPS, revisit PSNR, warped background temporal consistency,
    and peak VRAM. Saves `opt2_summary_grid.png` and `option2_metrics.json`.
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
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.open_vocab_arch import OpenVocabArchDistiller
from src.paths import project_path
from src.world_engine import WorldEditEngine

BENCHMARK_PROMPTS: List[Tuple[str, str]] = [
    (
        "egypt_desert",
        "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, sandy plazas, "
        "and sunlit turquoise oasis, rich painterly top-down RPG game art, crisp architectural details",
    ),
    (
        "winter_alpine",
        "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, "
        "warm glowing lantern windows, and icy cobblestone paths, rich painterly top-down RPG game art, crisp details",
    ),
    (
        "atlantis_coral",
        "underwater Atlantis coral palace city with pearlescent sea-shell domes, glowing bioluminescent kelp gardens, "
        "and sunken marble walkways, rich painterly top-down RPG game art, luminous details",
    ),
    (
        "medieval_castle",
        "medieval European Gothic stone castle kingdom with grey stone turrets, battlements, arched timber gates, "
        "banners, and cobblestone plaza, rich painterly top-down RPG game art, crisp architectural details",
    ),
]


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-8:
        return 50.0
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def warped_overlap_psnr(
    f_prev: np.ndarray,
    f_cur: np.ndarray,
    dcx: int,
    dcy: int,
    pvx: int,
    pvy: int,
) -> float:
    """Measure temporal consistency of static world geometry over overlapping region excluding player sprite."""
    H, W = f_cur.shape[:2]
    scale = W // 384  # 1 for 384x256, 2 for 768x512
    sx = dcx * 8 * scale
    sy = dcy * 8 * scale

    # Intersection coordinates in f_cur frame: p_cur = p_prev - (sx, sy)
    x0_c = max(0, -sx)
    y0_c = max(0, -sy)
    x1_c = min(W, W - sx)
    y1_c = min(H, H - sy)
    if x1_c - x0_c < 32 or y1_c - y0_c < 32:
        return 0.0

    sub_cur = f_cur[y0_c:y1_c, x0_c:x1_c].astype(np.float32)
    sub_prev = f_prev[y0_c + sy : y1_c + sy, x0_c + sx : x1_c + sx].astype(np.float32)

    # Mask out player sprite (+padding) in local coords
    mask = np.ones((H, W), dtype=bool)
    py_a = max(0, (pvy - 1) * 8 * scale)
    py_b = min(H, (pvy + 9) * 8 * scale)
    px_a = max(0, (pvx - 1) * 8 * scale)
    px_b = min(W, (pvx + 5) * 8 * scale)
    mask[py_a:py_b, px_a:px_b] = False
    m_sub = mask[y0_c:y1_c, x0_c:x1_c]

    if m_sub.sum() < 100:
        return 0.0
    diff2 = np.mean((sub_cur[m_sub] - sub_prev[m_sub]) ** 2)
    if diff2 < 1e-8:
        return 50.0
    return float(20.0 * np.log10(255.0 / np.sqrt(diff2)))


def label_tile(rgb: np.ndarray, title: str, target_wh: Tuple[int, int] = (384, 256)) -> np.ndarray:
    im = Image.fromarray(rgb)
    if im.size != target_wh:
        im = im.resize(target_wh, Image.LANCZOS if rgb.shape[1] >= target_wh[0] else Image.NEAREST)
    bar = Image.new("RGB", (target_wh[0], 28), (18, 22, 30))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 7), title, fill=(240, 245, 255))
    return np.concatenate([np.array(bar), np.array(im)], axis=0)


def main() -> None:
    out_dir = project_path("outputs/open_vocab_eval")
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    print("Loading WorldEditEngine + SDXL pipeline for Option 2 evaluation...")
    engine = WorldEditEngine(use_strategy_c=False, num_steps=3, compile_fast_path=True, memory_mode="soft_worldmem")
    engine.warmup()
    sdxl_pipe = engine._ensure_shared_sdxl()
    distiller = OpenVocabArchDistiller(device=engine.device, dtype=engine.dtype)

    # 1) Build clean 384x512 self-imagined panorama once from seed=42 (ZERO real frames!)
    t_pano0 = time.perf_counter()
    pano_orig, f_center_orig, player_alpha, _z_init, player_box = distiller.build_self_imagined_panorama(engine, seed=42)
    pano_sec = time.perf_counter() - t_pano0
    Image.fromarray(pano_orig).save(os.path.join(out_dir, "canon_orig_panorama.png"))
    Image.fromarray(f_center_orig).save(os.path.join(out_dir, "canon_orig_t0.png"))
    print(f"[Setup] Self-imagined 448x576 canonical panorama built in {pano_sec:.2f}s (player box={player_box})")

    summary_rows: List[np.ndarray] = []
    hd_video_frames: List[np.ndarray] = []
    all_metrics: Dict[str, dict] = {}

    def make_vid_frame(rgb: np.ndarray, txt: str) -> np.ndarray:
        im = Image.fromarray(rgb)
        if im.size != (768, 512):
            im = im.resize((768, 512), Image.LANCZOS if rgb.shape[1] >= 768 else Image.NEAREST)
        bar = Image.new("RGB", (768, 32), (16, 20, 28))
        draw = ImageDraw.Draw(bar)
        draw.text((10, 8), txt, fill=(240, 245, 255))
        return np.concatenate([np.array(bar), np.array(im)], axis=0)

    for _ in range(10):
        hd_video_frames.append(make_vid_frame(f_center_orig, "Zero-Shot Noise Start: Paper Town (Original Canonical Base)"))

    for key, prompt in BENCHMARK_PROMPTS:
        print(f"\n=== Option 2 v2 Evaluating [{key}] ===")
        engine.reset(seed=42, use_memory=True, arch_theme="original")

        # Stage A: Frozen SDXL Prior 1152x896 (1MP) panorama generation
        torch.cuda.synchronize()
        t_sdxl0 = time.perf_counter()
        pano_hd, pano_canon_arch, player_hd, player_canon_fg = distiller.generate_sdxl_arch_panorama(
            canon_pano_448x576=pano_orig,
            f_center=f_center_orig,
            player_alpha=player_alpha,
            player_lat_box=player_box,
            arch_prompt=prompt,
            sdxl_pipe=sdxl_pipe,
            seed=42,
        )
        torch.cuda.synchronize()
        sdxl_sec = time.perf_counter() - t_sdxl0
        Image.fromarray(pano_hd).save(os.path.join(out_dir, f"opt2_{key}_pano.png"))
        print(f"  [SDXL Prior] 1152x896 panorama generated in {sdxl_sec:.2f}s")

        # Stage B: Distill UNet LoRA (200 steps) + Paired HD Decoder (185 steps)
        session = distiller.distill_world_model_lora(
            engine=engine,
            canon_pano_orig=pano_orig,
            pano_canon_arch=pano_canon_arch,
            pano_hd_arch=pano_hd,
            f_center_orig=f_center_orig,
            player_canon_fg=player_canon_fg,
            player_hd_fg=player_hd,
            player_alpha=player_alpha,
            player_lat_box=player_box,
            arch_prompt=prompt,
            lora_steps=200,
            hd_steps=185,
            seed=42,
        )
        print(f"  [Distill] LoRA + Paired HD Decoder adapted in {session.adapt_sec:.2f}s (total cold={sdxl_sec + session.adapt_sec:.2f}s)")

        # Stage C: Merge LoRA + capture CUDA Graph BEFORE reset(), reset cleanly, activate HD decoder & Soft-WorldMem anchor!
        base_backup = distiller.apply_session_to_engine(engine, session)
        engine.reset(seed=42, use_memory=True, arch_theme="original")
        distiller.activate_hd_decoder(engine, session)

        t_sw = time.perf_counter()
        sw_res = distiller.seed_session_start(engine, session)
        warm_switch_ms = (time.perf_counter() - t_sw) * 1000.0
        f_t0_hd = sw_res["frame"].copy()
        assert f_t0_hd.shape == (512, 768, 3), f"Expected HD 512x768x3 decode, got {f_t0_hd.shape}"
        f_t0_canon = sw_res["canon_frame"].copy()
        cam_t0 = engine.memory.cam_x, engine.memory.cam_y

        for _ in range(12):
            hd_video_frames.append(make_vid_frame(f_t0_hd, f"Open-Vocab HD [{key}] t=0 ({warm_switch_ms:.0f}ms warm switch)"))

        walk_seq = [1] * 12 + [2] * 12 + [1] * 16  # UP 12 (open north road) -> DOWN 12 (exact revisit) -> UP 16 (unseen north)
        lat_ms: List[float] = []
        warp_psnrs: List[float] = []
        frames_by_step: Dict[int, np.ndarray] = {0: f_t0_hd}
        cams_by_step: Dict[int, Tuple[int, int]] = {0: cam_t0}

        prev_f = f_t0_hd
        prev_cam = cam_t0
        for s_idx, act in enumerate(walk_seq, 1):
            r = engine.step(act)
            lat_ms.append(r["latency_ms"])
            cur_f = r["frame"]
            cur_cam = r["cam_pos"]
            dcx = cur_cam[0] - prev_cam[0]
            dcy = cur_cam[1] - prev_cam[1]
            warp_psnrs.append(warped_overlap_psnr(prev_f, cur_f, dcx, dcy, engine.memory.player_vx, engine.memory.player_vy))
            hd_video_frames.append(make_vid_frame(cur_f, f"Open-Vocab HD [{key}] step {s_idx}/40 ({r['fps']:.1f} FPS)"))
            prev_f = cur_f
            prev_cam = cur_cam
            if s_idx in (12, 24, 40):
                frames_by_step[s_idx] = cur_f.copy()
                cams_by_step[s_idx] = cur_cam

        assert cams_by_step[24] == cams_by_step[0], f"[{key}] Expected exact return to {cams_by_step[0]}, got {cams_by_step[24]}"

        walk_fps = 1000.0 / float(np.median(lat_ms))
        rev_psnr = psnr_u8(frames_by_step[0], frames_by_step[24])
        mean_warp = float(np.mean(warp_psnrs))

        # Check wall-collision physics cleanly at spawn right border (re-seed center -> RIGHT 6)
        distiller.seed_session_start(engine, session)
        moved_flags = [engine.step(4)["moved"] for _ in range(6)]
        wall_cam = engine.memory.cam_x, engine.memory.cam_y
        wall_stopped = (wall_cam[0] - cam_t0[0]) <= 2

        print(
            f"  [Live Walk] warm_switch={warm_switch_ms:.1f}ms | walk={walk_fps:.1f} FPS ({np.median(lat_ms):.1f}ms) | "
            f"revisit PSNR={rev_psnr:.2f}dB | warped temporal PSNR={mean_warp:.2f}dB | wall_stop={wall_stopped} (dx={wall_cam[0]-cam_t0[0]}) | "
            f"cam0={cams_by_step[0]} -> cam24={cams_by_step[24]} -> cam40={cams_by_step[40]}"
        )

        # Build visual row: [Canonical Base | Canon t=0 (Pixel) | Opt2 HD t=0 | Step 12 UP (Road) | Step 24 Revisit | Step 40 UP Unseen]
        row = np.concatenate(
            [
                label_tile(f_center_orig, f"{key}: Original Base"),
                label_tile(f_t0_canon, "Opt2 Canon (t=0, Pixel)"),
                label_tile(f_t0_hd, f"Opt2 HD t=0 ({warm_switch_ms:.0f}ms)"),
                label_tile(frames_by_step[12], f"Step 12 UP ({walk_fps:.1f} FPS)"),
                label_tile(frames_by_step[24], f"Step 24 Revisit ({rev_psnr:.1f}dB)"),
                label_tile(frames_by_step[40], "Step 40 UP (Unseen North)"),
            ],
            axis=1,
        )
        Image.fromarray(row).save(os.path.join(out_dir, f"opt2_{key}_strip.png"))
        summary_rows.append(row)

        all_metrics[key] = {
            "prompt": prompt,
            "sdxl_pano_sec": round(sdxl_sec, 2),
            "distill_sec": round(session.adapt_sec, 2),
            "total_cold_switch_sec": round(sdxl_sec + session.adapt_sec, 2),
            "warm_cached_switch_ms": round(warm_switch_ms, 1),
            "walk_median_ms": round(float(np.median(lat_ms)), 2),
            "walk_fps": round(walk_fps, 1),
            "revisit_psnr_db": round(rev_psnr, 2),
            "warped_temporal_psnr_db": round(mean_warp, 2),
            "cams": {"0": list(cams_by_step[0]), "12": list(cams_by_step[12]), "24": list(cams_by_step[24]), "40": list(cams_by_step[40])},
        }

        # Cleanly restore unadapted base UNet before next prompt!
        distiller.restore_base_engine(engine, base_backup)
        del session, base_backup
        torch.cuda.empty_cache()

    grid = np.concatenate(summary_rows, axis=0)
    grid_path = os.path.join(out_dir, "opt2_summary_grid.png")
    Image.fromarray(grid).save(grid_path)

    vid_path = os.path.join(out_dir, "open_vocab_hd_showcase.mp4")
    imageio.mimsave(vid_path, hd_video_frames, fps=15)

    # Build v1 vs v2 Before/After aesthetic polish comparison if v1 archive exists
    v1_path = os.path.join(out_dir, "opt2_v1_summary_grid.png")
    if os.path.exists(v1_path):
        v1_grid = np.array(Image.open(v1_path).convert("RGB"))
        row_h = 28 + 256
        polish_rows = []
        for idx, (key, _) in enumerate(BENCHMARK_PROMPTS):
            r1 = v1_grid[idx * row_h : (idx + 1) * row_h]
            r2 = grid[idx * row_h : (idx + 1) * row_h]
            def crop(r, c):
                return r[28 : 28 + 256, c * 384 : (c + 1) * 384]
            polish_rows.append(
                np.concatenate(
                    [
                        label_tile(crop(r2, 0), f"{key}: Canonical Base"),
                        label_tile(crop(r1, 2), "Opt2 v1 t=0 (Blurry 4-Step)"),
                        label_tile(crop(r2, 2), "Opt2 v2 t=0 (1MP Anchor + HD)"),
                        label_tile(crop(r1, 4), "Opt2 v1 Revisit"),
                        label_tile(crop(r2, 4), f"Opt2 v2 Revisit ({all_metrics[key]['revisit_psnr_db']}dB)"),
                        label_tile(crop(r2, 5), "Opt2 v2 Unseen North"),
                    ],
                    axis=1,
                )
            )
        polish_path = os.path.join(out_dir, "opt2_v1_vs_v2_aesthetic_polish.png")
        Image.fromarray(np.concatenate(polish_rows, axis=0)).save(polish_path)
        print(f"Aesthetic polish grid saved to: {polish_path}")

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out_meta = {
        "panorama_sec": round(pano_sec, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "video_path": vid_path,
        "video_frames": len(hd_video_frames),
        "prompts": all_metrics,
    }
    with open(os.path.join(out_dir, "option2_metrics.json"), "w") as f:
        json.dump(out_meta, f, indent=2)
    print(f"\n=== OPTION 2 v2 COMPLETE (Peak VRAM={peak_gb:.2f} GB, Video frames={len(hd_video_frames)}) ===")
    print(f"Summary grid saved to: {grid_path}")


if __name__ == "__main__":
    main()
