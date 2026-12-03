"""Evaluate Option 1: 100% Frozen SD2 UNet Prior + Information-Bottleneck Dynamics ControlNet.

Evaluates the EXACT same 4 Open-Vocabulary prompts and exact same 24-step revisit + 16-step unseen north
trajectory as Option 2:
  - Uses base WorldEditEngine (`original` mode, seed=42) ONLY to roll out the canonical layout trajectory
    (pure Gaussian noise start, ZERO real game frames!), then frees WorldEditEngine cleanly.
  - Feeds color-free 3-ch structural bottlenecks `extract_structure_bottleneck(canon_rgb)` into
    `FrozenSD2ControlWorld` + trained `checkpoints/option1_controlnet/controlnet_fp16.pt`.
  - t=0: pure text-to-image (`0.0s` setup/switch latency!).
  - t>0: odometry-warped latent SDEdit (`strength=0.55`, DPM++ 2M Karras, 14 total steps -> ~8 active steps)
    with shifted noise correlation + CFG=7.5 + controlnet_conditioning_scale=0.75.
  - Measures walk FPS, revisit PSNR, warped temporal overlap PSNR, and peak VRAM.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler
from PIL import Image, ImageDraw

from src.dynamics_controlnet import FrozenSD2ControlWorld, extract_structure_bottleneck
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
    H, W = f_cur.shape[:2]
    sx = dcx * 8
    sy = dcy * 8
    x0_c = max(0, -sx)
    y0_c = max(0, -sy)
    x1_c = min(W, W - sx)
    y1_c = min(H, H - sy)
    if x1_c - x0_c < 32 or y1_c - y0_c < 32:
        return 0.0
    sub_cur = f_cur[y0_c:y1_c, x0_c:x1_c].astype(np.float32)
    sub_prev = f_prev[y0_c + sy : y1_c + sy, x0_c + sx : x1_c + sx].astype(np.float32)
    mask = np.ones((H, W), dtype=bool)
    mask[max(0, (pvy - 1) * 8) : min(H, (pvy + 9) * 8), max(0, (pvx - 1) * 8) : min(W, (pvx + 5) * 8)] = False
    m_sub = mask[y0_c:y1_c, x0_c:x1_c]
    if m_sub.sum() < 100:
        return 0.0
    diff2 = np.mean((sub_cur[m_sub] - sub_prev[m_sub]) ** 2)
    return 50.0 if diff2 < 1e-8 else float(20.0 * np.log10(255.0 / np.sqrt(diff2)))


def shift_latent_and_noise(
    z_prev: torch.Tensor,
    eps_prev: torch.Tensor,
    dcx: int,
    dcy: int,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Warp latent & noise cleanly by integer odometry step (dcx, dcy), filling revealed borders with fresh noise."""
    B, C, H, W = z_prev.shape
    new_eps = torch.randn((B, C, H, W), device=z_prev.device, dtype=z_prev.dtype, generator=gen)
    if dcx == 0 and dcy == 0:
        return z_prev.clone(), eps_prev.clone()

    z_out = torch.randn((B, C, H, W), device=z_prev.device, dtype=z_prev.dtype, generator=gen)
    eps_out = new_eps.clone()

    y0_dst = max(0, -dcy)
    y1_dst = min(H, H - dcy)
    x0_dst = max(0, -dcx)
    x1_dst = min(W, W - dcx)
    z_out[:, :, y0_dst:y1_dst, x0_dst:x1_dst] = z_prev[:, :, y0_dst + dcy : y1_dst + dcy, x0_dst + dcx : x1_dst + dcx]
    eps_out[:, :, y0_dst:y1_dst, x0_dst:x1_dst] = eps_prev[:, :, y0_dst + dcy : y1_dst + dcy, x0_dst + dcx : x1_dst + dcx]
    return z_out, eps_out


def label_tile(rgb: np.ndarray, title: str, target_wh: Tuple[int, int] = (384, 256)) -> np.ndarray:
    im = Image.fromarray(rgb)
    if im.size != target_wh:
        im = im.resize(target_wh, Image.NEAREST)
    bar = Image.new("RGB", (target_wh[0], 28), (18, 22, 30))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 7), title, fill=(240, 245, 255))
    return np.concatenate([np.array(bar), np.array(im)], axis=0)


def main() -> None:
    out_dir = project_path("outputs/open_vocab_eval")
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    # 1) Record canonical zero-shot trajectory cleanly (t=0, RIGHT 12 -> LEFT 12 -> UP 16)
    print("Recording canonical zero-shot layout trajectory via WorldEditEngine...")
    engine = WorldEditEngine(use_strategy_c=False, num_steps=3, compile_fast_path=True, memory_mode="soft_worldmem")
    engine.warmup()
    r0 = engine.reset(seed=42, use_memory=True, arch_theme="original")

    walk_seq = [4] * 12 + [3] * 12 + [1] * 16
    canon_frames: List[np.ndarray] = [r0["frame"].copy()]
    cams: List[Tuple[int, int]] = [(engine.memory.cam_x, engine.memory.cam_y)]
    pvs: List[Tuple[int, int]] = [(engine.memory.player_vx, engine.memory.player_vy)]
    for act in walk_seq:
        r = engine.step(act)
        canon_frames.append(r["frame"].copy())
        cams.append(r["cam_pos"])
        pvs.append(r["player_vpos"])

    cond_list = [extract_structure_bottleneck(fr).unsqueeze(0).half().cuda() for fr in canon_frames]
    # Free base WorldEditEngine cleanly to isolate Option 1 VRAM & runtime!
    del engine
    torch.cuda.empty_cache()

    ckpt_path = project_path("checkpoints/option1_controlnet/controlnet_fp16.pt")
    print(f"Loading FrozenSD2ControlWorld + {ckpt_path}...")
    device = torch.device("cuda")
    model = FrozenSD2ControlWorld(torch_dtype=torch.float16).to(device)
    model.load_controlnet(ckpt_path, map_location="cpu")
    model.controlnet = model.controlnet.to(device=device, dtype=torch.float16).eval()
    model.vae = model.vae.to(torch.float32)  # crystal-clear fp32 decode

    uncond_emb = model.encode_prompt("", device, dtype=torch.float16)
    dpm = DPMSolverMultistepScheduler.from_config(
        model.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True, solver_order=2
    )

    summary_rows: List[np.ndarray] = []
    all_metrics: Dict[str, dict] = {}
    neg_prompt = "blurry, muddy, flat, low contrast, watermark, text"
    neg_emb = model.encode_prompt(neg_prompt, device, dtype=torch.float16)

    for key, prompt in BENCHMARK_PROMPTS:
        print(f"\n=== Option 1 Evaluating [{key}] (0.0s switch!) ===")
        pos_emb = model.encode_prompt(prompt, device, dtype=torch.float16)
        txt_cfg = torch.cat([neg_emb, pos_emb], dim=0)

        gen = torch.Generator(device=device).manual_seed(42)
        frames_by_step: Dict[int, np.ndarray] = {}
        step_ms: List[float] = []
        warp_psnrs: List[float] = []

        # t = 0: pure text-to-image from Gaussian noise (0.0s prior adaptation!)
        t_sw0 = time.perf_counter()
        dpm.set_timesteps(14, device=device)
        z = torch.randn((1, 4, 32, 48), device=device, dtype=torch.float16, generator=gen)
        eps_ref = z.clone()
        c0 = cond_list[0]
        c_cfg = torch.cat([c0, c0], dim=0)
        with torch.no_grad():
            for t_val in dpm.timesteps:
                lat_in = dpm.scale_model_input(torch.cat([z, z], dim=0), t_val)
                dr, mr = model.controlnet(
                    lat_in, t_val, encoder_hidden_states=txt_cfg, controlnet_cond=c_cfg,
                    conditioning_scale=0.75, return_dict=False,
                )
                eu, ec = model.unet(
                    lat_in, t_val, encoder_hidden_states=txt_cfg,
                    down_block_additional_residuals=dr, mid_block_additional_residual=mr,
                ).sample.chunk(2)
                z = dpm.step(eu + 7.5 * (ec - eu), t_val, z).prev_sample
            rec0 = model.vae.decode(z.float() / model.scaling_factor).sample.float().clamp(-1.0, 1.0)
        f0 = ((rec0[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        torch.cuda.synchronize()
        t0_ms = (time.perf_counter() - t_sw0) * 1000.0
        frames_by_step[0] = f0

        z_prev = z.clone()
        prev_f = f0
        for s_idx in range(1, len(canon_frames)):
            dcx = cams[s_idx][0] - cams[s_idx - 1][0]
            dcy = cams[s_idx][1] - cams[s_idx - 1][1]
            c_cur = cond_list[s_idx]
            c_cfg = torch.cat([c_cur, c_cur], dim=0)

            t_st = time.perf_counter()
            dpm.set_timesteps(14, device=device)
            init_ts = max(2, int(round(14 * 0.55)))  # ~8 active SDEdit steps
            ts_active = dpm.timesteps[14 - init_ts :]

            z_warp, eps_warp = shift_latent_and_noise(z_prev, eps_ref, dcx, dcy, gen)
            z_cur = dpm.add_noise(z_warp, eps_warp, ts_active[0:1])
            with torch.no_grad():
                for t_val in ts_active:
                    lat_in = dpm.scale_model_input(torch.cat([z_cur, z_cur], dim=0), t_val)
                    dr, mr = model.controlnet(
                        lat_in, t_val, encoder_hidden_states=txt_cfg, controlnet_cond=c_cfg,
                        conditioning_scale=0.75, return_dict=False,
                    )
                    eu, ec = model.unet(
                        lat_in, t_val, encoder_hidden_states=txt_cfg,
                        down_block_additional_residuals=dr, mid_block_additional_residual=mr,
                    ).sample.chunk(2)
                    z_cur = dpm.step(eu + 7.5 * (ec - eu), t_val, z_cur).prev_sample
                rec = model.vae.decode(z_cur.float() / model.scaling_factor).sample.float().clamp(-1.0, 1.0)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t_st) * 1000.0)
            cur_f = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            warp_psnrs.append(warped_overlap_psnr(prev_f, cur_f, dcx, dcy, pvs[s_idx][0], pvs[s_idx][1]))

            z_prev = z_cur.clone()
            eps_ref = eps_warp.clone()
            prev_f = cur_f
            if s_idx in (12, 24, 40):
                frames_by_step[s_idx] = cur_f.copy()

        walk_med_ms = float(np.median(step_ms))
        walk_fps = 1000.0 / walk_med_ms
        rev_psnr = psnr_u8(frames_by_step[0], frames_by_step[24])
        mean_warp = float(np.mean(warp_psnrs))
        print(
            f"  [ControlNet Walk] t0_gen={t0_ms:.0f}ms | walk={walk_fps:.1f} FPS ({walk_med_ms:.1f}ms) | "
            f"revisit PSNR={rev_psnr:.2f}dB | warped temporal PSNR={mean_warp:.2f}dB"
        )

        # Save bottleneck debug preview once on first prompt
        if key == "egypt_desert":
            c_vis = (cond_list[0][0].permute(1, 2, 0).float().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            Image.fromarray(c_vis).save(os.path.join(out_dir, "opt1_bottleneck_cond0.png"))

        row = np.concatenate(
            [
                label_tile(canon_frames[0], f"{key}: Original Base"),
                label_tile(frames_by_step[0], f"Opt1 FrozenSD2 t=0 ({t0_ms:.0f}ms)"),
                label_tile(frames_by_step[12], f"Step 12 RIGHT ({walk_fps:.1f} FPS)"),
                label_tile(frames_by_step[24], f"Step 24 Revisit ({rev_psnr:.1f}dB)"),
                label_tile(frames_by_step[40], "Step 40 UP (Unseen North)"),
            ],
            axis=1,
        )
        Image.fromarray(row).save(os.path.join(out_dir, f"opt1_{key}_strip.png"))
        summary_rows.append(row)

        all_metrics[key] = {
            "prompt": prompt,
            "cold_adapt_sec": 0.0,
            "t0_gen_ms": round(t0_ms, 1),
            "walk_median_ms": round(walk_med_ms, 2),
            "walk_fps": round(walk_fps, 1),
            "revisit_psnr_db": round(rev_psnr, 2),
            "warped_temporal_psnr_db": round(mean_warp, 2),
        }

    grid = np.concatenate(summary_rows, axis=0)
    grid_path = os.path.join(out_dir, "opt1_summary_grid.png")
    Image.fromarray(grid).save(grid_path)

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    out_meta = {"peak_vram_gb": round(peak_gb, 2), "prompts": all_metrics}
    with open(os.path.join(out_dir, "option1_metrics.json"), "w") as f:
        json.dump(out_meta, f, indent=2)
    print(f"\n=== OPTION 1 COMPLETE (Peak VRAM={peak_gb:.2f} GB) ===")
    print(f"Summary grid saved to: {grid_path}")


if __name__ == "__main__":
    main()
