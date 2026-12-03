"""Stage 2 (Phase 5): Collect Multi-Theme 3-Zone Latent Dataset (Original + Medieval + Edo + Cyberpunk).

Generates:
  1. 320 episodes x 240 steps = 76,800 frames across ALL 4 architectural themes (80 eps per theme:
     55 clean + 25 persistent synthetic-edit across Paper Town, Route 1, and Cotton Town!)
  2. 400 spatially-aligned cross-theme anchor poses `(400, 4, 4, 32, 48)` encoding ALL 4 themes at
     the exact same `(x, y, facing)` across all 3 zones -> teaches instant 4-step `ACTION_SWITCH_THEME`
     mid-session architectural transformation inside the World Model!
  3. 3,840 balanced RGB frames across all 4 themes for polishing the Pixel-Art SD2 VAE Decoder!

All latents encoded with frozen `Manojb/stable-diffusion-2-base` VAE (fp16, ~970 MB total).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from scripts.collect_data import (
    EXPANDED_MAP_STACK,
    _pick_spawn,
    generate_episode_actions,
    load_tileset_patches,
    make_synthetic_edit_map,
)
from src.paths import pretrained_snapshot, project_path
from src.tuxemon_sim import FACING_DOWN, PaperTownSimulator

THEME_NAMES = ["original", "medieval", "edo", "cyberpunk"]
THEME_PROMPTS = {
    "original": "modern 16-bit pixel art town village",
    "medieval": "medieval fantasy castle kingdom stone fortress cobblestone",
    "edo": "ancient Japanese Edo castle town curved pagoda roofs cherry blossoms",
    "cyberpunk": "futuristic sci-fi cyberpunk megacity glowing neon steel towers",
}


def make_themed_synthetic_edit_map(
    base_ground: np.ndarray,
    base_above: np.ndarray,
    sim: PaperTownSimulator,
    patches: List[np.ndarray],
    rng: np.random.Generator,
    focus_y_range: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    """Paint 3-6 persistent edits onto a themed ground map and return (ground, above, primary_edit_bbox)."""
    orig_g, orig_a = sim.ground_rgb, sim.above_rgba
    sim.ground_rgb = base_ground
    sim.above_rgba = base_above
    try:
        g_ov, a_ov = make_synthetic_edit_map(sim, patches, rng, focus_y_range=focus_y_range)
    finally:
        sim.ground_rgb = orig_g
        sim.above_rgba = orig_a

    # Record bounding box of edited pixels (used to build ground-truth soft edit masks for WorldMem training!)
    diff = np.abs(g_ov.astype(np.int16) - base_ground.astype(np.int16)).sum(axis=-1) > 15
    ys, xs = np.where(diff)
    if len(xs) > 0:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    else:
        bbox = (0, 0, 0, 0)
    return g_ov, a_ov, bbox


def main() -> None:
    t_start = time.perf_counter()
    themed_dir = project_path("data/themed_maps_4x")
    out_dir = project_path("data/multitheme_world_dataset")
    os.makedirs(out_dir, exist_ok=True)

    sim = PaperTownSimulator(map_stack=EXPANDED_MAP_STACK)
    patches = load_tileset_patches(sim.assets_dir)

    # Load all 4 spatially aligned 40x80 ground maps
    theme_grounds: Dict[str, np.ndarray] = {"original": sim.ground_rgb.copy()}
    theme_aboves: Dict[str, np.ndarray] = {"original": sim.above_rgba.copy()}
    zero_above = np.zeros_like(sim.above_rgba)
    for tname in ["medieval", "edo", "cyberpunk"]:
        g_path = os.path.join(themed_dir, f"{tname}_ground.npy")
        assert os.path.exists(g_path), f"Missing themed map {g_path}! Run generate_multitheme_maps.py first."
        theme_grounds[tname] = np.load(g_path)
        # Keep above-player layer transparent on generated themed maps (buildings/trees already composited)
        theme_aboves[tname] = zero_above

    # Partition spawns by zone
    cotton_spawns = [(x, y) for (x, y) in sim.walkable_spawns if y < 640]
    route1_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 640 <= y < 960]
    paper_spawns = [(x, y) for (x, y) in sim.walkable_spawns if y >= 960]
    seam_pr_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 864 <= y <= 1056 and 128 <= x <= 320]
    seam_rc_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 544 <= y <= 736 and 256 <= x <= 448]

    eps_per_theme = 80
    clean_per_theme = 55
    num_episodes = eps_per_theme * len(THEME_NAMES)  # 320
    num_steps = 240                                   # 76,800 frames total!
    vae_per_ep = 12                                   # 3,840 diverse RGB frames across all 4 themes!
    batch_size = 64
    rng = np.random.default_rng(2026)

    snap = pretrained_snapshot("sd2")
    device = torch.device("cuda")
    dtype = torch.float16
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=dtype).to(device).eval()
    scaling_factor = float(vae.config.scaling_factor)

    lh, lw = sim.viewport_h // 8, sim.viewport_w // 8
    latents_path = os.path.join(out_dir, "latents.npy")
    latents_mm = np.lib.format.open_memmap(
        latents_path, mode="w+", dtype=np.float16, shape=(num_episodes, num_steps, 4, lh, lw)
    )

    actions_arr = np.zeros((num_episodes, num_steps), dtype=np.uint8)
    x_arr = np.zeros((num_episodes, num_steps), dtype=np.int16)
    y_arr = np.zeros((num_episodes, num_steps), dtype=np.int16)
    cam_x_arr = np.zeros((num_episodes, num_steps), dtype=np.int16)
    cam_y_arr = np.zeros((num_episodes, num_steps), dtype=np.int16)
    facing_arr = np.zeros((num_episodes, num_steps), dtype=np.uint8)
    walk_arr = np.zeros((num_episodes, num_steps), dtype=np.uint8)
    collided_arr = np.zeros((num_episodes, num_steps), dtype=np.uint8)
    is_aug_arr = np.zeros((num_episodes,), dtype=bool)
    theme_id_arr = np.zeros((num_episodes,), dtype=np.uint8)
    spawn_zone_arr = np.zeros((num_episodes,), dtype=np.uint8)
    edit_bbox_arr = np.zeros((num_episodes, 4), dtype=np.int16)  # (x0, y0, x1, y1) in native map px

    vae_frames: List[np.ndarray] = []
    val_eps: List[int] = []
    eval_rollout_eps: Dict[str, int] = {}

    with torch.no_grad():
        for th_idx, tname in enumerate(THEME_NAMES):
            base_g = theme_grounds[tname]
            base_a = theme_aboves[tname]

            for local_ep in range(eps_per_theme):
                ep = th_idx * eps_per_theme + local_ep
                is_aug = local_ep >= clean_per_theme
                theme_id_arr[ep] = th_idx
                is_aug_arr[ep] = is_aug
                vbias: Optional[str] = None
                focus_y: Optional[Tuple[int, int]] = None

                # Reserve 3 clean + 1 aug val episodes per theme (16 val eps total!)
                if local_ep in (18, 30, 54, 79):
                    val_eps.append(ep)
                if local_ep == 18:
                    eval_rollout_eps[f"{tname}_paper"] = ep
                elif local_ep == 54:
                    eval_rollout_eps[f"{tname}_cotton"] = ep
                elif local_ep == 79 and th_idx in (0, 1):
                    eval_rollout_eps[f"{tname}_aug"] = ep

                if not is_aug:
                    if local_ep < 12:
                        # Zero-shot START anchor in Paper Town central intersection (14, 69) for EVERY theme!
                        bx = sim.default_spawn_tile[0] * sim.tile_w
                        by = sim.default_spawn_tile[1] * sim.tile_h
                        sx = bx + int(rng.integers(-1, 2)) * 16
                        sy = by + int(rng.integers(-1, 2)) * 16
                        if sim.collides(sx, sy):
                            sx, sy = bx, by
                        st0 = sim.reset(x=sx, y=sy, facing=FACING_DOWN)
                        spawn_zone_arr[ep] = 0
                        if local_ep % 2 == 1:
                            vbias = "up"
                    elif local_ep < 20:
                        # Paper Town + Paper<->Route1 seam (local_ep=18 is paper clean val!)
                        if local_ep < 16 and seam_pr_spawns:
                            sx, sy = _pick_spawn(seam_pr_spawns, rng)
                            vbias = "up" if local_ep % 2 == 0 else "down"
                        else:
                            sx, sy = _pick_spawn(paper_spawns, rng)
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 0
                    elif local_ep < 32:
                        # Route 1 + Route1<->Cotton seam (local_ep=30 is route1 clean val!)
                        if local_ep < 26 and seam_rc_spawns:
                            sx, sy = _pick_spawn(seam_rc_spawns, rng)
                            vbias = "up" if local_ep % 2 == 0 else "down"
                        else:
                            sx, sy = _pick_spawn(route1_spawns, rng)
                            vbias = "up" if local_ep % 3 == 0 else ("down" if local_ep % 3 == 1 else None)
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 1
                    else:
                        # Cotton Town diverse spawns (local_ep=54 is cotton clean val!)
                        sx, sy = _pick_spawn(cotton_spawns, rng)
                        if local_ep % 5 == 0:
                            vbias = "down"
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 2
                    ground_ov, above_ov = base_g, base_a
                else:
                    # Persistent synthetic-edit episodes across all 3 zones (local_ep=79 is aug val in Paper Town!)
                    aug_i = local_ep - clean_per_theme
                    if local_ep == 79 or aug_i < 8:
                        sx, sy = _pick_spawn(paper_spawns, rng)
                        focus_y = (960, 1280)
                        spawn_zone_arr[ep] = 0
                    elif aug_i < 13:
                        sx, sy = _pick_spawn(route1_spawns, rng)
                        focus_y = (640, 960)
                        spawn_zone_arr[ep] = 1
                    else:
                        sx, sy = _pick_spawn(cotton_spawns, rng)
                        focus_y = (0, 640)
                        spawn_zone_arr[ep] = 2
                    ground_ov, above_ov, bbox = make_themed_synthetic_edit_map(
                        base_g, base_a, sim, patches, rng, focus_y_range=focus_y
                    )
                    edit_bbox_arr[ep] = np.array(bbox, dtype=np.int16)
                    st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))

                states, actions = generate_episode_actions(sim, st0, num_steps, rng, vertical_bias=vbias)
                ep_frames = np.empty((num_steps, sim.viewport_h, sim.viewport_w, 3), dtype=np.uint8)
                for t, st in enumerate(states):
                    ep_frames[t] = sim.render(st, ground_override=ground_ov, above_override=above_ov)
                    actions_arr[ep, t] = actions[t]
                    x_arr[ep, t] = st.x
                    y_arr[ep, t] = st.y
                    cx, cy = sim.get_camera(st.x, st.y)
                    cam_x_arr[ep, t] = cx
                    cam_y_arr[ep, t] = cy
                    facing_arr[ep, t] = st.facing
                    walk_arr[ep, t] = st.walk_step
                    collided_arr[ep, t] = int(st.collided)

                for idx in np.linspace(0, num_steps - 1, vae_per_ep, dtype=int):
                    vae_frames.append(ep_frames[idx].copy())

                for b0 in range(0, num_steps, batch_size):
                    b1 = min(num_steps, b0 + batch_size)
                    imgs = torch.from_numpy(ep_frames[b0:b1]).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
                    imgs = imgs / 127.5 - 1.0
                    lat = vae.encode(imgs).latent_dist.mode() * scaling_factor
                    latents_mm[ep, b0:b1] = lat.cpu().numpy()

                if (ep + 1) % 40 == 0 or ep == 0:
                    el = time.perf_counter() - t_start
                    print(
                        f"Ep {ep+1:3d}/{num_episodes} [{tname:9s} {'aug' if is_aug else 'cln'} z{spawn_zone_arr[ep]}] "
                        f"| elapsed={el:.1f}s | {((ep+1)*num_steps)/el:.0f} frames/s",
                        flush=True,
                    )

        latents_mm.flush()
        del latents_mm

        # 2) Collect 480 spatially-aligned Cross-Theme Anchor Poses across ALL 3 ZONES for instant `ACTION_SWITCH_THEME`!
        print("Collecting 480 spatially-aligned Cross-Theme Anchor Poses across all 3 zones...")
        anchor_poses: List[Tuple[int, int, int]] = []
        # Include default Paper Town start intersection (14, 69) in all 4 facings + ±1 tile jitter!
        bx, by = sim.default_spawn_tile[0] * sim.tile_w, sim.default_spawn_tile[1] * sim.tile_h
        for dx in (-16, 0, 16):
            for dy in (-16, 0, 16):
                if not sim.collides(bx + dx, by + dy):
                    for f in range(4):
                        anchor_poses.append((bx + dx, by + dy, f))
        # Add evenly distributed walkable poses across Paper Town, Route 1, and Cotton Town!
        while len(anchor_poses) < 480:
            r = rng.random()
            if r < 0.30:
                sx, sy = _pick_spawn(paper_spawns, rng)
            elif r < 0.50:
                sx, sy = _pick_spawn(route1_spawns, rng)
            else:
                sx, sy = _pick_spawn(cotton_spawns, rng)
            # Sub-tile jitter (0, 4, 8, 12 px) so switching works at ANY smooth walking phase!
            jx = int(rng.integers(0, 4)) * 4
            jy = int(rng.integers(0, 4)) * 4
            if not sim.collides(sx + jx, sy + jy):
                sx, sy = sx + jx, sy + jy
            anchor_poses.append((sx, sy, int(rng.integers(0, 4))))
        anchor_poses = anchor_poses[:480]

        cross_lats = np.zeros((len(anchor_poses), len(THEME_NAMES), 4, lh, lw), dtype=np.float16)
        for th_idx, tname in enumerate(THEME_NAMES):
            base_g = theme_grounds[tname]
            base_a = theme_aboves[tname]
            frames_th = np.empty((len(anchor_poses), sim.viewport_h, sim.viewport_w, 3), dtype=np.uint8)
            for p_i, (px, py, pf) in enumerate(anchor_poses):
                st = sim.reset(x=px, y=py, facing=pf)
                frames_th[p_i] = sim.render(st, ground_override=base_g, above_override=base_a)
            for b0 in range(0, len(anchor_poses), batch_size):
                b1 = min(len(anchor_poses), b0 + batch_size)
                imgs = torch.from_numpy(frames_th[b0:b1]).permute(0, 3, 1, 2).to(device=device, dtype=dtype) / 127.5 - 1.0
                lat = vae.encode(imgs).latent_dist.mode() * scaling_factor
                cross_lats[b0:b1, th_idx] = lat.cpu().numpy()

        np.save(os.path.join(out_dir, "cross_theme_latents.npy"), cross_lats)

    meta_path = os.path.join(out_dir, "meta.npz")
    np.savez_compressed(
        meta_path,
        actions=actions_arr,
        x=x_arr,
        y=y_arr,
        cam_x=cam_x_arr,
        cam_y=cam_y_arr,
        facing=facing_arr,
        walk_step=walk_arr,
        collided=collided_arr,
        is_augmented=is_aug_arr,
        theme_id=theme_id_arr,
        spawn_zone=spawn_zone_arr,
        edit_bbox=edit_bbox_arr,
    )

    vae_frames_arr = np.stack(vae_frames, axis=0)
    np.savez_compressed(os.path.join(out_dir, "vae_finetune_frames.npz"), frames=vae_frames_arr)

    info = {
        "theme_names": THEME_NAMES,
        "theme_prompts": THEME_PROMPTS,
        "num_episodes": num_episodes,
        "eps_per_theme": eps_per_theme,
        "clean_per_theme": clean_per_theme,
        "num_steps": num_steps,
        "total_frames": num_episodes * num_steps,
        "cross_theme_anchor_poses": len(anchor_poses),
        "val_eps": sorted(val_eps),
        "eval_rollout_eps": eval_rollout_eps,
        "viewport_h": sim.viewport_h,
        "viewport_w": sim.viewport_w,
        "latent_h": lh,
        "latent_w": lw,
        "scaling_factor": scaling_factor,
        "sd2_snapshot": snap,
        "collision_rate": float(collided_arr.mean()),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    with open(os.path.join(out_dir, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("MULTI-THEME DATASET COMPLETE:", json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
