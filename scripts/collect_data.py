"""Offline Tuxemon data collection & SD2 VAE latent encoding (Paper Town v1 or 4x Expanded 3-Zone Seamless World).

Default (EXPANDED_WORLD=1):
  3-Zone Seamless World: Cotton Town (40x40) + Route 1 (40x20) + Paper Town (40x20) = 40x80 tiles (4.0x area, 1,254 walkable tiles!)
  Generates 280 episodes x 320 frames = 89,600 smooth-walking frames at 384x256 (12x8 tiles, 2x pixel scale):
    - 180 clean episodes across Paper Town, Route 1, Cotton Town, and both seamless cross-zone corridors
    - 100 persistent world-space synthetic-edit episodes spanning all 3 zones (Phase 2 memory-adherence training)
    - 3,640 diverse RGB frames across all 3 zones for SD2 VAE decoder evaluation / polishing.

Legacy (EXPANDED_WORLD=0):
  Original Paper Town only: 160 episodes x 300 frames = 48,000 frames into data/papertown_dataset/.

All latents are encoded with frozen Manojb/stable-diffusion-2-base VAE (fp16) and saved compactly.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from src.tuxemon_sim import (
    ACTION_DOWN,
    ACTION_IDLE,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_TO_DIR,
    ACTION_UP,
    FACING_DOWN,
    PaperTownSimulator,
    SimState,
)

from src.paths import project_path, pretrained_snapshot

EXPANDED_MAP_STACK = [
    "spyder_cotton_town.tmx",
    "spyder_route1.tmx",
    "spyder_paper_town.tmx",
]


def load_tileset_patches(assets_dir: str) -> List[np.ndarray]:
    """Collect non-empty 16x16..48x48 RGB pixel-art tiles from Tuxemon tilesets for synthetic edit augmentation."""
    patches: List[np.ndarray] = []
    ts_dir = os.path.join(assets_dir, "tilesets")
    for fn in sorted(os.listdir(ts_dir)):
        if not fn.endswith(".png"):
            continue
        arr = np.array(Image.open(os.path.join(ts_dir, fn)).convert("RGBA"))
        h, w, _ = arr.shape
        for sz in (16, 32, 48):
            for y in range(0, h - sz + 1, sz):
                for x in range(0, w - sz + 1, sz):
                    crop = arr[y : y + sz, x : x + sz]
                    if (crop[..., 3] > 127).mean() > 0.75:
                        patches.append(crop[..., :3].copy())
    return patches


def make_synthetic_edit_map(
    sim: PaperTownSimulator,
    patches: List[np.ndarray],
    rng: np.random.Generator,
    focus_y_range: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Paint persistent world-space visual edits onto a copy of the map.

    Edits stay 100% static in world space across the entire episode so the World Model
    learns strict fidelity to z_mem when revisiting or walking around modified objects.
    """
    ground = sim.ground_rgb.copy()
    above = sim.above_rgba.copy()

    # Compute Paper Town vertical offset in native pixels (0 for single-map, 960 for 3-zone stack)
    paper_py0 = 0
    for name, zy0, _ in sim.zone_y_ranges:
        if "paper_town" in name:
            paper_py0 = zy0 * sim.tile_h
            break

    # Candidate landmark regions across Paper Town (and Cotton Town / Route 1 when expanded)
    landmarks = [
        (112, paper_py0 + 16, 80, 96),   # Paper Town top-left house
        (256, paper_py0 + 16, 96, 64),   # Paper Town top-center house
        (464, paper_py0 + 0, 80, 96),    # Paper Town top-right red-roof house
        (96, paper_py0 + 144, 96, 64),   # Paper Town bottom-left brick house
        (256, paper_py0 + 144, 96, 64),  # Paper Town bottom-center blue Mart
        (0, paper_py0 + 224, 160, 80),   # Paper Town bottom-left pond
        (336, paper_py0 + 16, 112, 64),  # Paper Town wooden fence pen
        (352, paper_py0 + 144, 144, 96), # Paper Town fenced yard right of Mart
    ]
    if sim.map_h >= 1200:
        # Add iconic Route 1 (y=640..960) & Cotton Town (y=0..640) landmarks!
        landmarks.extend([
            (176, 704, 128, 128),  # Route 1 central tall grass & trail
            (320, 688, 144, 112),  # Route 1 east clearing / lake edge
            (96, 768, 112, 112),   # Route 1 west grove
            (208, 112, 160, 128),  # Cotton Town Healing Center / Plaza
            (256, 256, 144, 144),  # Cotton Town Fountain Park & twin statues
            (80, 160, 112, 112),   # Cotton Town west buildings / cave mouth
            (416, 128, 128, 144),  # Cotton Town east Cafe / Tower
            (128, 384, 128, 112),  # Cotton Town south-west houses / Art Shop
            (384, 384, 128, 128),  # Cotton Town south-east Mart / plaza
        ])

    # Filter landmarks near focus zone if specified so the spawned episode definitely encounters edits!
    focus_landmarks = landmarks
    if focus_y_range is not None:
        fy0, fy1 = focus_y_range
        fl = [lm for lm in landmarks if (lm[1] + lm[3] >= fy0 and lm[1] <= fy1)]
        if fl:
            focus_landmarks = fl

    num_edits = int(rng.integers(4, 9)) if sim.map_h >= 1200 else int(rng.integers(2, 6))
    for i in range(num_edits):
        if i < 3 and rng.random() < 0.85:
            lx, ly, lw, lh = focus_landmarks[int(rng.integers(0, len(focus_landmarks)))]
            w = int(rng.integers(24, min(80, lw) + 1)) // 4 * 4
            h = int(rng.integers(24, min(80, lh) + 1)) // 4 * 4
            x0 = int(rng.integers(lx, max(lx + 1, lx + lw - w + 1))) // 4 * 4
            y0 = int(rng.integers(ly, max(ly + 1, ly + lh - h + 1))) // 4 * 4
        else:
            w = int(rng.integers(16, 65)) // 4 * 4
            h = int(rng.integers(16, 65)) // 4 * 4
            x0 = int(rng.integers(16, sim.map_w - w - 16)) // 4 * 4
            if focus_y_range is not None and rng.random() < 0.7:
                ylo = max(16, focus_y_range[0])
                yhi = min(sim.map_h - h - 16, focus_y_range[1] - h)
                if yhi <= ylo:
                    ylo, yhi = 16, sim.map_h - h - 16
                y0 = int(rng.integers(ylo, yhi + 1)) // 4 * 4
            else:
                y0 = int(rng.integers(16, sim.map_h - h - 16)) // 4 * 4

        x0 = max(0, min(sim.map_w - w, x0))
        y0 = max(0, min(sim.map_h - h, y0))

        mode = int(rng.integers(0, 3))
        if mode == 0 and patches:
            p = patches[int(rng.integers(0, len(patches)))]
            pil_p = Image.fromarray(p).resize((w, h), Image.NEAREST)
            patch_rgb = np.array(pil_p)
            if rng.random() < 0.7:
                perm = rng.permutation(3)
                patch_rgb = patch_rgb[..., perm]
            if rng.random() < 0.5:
                shift = rng.integers(-45, 46, size=(1, 1, 3))
                patch_rgb = np.clip(patch_rgb.astype(np.int32) + shift, 0, 255).astype(np.uint8)
        elif mode == 1:
            base_col = rng.integers(30, 240, size=(3,), dtype=np.int32)
            accent_col = rng.integers(30, 240, size=(3,), dtype=np.int32)
            dark_col = np.clip(base_col - 80, 10, 255).astype(np.uint8)
            patch_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            patch_rgb[:, :] = base_col.astype(np.uint8)
            step_y = int(rng.choice([4, 6, 8]))
            step_x = int(rng.choice([4, 6, 8]))
            for yy in range(0, h, step_y):
                patch_rgb[yy : yy + 1, :] = dark_col
                offset = (yy // step_y) % 2 * (step_x // 2)
                for xx in range(offset, w, step_x):
                    patch_rgb[yy : min(h, yy + step_y), xx : xx + 1] = dark_col
            patch_rgb[2 : h // 2, 2 : w - 2] = np.where(
                rng.random((max(1, h // 2 - 2), max(1, w - 4), 1)) < 0.75,
                accent_col.astype(np.uint8),
                dark_col,
            )
            patch_rgb[0, :] = 20
            patch_rgb[-1, :] = 20
            patch_rgb[:, 0] = 20
            patch_rgb[:, -1] = 20
        else:
            orig = ground[y0 : y0 + h, x0 : x0 + w].copy()
            perm = rng.permutation(3)
            patch_rgb = orig[..., perm]
            if rng.random() < 0.5:
                patch_rgb = 255 - patch_rgb

        ground[y0 : y0 + h, x0 : x0 + w] = patch_rgb
        above[y0 : y0 + h, x0 : x0 + w, 3] = 0

    return ground, above


def generate_episode_actions(
    sim: PaperTownSimulator,
    start_state: SimState,
    num_steps: int,
    rng: np.random.Generator,
    vertical_bias: Optional[str] = None,
) -> Tuple[List[SimState], List[int]]:
    """Generate a rich exploration trajectory with smooth walks, turns, revisitation loops, and wall bumps."""
    states: List[SimState] = [start_state]
    actions: List[int] = [ACTION_IDLE]

    cur = start_state
    move_actions = [ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT]
    cur_action = int(rng.choice(move_actions))
    hold_left = int(rng.integers(4, 24))

    for t in range(1, num_steps):
        if hold_left <= 0:
            r = rng.random()
            if r < 0.08:
                cur_action = ACTION_IDLE
                hold_left = int(rng.integers(2, 6))
            elif r < 0.24:
                # Deliberately try walking toward an adjacent obstacle (teaches crisp collision)
                blocked_dirs = []
                for a in move_actions:
                    dx, dy = ACTION_TO_DIR[a]
                    if sim.collides(cur.x + dx * sim.step_native, cur.y + dy * sim.step_native):
                        blocked_dirs.append(a)
                if blocked_dirs:
                    cur_action = int(rng.choice(blocked_dirs))
                    hold_left = int(rng.integers(2, 6))
                else:
                    cur_action = int(rng.choice(move_actions))
                    hold_left = int(rng.integers(4, 20))
            else:
                open_dirs = []
                for a in move_actions:
                    dx, dy = ACTION_TO_DIR[a]
                    if not sim.collides(cur.x + dx * sim.step_native, cur.y + dy * sim.step_native):
                        open_dirs.append(a)
                if open_dirs:
                    # Optional gentle vertical bias to drive frequent cross-zone border crossings!
                    if vertical_bias == "up" and ACTION_UP in open_dirs and rng.random() < 0.45:
                        cur_action = ACTION_UP
                    elif vertical_bias == "down" and ACTION_DOWN in open_dirs and rng.random() < 0.45:
                        cur_action = ACTION_DOWN
                    else:
                        cur_action = int(rng.choice(open_dirs))
                else:
                    cur_action = int(rng.choice(move_actions))
                hold_left = int(rng.integers(6, 30))

        nxt = sim.step(cur, cur_action)
        states.append(nxt)
        actions.append(cur_action)
        cur = nxt
        hold_left -= 1

        if cur.collided and hold_left > 2 and rng.random() < 0.65:
            hold_left = 0

    return states, actions


def _pick_spawn(spawns: List[Tuple[int, int]], rng: np.random.Generator) -> Tuple[int, int]:
    idx = int(rng.integers(0, len(spawns)))
    return spawns[idx]


def main() -> None:
    t_start = time.perf_counter()
    expanded = os.environ.get("EXPANDED_WORLD", "1") == "1"

    if expanded:
        out_dir = project_path("data/expanded_world_dataset")
        map_stack = EXPANDED_MAP_STACK
        num_episodes = 280
        num_clean = 180
        num_steps = 320
        vae_per_ep = 13  # 280 * 13 = 3,640 diverse RGB frames across all 3 zones
    else:
        out_dir = project_path("data/papertown_dataset")
        map_stack = ["spyder_paper_town.tmx"]
        num_episodes = 160
        num_clean = 96
        num_steps = 300
        vae_per_ep = 15

    os.makedirs(out_dir, exist_ok=True)
    batch_size = 64
    seed = 42
    rng = np.random.default_rng(seed)

    print(
        f"Initializing PaperTownSimulator (expanded={expanded}, stack={map_stack}, "
        f"{num_episodes} eps x {num_steps} steps = {num_episodes*num_steps} frames)..."
    )
    sim = PaperTownSimulator(map_stack=map_stack)
    patches = load_tileset_patches(sim.assets_dir)
    print(
        f"Map: {sim.map_tiles_w}x{sim.map_tiles_h} tiles ({sim.map_w}x{sim.map_h} px), "
        f"walkable={len(sim.walkable_spawns)}, default_spawn={sim.default_spawn_tile}, "
        f"patches={len(patches)}."
    )

    # Pre-partition walkable spawns by zone (and seamless zone corridors!) for balanced 3-zone coverage
    cotton_spawns = [(x, y) for (x, y) in sim.walkable_spawns if y < 640]
    route1_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 640 <= y < 960]
    paper_spawns = [(x, y) for (x, y) in sim.walkable_spawns if y >= 960]
    seam_pr_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 864 <= y <= 1056 and 128 <= x <= 320]
    seam_rc_spawns = [(x, y) for (x, y) in sim.walkable_spawns if 544 <= y <= 736 and 256 <= x <= 448]

    if expanded:
        print(
            f"Zone spawns | Cotton={len(cotton_spawns)}, Route1={len(route1_spawns)}, "
            f"Paper={len(paper_spawns)}, Seam(P<->R1)={len(seam_pr_spawns)}, Seam(R1<->C)={len(seam_rc_spawns)}"
        )

    # Load frozen SD2 VAE encoder
    snap = pretrained_snapshot("sd2")
    device = torch.device("cuda")
    dtype = torch.float16
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=dtype).to(device).eval()
    scaling_factor = float(vae.config.scaling_factor)
    print(f"Loaded frozen SD2 VAE from {snap} (scaling_factor={scaling_factor}).")

    lh, lw = sim.viewport_h // 8, sim.viewport_w // 8
    latents_path = os.path.join(out_dir, "latents.npy")
    latents_mm = np.lib.format.open_memmap(
        latents_path,
        mode="w+",
        dtype=np.float16,
        shape=(num_episodes, num_steps, 4, lh, lw),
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
    spawn_zone_arr = np.zeros((num_episodes,), dtype=np.uint8)  # 0=Paper, 1=Route1, 2=Cotton

    vae_frames: List[np.ndarray] = []

    with torch.no_grad():
        for ep in range(num_episodes):
            is_aug = ep >= num_clean
            is_aug_arr[ep] = is_aug
            vbias: Optional[str] = None
            focus_y: Optional[Tuple[int, int]] = None

            if not expanded:
                # Legacy Paper Town only
                if is_aug:
                    ground_ov, above_ov = make_synthetic_edit_map(sim, patches, rng)
                else:
                    ground_ov, above_ov = None, None

                if not is_aug and ep < 24:
                    base_x, base_y = 14 * 16, 9 * 16
                    sx = base_x + int(rng.integers(-1, 2)) * 16
                    sy = base_y + int(rng.integers(-1, 2)) * 16
                    if sim.collides(sx, sy):
                        sx, sy = base_x, base_y
                    st0 = sim.reset(x=sx, y=sy, facing=FACING_DOWN)
                else:
                    st0 = sim.reset(facing=int(rng.integers(0, 4)), rng=rng)
                spawn_zone_arr[ep] = 0
            else:
                # 3-Zone Seamless World balanced schedule!
                if not is_aug:
                    if ep < 24:
                        # Zero-shot START anchor in Paper Town central road (14, 69)
                        base_x = sim.default_spawn_tile[0] * sim.tile_w
                        base_y = sim.default_spawn_tile[1] * sim.tile_h
                        sx = base_x + int(rng.integers(-1, 2)) * 16
                        sy = base_y + int(rng.integers(-1, 2)) * 16
                        if sim.collides(sx, sy):
                            sx, sy = base_x, base_y
                        st0 = sim.reset(x=sx, y=sy, facing=FACING_DOWN)
                        spawn_zone_arr[ep] = 0
                        if ep % 2 == 1:
                            vbias = "up"  # Encourage walking north out of start into Route 1!
                    elif ep < 50:
                        # Paper Town + Paper<->Route1 seam (val: 46..49)
                        if ep < 36 and seam_pr_spawns:
                            sx, sy = _pick_spawn(seam_pr_spawns, rng)
                            vbias = "up" if (ep % 2 == 0) else "down"
                        else:
                            sx, sy = _pick_spawn(paper_spawns, rng)
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 0
                    elif ep < 90:
                        # Route 1 + Route1<->Cotton seam (val: 86..89)
                        if ep < 66 and seam_rc_spawns:
                            sx, sy = _pick_spawn(seam_rc_spawns, rng)
                            vbias = "up" if (ep % 2 == 0) else "down"
                        elif ep < 74 and seam_pr_spawns:
                            sx, sy = _pick_spawn(seam_pr_spawns, rng)
                            vbias = "up" if (ep % 2 == 0) else "down"
                        else:
                            sx, sy = _pick_spawn(route1_spawns, rng)
                            if ep % 3 == 0:
                                vbias = "up"
                            elif ep % 3 == 1:
                                vbias = "down"
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 1
                    else:
                        # Cotton Town diverse spawns (ep 90..179; val: 174..179)
                        sx, sy = _pick_spawn(cotton_spawns, rng)
                        if ep % 5 == 0:
                            vbias = "down"  # Occasionally walk south back into Route 1
                        st0 = sim.reset(x=sx, y=sy, facing=int(rng.integers(0, 4)))
                        spawn_zone_arr[ep] = 2
                    ground_ov, above_ov = None, None
                else:
                    # Persistent synthetic-edit episodes (ep 180..279) across ALL 3 zones!
                    # Reserve last 6 episodes (274..279) as 2 Paper + 2 Route1 + 2 Cotton held-out aug val!
                    aug_idx = ep - num_clean
                    if ep in (274, 275) or (ep < 274 and aug_idx < 20):
                        sx, sy = _pick_spawn(paper_spawns, rng)
                        focus_y = (960, 1280)
                        spawn_zone_arr[ep] = 0
                    elif ep in (276, 277) or (ep < 274 and aug_idx < 40):
                        sx, sy = _pick_spawn(route1_spawns, rng)
                        focus_y = (640, 960)
                        spawn_zone_arr[ep] = 1
                    else:
                        sx, sy = _pick_spawn(cotton_spawns, rng)
                        focus_y = (0, 640)
                        spawn_zone_arr[ep] = 2
                    ground_ov, above_ov = make_synthetic_edit_map(sim, patches, rng, focus_y_range=focus_y)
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

            if (ep + 1) % 20 == 0 or ep == 0:
                elapsed = time.perf_counter() - t_start
                fps_enc = ((ep + 1) * num_steps) / elapsed
                print(
                    f"Episode {ep+1:3d}/{num_episodes} ({'aug' if is_aug else 'cln'} z{spawn_zone_arr[ep]}) | "
                    f"elapsed={elapsed:.1f}s | throughput={fps_enc:.0f} frames/s",
                    flush=True,
                )

    latents_mm.flush()
    del latents_mm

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
        spawn_zone=spawn_zone_arr,
    )

    vae_frames_arr = np.stack(vae_frames, axis=0)
    vae_path = os.path.join(out_dir, "vae_finetune_frames.npz")
    np.savez_compressed(vae_path, frames=vae_frames_arr)

    # Zone frame distribution & cross-border transition diagnostics
    n_cotton_frames = int((y_arr < 640).sum())
    n_route1_frames = int(((y_arr >= 640) & (y_arr < 960)).sum())
    n_paper_frames = int((y_arr >= 960).sum())
    cross_pr = int((((y_arr[:, :-1] >= 960) & (y_arr[:, 1:] < 960)) | ((y_arr[:, :-1] < 960) & (y_arr[:, 1:] >= 960))).sum())
    cross_rc = int((((y_arr[:, :-1] >= 640) & (y_arr[:, 1:] < 640)) | ((y_arr[:, :-1] < 640) & (y_arr[:, 1:] >= 640))).sum())

    if expanded:
        val_eps = list(range(46, 50)) + list(range(86, 90)) + list(range(174, 180)) + list(range(274, 280))
        eval_rollout_eps = {
            "paper_clean": 48,
            "route1_clean": 88,
            "cotton_clean": 176,
            "aug": 278,
        }
    else:
        val_eps = list(range(88, 96)) + list(range(156, 160))
        eval_rollout_eps = {"clean": 90, "aug": 158}

    info = {
        "expanded_world": expanded,
        "map_stack": map_stack,
        "map_tiles_w": sim.map_tiles_w,
        "map_tiles_h": sim.map_tiles_h,
        "walkable_tiles": len(sim.walkable_spawns),
        "default_spawn_tile": list(sim.default_spawn_tile),
        "num_episodes": num_episodes,
        "num_clean": num_clean,
        "num_augmented": num_episodes - num_clean,
        "num_steps": num_steps,
        "total_frames": num_episodes * num_steps,
        "zone_frames": {
            "cotton_town": n_cotton_frames,
            "route1": n_route1_frames,
            "paper_town": n_paper_frames,
        },
        "border_crossings": {
            "paper_route1": cross_pr,
            "route1_cotton": cross_rc,
        },
        "val_eps": val_eps,
        "eval_rollout_eps": eval_rollout_eps,
        "viewport_h": sim.viewport_h,
        "viewport_w": sim.viewport_w,
        "latent_h": lh,
        "latent_w": lw,
        "step_native": sim.step_native,
        "scale": sim.scale,
        "scaling_factor": scaling_factor,
        "sd2_snapshot": snap,
        "seed": seed,
        "collision_rate": float(collided_arr.mean()),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    with open(os.path.join(out_dir, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print("DATA COLLECTION COMPLETE:", json.dumps(info, indent=2))
    print(
        f"Sizes: latents={os.path.getsize(latents_path)/1e6:.1f}MB, "
        f"meta={os.path.getsize(meta_path)/1e6:.1f}MB, "
        f"vae_frames={os.path.getsize(vae_path)/1e6:.1f}MB"
    )


if __name__ == "__main__":
    main()
