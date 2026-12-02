"""Offline Tuxemon Paper Town data collection & SD2 VAE latent encoding.

Generates 160 episodes x 300 frames = 48,000 smooth-walking frames at 384x256 (12x8 tiles, 2x pixel scale):
  - 96 clean Paper Town episodes (for base dynamics, collisions, and zero-shot start-frame generation)
  - 64 persistent world-space synthetic-edit episodes (teaches World Model to preserve arbitrary novel
    objects retrieved from Spatial Memory without reverting them back to original Paper Town assets)
  - 2,500 diverse RGB frames for GameNGen-style SD2 VAE decoder fine-tuning.

All latents are encoded with frozen Manojb/stable-diffusion-2-base VAE (fp16) and saved compactly (~590 MB).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import List, Tuple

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
) -> Tuple[np.ndarray, np.ndarray]:
    """Paint 2-5 persistent world-space visual edits onto a copy of Paper Town.

    Edits stay 100% static in world space across the entire episode so the World Model
    learns strict fidelity to z_mem when revisiting or walking around modified objects.
    """
    ground = sim.ground_rgb.copy()
    above = sim.above_rgba.copy()

    # Candidate landmark regions (buildings, pond, fenced pen, trees, grass yards) + random regions
    landmarks = [
        (112, 16, 80, 96),   # top-left house
        (256, 16, 96, 64),   # top-center house
        (464, 0, 80, 96),    # top-right red-roof house
        (96, 144, 96, 64),   # bottom-left brick house
        (256, 144, 96, 64),  # bottom-center blue Mart
        (0, 224, 160, 80),   # bottom-left water/pond
        (336, 16, 112, 64),  # top-right wooden fence pen
        (352, 144, 144, 96), # fenced yard right of Mart
    ]

    num_edits = int(rng.integers(2, 6))
    for i in range(num_edits):
        if i < 2 and rng.random() < 0.8:
            lx, ly, lw, lh = landmarks[int(rng.integers(0, len(landmarks)))]
            w = int(rng.integers(24, min(80, lw) + 1)) // 4 * 4
            h = int(rng.integers(24, min(80, lh) + 1)) // 4 * 4
            x0 = int(rng.integers(lx, max(lx + 1, lx + lw - w + 1))) // 4 * 4
            y0 = int(rng.integers(ly, max(ly + 1, ly + lh - h + 1))) // 4 * 4
        else:
            w = int(rng.integers(16, 65)) // 4 * 4
            h = int(rng.integers(16, 65)) // 4 * 4
            x0 = int(rng.integers(16, sim.map_w - w - 16)) // 4 * 4
            y0 = int(rng.integers(16, sim.map_h - h - 16)) // 4 * 4

        mode = int(rng.integers(0, 3))
        if mode == 0 and patches:
            # Tiled/resized pixel-art patch with hue/channel permutation for strong novelty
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
            # Procedural pixel-art structure (brick/castle/crystal/mushroom palette with crisp 1px dark border)
            base_col = rng.integers(30, 240, size=(3,), dtype=np.int32)
            accent_col = rng.integers(30, 240, size=(3,), dtype=np.int32)
            dark_col = np.clip(base_col - 80, 10, 255).astype(np.uint8)
            patch_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            patch_rgb[:, :] = base_col.astype(np.uint8)
            # Add pixel-art brick/roof/crystal motifs
            step_y = int(rng.choice([4, 6, 8]))
            step_x = int(rng.choice([4, 6, 8]))
            for yy in range(0, h, step_y):
                patch_rgb[yy : yy + 1, :] = dark_col
                offset = (yy // step_y) % 2 * (step_x // 2)
                for xx in range(offset, w, step_x):
                    patch_rgb[yy : min(h, yy + step_y), xx : xx + 1] = dark_col
            # Accent roof/center block
            patch_rgb[2 : h // 2, 2 : w - 2] = np.where(
                rng.random((max(1, h // 2 - 2), max(1, w - 4), 1)) < 0.75,
                accent_col.astype(np.uint8),
                dark_col,
            )
            # Crisp 1px black pixel-art outline
            patch_rgb[0, :] = 20
            patch_rgb[-1, :] = 20
            patch_rgb[:, 0] = 20
            patch_rgb[:, -1] = 20
        else:
            # Strong local recolor / inversion of existing Paper Town structure
            orig = ground[y0 : y0 + h, x0 : x0 + w].copy()
            perm = rng.permutation(3)
            patch_rgb = orig[..., perm]
            if rng.random() < 0.5:
                patch_rgb = 255 - patch_rgb

        ground[y0 : y0 + h, x0 : x0 + w] = patch_rgb
        # Clear Above-Player over the edited object so the edit is cleanly visible
        above[y0 : y0 + h, x0 : x0 + w, 3] = 0

    return ground, above


def generate_episode_actions(
    sim: PaperTownSimulator,
    start_state: SimState,
    num_steps: int,
    rng: np.random.Generator,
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
                # Short idle pause
                cur_action = ACTION_IDLE
                hold_left = int(rng.integers(2, 6))
            elif r < 0.25:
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
                # Prefer open directions for smooth long walks & exploration across the whole town
                open_dirs = []
                for a in move_actions:
                    dx, dy = ACTION_TO_DIR[a]
                    if not sim.collides(cur.x + dx * sim.step_native, cur.y + dy * sim.step_native):
                        open_dirs.append(a)
                if open_dirs:
                    cur_action = int(rng.choice(open_dirs))
                else:
                    cur_action = int(rng.choice(move_actions))
                hold_left = int(rng.integers(6, 28))

        nxt = sim.step(cur, cur_action)
        states.append(nxt)
        actions.append(cur_action)
        cur = nxt
        hold_left -= 1

        # If bumped into wall after 2+ consecutive bumps, pick a new open direction most of the time
        if cur.collided and hold_left > 2 and rng.random() < 0.65:
            hold_left = 0

    return states, actions


def main() -> None:
    t_start = time.perf_counter()
    out_dir = project_path('data/papertown_dataset')
    os.makedirs(out_dir, exist_ok=True)

    num_episodes = 160
    num_clean = 96
    num_steps = 300
    batch_size = 64
    seed = 42
    rng = np.random.default_rng(seed)

    print(f"Initializing PaperTownSimulator ({num_episodes} eps x {num_steps} steps = {num_episodes*num_steps} frames)...")
    sim = PaperTownSimulator()
    patches = load_tileset_patches(sim.assets_dir)
    print(f"Loaded {len(patches)} pixel-art patches for persistent-edit augmentation.")

    # Load frozen SD2 VAE encoder
    snapshot = pretrained_snapshot("sd2")
    snap = snapshot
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

    # Collect 2,400 diverse RGB frames for VAE decoder fine-tuning (15 frames per episode)
    vae_frames: List[np.ndarray] = []

    with torch.no_grad():
        for ep in range(num_episodes):
            is_aug = ep >= num_clean
            is_aug_arr[ep] = is_aug

            if is_aug:
                ground_ov, above_ov = make_synthetic_edit_map(sim, patches, rng)
            else:
                ground_ov, above_ov = None, None

            # Anchor first 24 clean episodes near central Paper Town spawn for crisp zero-shot start generation
            if not is_aug and ep < 24:
                base_x, base_y = 14 * 16, 9 * 16  # (224, 144)
                jitter_x = int(rng.integers(-1, 2)) * 16
                jitter_y = int(rng.integers(-1, 2)) * 16
                sx, sy = base_x + jitter_x, base_y + jitter_y
                if sim.collides(sx, sy):
                    sx, sy = base_x, base_y
                st0 = sim.reset(x=sx, y=sy, facing=FACING_DOWN)
            else:
                st0 = sim.reset(facing=int(rng.integers(0, 4)), rng=rng)

            states, actions = generate_episode_actions(sim, st0, num_steps, rng)

            # Render episode frames in chunks and VAE-encode on GPU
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

            # Sample 15 evenly spaced frames for VAE decoder fine-tuning
            for idx in np.linspace(0, num_steps - 1, 15, dtype=int):
                vae_frames.append(ep_frames[idx].copy())

            # Encode in batches on GPU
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
                    f"Episode {ep+1:3d}/{num_episodes} ({'aug' if is_aug else 'cln'}) | "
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
    )

    vae_frames_arr = np.stack(vae_frames, axis=0)  # (2400, 256, 384, 3)
    vae_path = os.path.join(out_dir, "vae_finetune_frames.npz")
    np.savez_compressed(vae_path, frames=vae_frames_arr)

    info = {
        "num_episodes": num_episodes,
        "num_clean": num_clean,
        "num_augmented": num_episodes - num_clean,
        "num_steps": num_steps,
        "total_frames": num_episodes * num_steps,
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
