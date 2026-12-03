"""Collect shared Paper Town walks across the 24 Strategy C maps."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_strategy_c_maps import build_themes
from src.paths import pretrained_snapshot
from src.tuxemon_sim import ACTION_IDLE, ACTION_TO_DIR, PaperTownSimulator

DATA = ROOT / "data/strategy_c_dataset"


def player_box(state, camera):
    px, py = state.x - camera[0], state.y - camera[1] - 16
    return (max(0, px // 4), max(0, py // 4),
            min(48, (px + 19) // 4), min(32, (py + 35) // 4))


def load_maps(directory, sim, check):
    expected = list(build_themes())
    manifest = directory / "themes_meta.json"
    missing = [k for k in expected if not (directory / f"{k}_ground.npy").exists()]
    if manifest.exists() or not (check and missing):
        keys = list(json.loads(manifest.read_text())["themes"])
        if keys != expected or keys[0] != "original":
            raise ValueError(f"Unexpected theme order or membership in {manifest}: {keys}")
    else:
        keys = expected
    maps = []
    for i, key in enumerate(keys):
        path = directory / f"{key}_ground.npy"
        if check and key in missing:
            ground = np.bitwise_xor(sim.ground_rgb, np.uint8(i))
        else:
            ground = np.load(path, mmap_mode="r")
        if ground.shape != sim.ground_rgb.shape or ground.dtype != np.uint8:
            raise ValueError(f"Invalid RGB map {path}: {ground.shape}, {ground.dtype}")
        maps.append(ground)
    if check and missing:
        print(f"Using {len(missing)} in-memory placeholder maps.")
    return keys, maps


def trajectories(sim, count, length, rng):
    # Check every sub-tile step, including transitions past thin collision boxes.
    points = list(sim.walkable_spawns)
    graph = {p: [] for p in points}
    for (x, y), edges in graph.items():
        for action, (dx, dy) in ACTION_TO_DIR.items():
            dest = x + 16 * dx, y + 16 * dy
            if action and dest in graph and all(
                not sim.collides(x + dx * d, y + dy * d) for d in (4, 8, 12, 16)
            ):
                edges.append((action, dest))
        rng.shuffle(edges)
    visited, starts, episodes, actions = set(), [], [], []
    for ep in range(count):
        choices = [p for p in points if p not in visited] or points
        rng.shuffle(choices)
        start = max(choices, key=lambda p: min(
            ((p[0]-x)**2 + (p[1]-y)**2 for x, y in starts), default=0))
        starts.append(start)
        state = sim.reset(*start, facing=int(rng.integers(4)))
        states, acts = [state], [ACTION_IDLE]
        used = set()
        while len(states) < length:
            pos = state.x, state.y
            visited.add(pos)
            used.add(pos)
            # Occasionally demonstrate a real blocked move, then resume walking.
            blocked = [a for a, (dx, dy) in ACTION_TO_DIR.items() if a and
                       sim.collides(state.x + 4*dx, state.y + 4*dy)]
            if blocked and rng.random() < .32:
                a = int(rng.choice(blocked))
                state = sim.step(state, a)
                states.append(state)
                acts.append(a)
            # Find a shortest route to fresh tiles. Prefer a straight continuation.
            queue, parents = deque([pos]), {pos: None}
            target = None
            while queue:
                p = queue.popleft()
                if p not in visited or (len(visited) == len(points) and p not in used):
                    target = p
                    break
                for a, q in sorted(graph[p], key=lambda edge: edge[0] != acts[-1]):
                    if q not in parents:
                        parents[q] = (p, a)
                        queue.append(q)
            if target is None:
                a = int(rng.choice([a for a, _ in graph[pos]] or [ACTION_IDLE]))
            else:
                while parents[target][0] != pos:
                    target = parents[target][0]
                a = parents[target][1]
            for _ in range(min(4, length - len(states))):
                state = sim.step(state, a)
                states.append(state)
                acts.append(a)
                tile = (state.x, state.y)
                if tile in graph:
                    visited.add(tile)
        episodes.append(states)
        actions.append(acts)
    return episodes, np.asarray(actions, dtype=np.uint8)


def pose_metadata(sim, episodes, actions):
    meta = {"actions": actions}
    for name in ("x", "y", "facing", "walk_step", "collided"):
        meta[name] = np.array([[getattr(s, name) for s in ep] for ep in episodes],
                              dtype=np.int16 if name in ("x", "y") else np.uint8)
    cams = [[sim.get_camera(s.x, s.y) for s in ep] for ep in episodes]
    meta["cam_x"], meta["cam_y"] = np.array(cams, dtype=np.int16).transpose(2, 0, 1)
    meta["player_box"] = np.array([[player_box(s, c) for s, c in zip(ep, cameras)]
                                   for ep, cameras in zip(episodes, cams)], dtype=np.uint8)
    meta["val_eps"] = np.array([i for i in (22, 23) if i < len(episodes)], dtype=np.int32)
    return meta


def load_sd2():
    import torch
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(pretrained_snapshot("sd2"), subfolder="vae",
                                        torch_dtype=torch.float16)
    if not np.isclose(vae.config.scaling_factor, 0.18215):
        raise ValueError("Unexpected SD2 VAE scaling factor")
    return vae.requires_grad_(False).eval().to("cuda")


def encode(vae, frames):
    import torch

    with torch.inference_mode():
        rgb = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).to("cuda", torch.float16)
        z = (vae.encode(rgb / 127.5 - 1).latent_dist.mode() * 0.18215).cpu().numpy()
    assert z.shape == (len(frames), 4, 32, 48) and z.dtype == np.float16
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite SD2 latent")
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps-dir", type=Path, default=DATA / "maps_24")
    parser.add_argument("--out-dir", type=Path, default=DATA)
    parser.add_argument("--num-trajs", type=int, default=24)
    parser.add_argument("--num-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    if min(args.num_trajs, args.num_steps, args.batch_size) < 1:
        parser.error("Counts must be positive")
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    keys, maps = load_maps(args.maps_dir, sim, args.check_cpu)
    episodes, actions = trajectories(sim, args.num_trajs, args.num_steps, np.random.default_rng(args.seed))
    meta = dict(theme_keys=np.array(keys), **pose_metadata(sim, episodes, actions))
    poses = [s for ep in episodes for s in ep]
    zero_above = np.zeros_like(sim.above_rgba)
    samples = np.linspace(0, len(poses)-1, min(60, len(poses)), dtype=int)
    if args.check_cpu:
        seen = {(s.x, s.y) for s in poses}
        covered = sum(p in seen for p in sim.walkable_spawns)
        assert all(not sim.collides(s.x, s.y) for s in poses)
        if (args.num_trajs, args.num_steps) == (24, 120):
            assert covered == len(sim.walkable_spawns)
            assert set(meta["facing"].flat) == set(meta["walk_step"].flat) == set(range(4))
            assert meta["collided"].any() and meta["val_eps"].tolist() == [22, 23]
        for i, ground in enumerate(maps):
            frame = sim.render(poses[i % len(poses)], ground, zero_above if i else sim.above_rgba)
            assert frame.shape == (256, 384, 3) and frame.dtype == np.uint8
        boxes = meta["player_box"]
        assert boxes.shape == (*actions.shape, 4) and (boxes[..., :2] < boxes[..., 2:]).all()
        assert (boxes[..., 2:] <= [48, 32]).all()
        print(f"OK: {len(keys)} themes, {len(poses)} poses, {covered}/{len(sim.walkable_spawns)} walkable spawns.")
        return

    vae = load_sd2()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as tmp:
        stage = Path(tmp)
        lat = np.lib.format.open_memmap(stage / "traj_latents.npy", "w+", np.float16,
                                        shape=(24, *actions.shape, 4, 32, 48))
        rgb = np.empty((24, len(samples), 256, 384, 3), np.uint8)
        for i, ground in enumerate(maps):
            flat = lat[i].reshape(len(poses), 4, 32, 48)
            for j in range(0, len(poses), args.batch_size):
                frames = [sim.render(s, ground, sim.above_rgba if i == 0 else zero_above)
                          for s in poses[j:j + args.batch_size]]
                flat[j:j+len(frames)] = encode(vae, frames)
                for k in np.flatnonzero((samples >= j) & (samples < j + len(frames))):
                    rgb[i, k] = frames[samples[k]-j]
            print(f"Encoded {keys[i]}", flush=True)
        lat.flush()
        np.savez(stage / "traj_meta.npz", **meta)
        np.savez(stage / "vae_rgb_24themes.npz", frames=rgb.reshape(-1, 256, 384, 3))
        for path in stage.iterdir():
            path.replace(args.out_dir / path.name)


if __name__ == "__main__":
    main()
