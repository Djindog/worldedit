"""Gallery world-model data: random walks in the cozy gallery room (src/gallery_sim.py), SD2-VAE latents.

Every episode starts at the entrance (bottom rug, facing up) so t=0 is the reset view, and hangs 10 random pictures
in the frames. Picture pool (training only): random viewport crops of the 10 official Tuxemon towns (journey-like
snapshots), the public-domain painting tiles of core_set pieces, random colour fields. Each picture is also encoded
on its own (as the 80x48 px interior the engine will pin) -> art_latents, so training can put exactly what the engine
pins into the memory input.

Output: data/gallery_dataset/{latents.npy (E,T,4,32,48) fp16, meta.npz, art_latents.npy (E,10,4,6,10), info.json}
python -u scripts/collect_gallery_data.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from scripts.collect_data import generate_episode_actions
from src.gallery_sim import FRAMES, GallerySimulator, frame_interior_native
from src.paths import pretrained_snapshot, project_path
from src.tuxemon_sim import PaperTownSimulator

TOWNS = ["spyder_paper_town", "spyder_candy_town", "spyder_cotton_town", "spyder_leather_town", "spyder_timber_town",
         "taba_town", "azure_town", "eclipse_obsidian_town", "eclipse_crystal_town", "spyder_route1"]


class ArtPool:
    def __init__(self, sim: GallerySimulator):
        self.towns = []
        for m in TOWNS:
            try:
                s = PaperTownSimulator(map_stack=[m + ".tmx"])
            except Exception as e:  # noqa: BLE001
                print("skip town", m, e, flush=True)
                continue
            g = s.ground_rgb.astype(np.float32); a = s.above_rgba.astype(np.float32); al = a[..., 3:] / 255
            self.towns.append((g * (1 - al) + a[..., :3] * al).astype(np.uint8))
        sim._tile("core_set pieces", 0)
        sheet = sim._sheets["core_set pieces"]
        T = 16
        # public-domain paintings block (3x2 tiles each, interior without the brown border)
        self.paintings = [sheet[r * T + 3:(r + 2) * T - 3, c * T + 3:(c + 3) * T - 3, :3]
                          for r, c in ((34, 26), (36, 26), (38, 26), (36, 23), (38, 23))]

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        r = rng.random()
        if r < 0.7 and self.towns:                               # journey-like town snapshot
            town = self.towns[rng.integers(len(self.towns))]
            h, w = town.shape[:2]
            ch, cw = 128, 192
            if rng.random() < 0.3:
                ch, cw = 64, 96
            y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
            img = town[y:y + ch, x:x + cw]
            if rng.random() < 0.35:                              # tint (stand-in for Knob 1/2 re-renders)
                tint = rng.uniform(0.6, 1.3, 3)
                img = np.clip(img * tint + rng.uniform(-30, 30, 3), 0, 255).astype(np.uint8)
            return img
        if r < 0.85:
            return self.paintings[rng.integers(len(self.paintings))]
        k = int(rng.integers(2, 6))                              # smooth colour field
        return np.asarray(Image.fromarray(rng.integers(0, 255, (k, k + 1, 3), dtype=np.uint8)).resize((48, 32), Image.BICUBIC))


def interior_display(sim: GallerySimulator, ground: np.ndarray, i: int) -> np.ndarray:
    x0, y0, x1, y1 = frame_interior_native(i)
    return np.repeat(np.repeat(ground[y0:y1, x0:x1], 2, 0), 2, 1)   # 80 x 48 display px, same as the renderer


def exhibit_arts(pool):
    """Fixed pictures = the actual exhibition: top wall = our work thumbnails (manifest works_slots), display-wall
    centre = WorldEdit, the other display-wall frames (journey slots) = official Tuxemon museum paintings (core_set pieces)."""
    from src.gallery_world import load_manifest, work_thumbnail
    man = load_manifest()
    arts = [None] * len(FRAMES)
    for k, slot in enumerate(man["works_slots"]):
        arts[slot] = work_thumbnail(man["works"][k])
    free = [slot for slot in range(len(FRAMES)) if arts[slot] is None]
    for k, slot in enumerate(free):                        # official Tuxemon museum paintings
        arts[slot] = pool.paintings[(0, 1, 3, 4, 2)[k % 5]]
    return arts


def reachable_positions(sim):
    from collections import deque
    st = sim.entrance_state(); seen = {(st.x, st.y)}; q = deque([st])
    while q:
        c = q.popleft()
        for a in (1, 2, 3, 4):
            n = sim.step(c, a)
            if (n.x, n.y) not in seen:
                seen.add((n.x, n.y)); q.append(n)
    return sorted(seen)


def tour_actions(sim, st, T, rng, reach, visits):
    """Walk (BFS shortest paths) to goals drawn with weight 1/(1+visits): fills the places the random walk misses
    (upper floor, wall ends, corners). After a goal: sometimes idle, sometimes bump into the nearest obstacle."""
    from collections import deque

    def path_to(cur, goal):
        prev, q = {(cur.x, cur.y): None}, deque([cur])
        while q:
            c = q.popleft()
            if (c.x, c.y) == goal:
                acts, k = [], goal
                while prev[k] is not None:
                    k, a = prev[k]; acts.append(a)
                return acts[::-1]
            for a in (1, 2, 3, 4):
                n = sim.step(c, a)
                if (n.x, n.y) not in prev:
                    prev[(n.x, n.y)] = ((c.x, c.y), a); q.append(n)
        return []

    def path_to_unvisited(cur):
        """BFS to the NEAREST never-visited position (sweeps every corner)."""
        prev, q = {(cur.x, cur.y): None}, deque([cur])
        while q:
            c = q.popleft()
            if visits.get((c.x, c.y), 1) == 0:
                acts, k = [], (c.x, c.y)
                while prev[k] is not None:
                    k, a = prev[k]; acts.append(a)
                return acts[::-1]
            for a in (1, 2, 3, 4):
                n = sim.step(c, a)
                if (n.x, n.y) not in prev:
                    prev[(n.x, n.y)] = ((c.x, c.y), a); q.append(n)
        return None

    states, actions = [st], [0]
    while len(states) < T:
        plan = path_to_unvisited(states[-1]) if rng.random() < 0.95 else None
        if not plan:
            w = np.array([1.0 / (1 + visits[p]) ** 2 for p in reach]); w /= w.sum()
            goal = reach[rng.choice(len(reach), p=w)]
            plan = path_to(states[-1], goal)
        r = rng.random()
        if r < 0.25:
            plan += [int(rng.integers(1, 5))] * int(rng.integers(2, 7))      # bump / overshoot
        elif r < 0.35:
            plan += [0] * int(rng.integers(1, 4))                            # pause
        for a in plan:
            if len(states) >= T:
                break
            states.append(sim.step(states[-1], a)); actions.append(a)
            if (states[-1].x, states[-1].y) in visits:
                visits[(states[-1].x, states[-1].y)] += 1
    return states[:T], actions[:T]


def main() -> None:
    t0 = time.perf_counter()
    E, T, B = int(os.environ.get("EPS", "96")), int(os.environ.get("STEPS", "300")), 64
    out = project_path("data/gallery_dataset"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(int(os.environ.get("SEED", "2026")))
    sim = GallerySimulator()
    pool = ArtPool(sim)
    print("towns", len(pool.towns), "paintings", len(pool.paintings), flush=True)
    snap = pretrained_snapshot("sd2"); dev = torch.device("cuda")
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float16).to(dev).eval()
    sf = float(vae.config.scaling_factor)
    lh, lw = sim.viewport_h // 8, sim.viewport_w // 8
    lat = np.lib.format.open_memmap(os.path.join(out, "latents.npy"), mode="w+", dtype=np.float16, shape=(E, T, 4, lh, lw))
    art_lat = np.zeros((E, len(FRAMES), 4, 6, 10), np.float16)
    meta = {k: np.zeros((E, T), np.int16) for k in ("x", "y", "cam_x", "cam_y")}
    meta.update({k: np.zeros((E, T), np.uint8) for k in ("actions", "facing", "walk_step", "collided")})
    starts = np.zeros(E, bool)

    def enc(frames: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).half() / 127.5 - 1
        return (vae.encode(x).latent_dist.mode() * sf).float().cpu().numpy()

    reach = reachable_positions(sim)
    visits = {p: 0 for p in reach}
    kinds = []
    # FIXED pictures (same in every episode): the room is completely static, so the model can learn where things are
    # (each frame is also a landmark). At play time the frame interiors are hard-pinned with the exhibits anyway.
    fixed = os.environ.get("FIXED_ART", "exhibits") != "0"
    fixed_arts = exhibit_arts(pool) if os.environ.get("FIXED_ART", "exhibits") == "exhibits" else \
        [pool.sample(np.random.default_rng([77, i])) for i in range(len(FRAMES))]
    for i, art in enumerate(fixed_arts):
        Image.fromarray(np.ascontiguousarray(art)).save(os.path.join(out, f"fixed_art_{i:02d}.png"))
    with torch.no_grad():
        for ep in range(E):
            ground = sim.with_art(fixed_arts if fixed else [pool.sample(rng) for _ in FRAMES])
            art_lat[ep] = enc(np.stack([interior_display(sim, ground, i) for i in range(len(FRAMES))]))
            # 30% entrance + team random walk (reset view), 40% coverage tours (walk to the least-visited places,
            # around the display wall and under every frame), 30% random start + team random walk
            kind = ("entrance", "tour", "tour", "random", "entrance", "tour", "random", "tour", "random", "entrance")[ep % 10]
            if ep >= E - 8 and any(v == 0 for v in visits.values()):
                kind = "tour"                                    # guarantee: the last episodes sweep what is left
            start = kind == "entrance"
            st = sim.entrance_state() if start else sim.reset(rng=rng)
            starts[ep] = start
            if kind == "tour":
                states, actions = tour_actions(sim, st, T, rng, reach, visits)
            else:
                states, actions = generate_episode_actions(sim, st, T, rng)
            for s in states:
                if (s.x, s.y) in visits:
                    visits[(s.x, s.y)] += 1
            kinds.append(kind)
            frames = np.stack([sim.render(s, ground_override=ground) for s in states])
            for i in range(0, T, B):
                lat[ep, i:i + B] = enc(frames[i:i + B])
            for t, (s, a) in enumerate(zip(states, actions)):
                cx, cy = sim.get_camera(s.x, s.y)
                meta["x"][ep, t], meta["y"][ep, t], meta["cam_x"][ep, t], meta["cam_y"][ep, t] = s.x, s.y, cx, cy
                meta["actions"][ep, t], meta["facing"][ep, t] = a, s.facing
                meta["walk_step"][ep, t], meta["collided"][ep, t] = s.walk_step, s.collided
            if ep < 3:
                Image.fromarray(np.concatenate([frames[k] for k in (0, T // 3, 2 * T // 3)], 1)).save(os.path.join(out, f"preview_{ep}.png"))
            if ep % 10 == 0:
                print("episode", ep, f"{time.perf_counter() - t0:.0f}s", flush=True)
    lat.flush()
    np.save(os.path.join(out, "art_latents.npy"), art_lat)
    meta["is_augmented"] = np.zeros(E, bool)
    meta["entrance_start"] = starts
    meta["kind"] = np.array(kinds)
    unv = [p for p, v in visits.items() if v == 0]
    print("coverage: reachable", len(reach), "unvisited", len(unv), unv[:20], flush=True)
    np.savez(os.path.join(out, "meta.npz"), **meta)
    info = dict(num_episodes=E, num_steps=T, latent_h=lh, latent_w=lw, scaling_factor=sf, frames=len(FRAMES),
                room_native=[sim.map_w, sim.map_h], entrance=list(sim.entrance_state().__dict__.values())[:2],
                elapsed_sec=round(time.perf_counter() - t0, 1))
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
