"""Generate reproducible Paper Town training episodes on the reachable 4-pixel grid."""
from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts import eval_wave5_stage1_ood_stress as ood
from scripts.eval_wave6_ncc_upgrade import check_gpu
from src.tuxemon_sim import PaperTownSimulator

DATA = ROOT / "data/papertown_dataset"
SHARD = DATA / "border_ood_train_shard.npz"
MANIFEST = ROOT / "outputs/wave6/border_shard_manifest.json"
# Goal hints are projected onto the reachable graph. Rotate through nearby
# loops, with stochastic deviations, obstacle pushes and immediate recoveries.
CIRCUITS = {
    "northwest_yard": [(96, 48), (96, 16), (172, 32), (132, 48), (96, 80)],
    "north_corridor": [(204, 72), (212, 32), (252, 44), (228, 96), (204, 136)],
    "west_shore": [(80, 144), (40, 140), (40, 204), (80, 216), (76, 164)],
    "west_bridge": [(80, 216), (64, 256), (48, 216), (48, 164), (80, 204)],
    "south_pickets": [(164, 228), (176, 272), (160, 252), (112, 240), (172, 216)],
    "east_road": [(496, 108), (528, 112), (528, 96), (512, 80), (472, 96)],
    "shop_and_fence": [(196, 144), (196, 208), (232, 220), (236, 164)],
    "southeast_inlet": [(376, 208), (376, 144), (428, 160), (468, 216), (408, 224)],
}


def reachable_graph(sim):
    graph = {}
    queue = deque(sim.walkable_spawns)
    while queue:
        p = queue.popleft()
        if p in graph:
            continue
        edges = {}
        for action, (dx, dy) in ood.DIR.items():
            dest = p[0] + 4 * dx, p[1] + 4 * dy
            if not sim.collides(*dest):
                edges[action] = dest
                if dest not in graph:
                    queue.append(dest)
        graph[p] = edges
    return graph


def windows(tape):
    return {tape[i:i + 16] for i in range(len(tape) - 15)}


def reference_index(sim):
    with np.load(DATA / "meta.npz") as archive:
        actions = archive["actions"]
        assert actions.shape == (160, 300)
    tapes = [row.astype(np.uint8).tobytes() for row in actions]
    routes = list(ood.trajectories(sim))
    assert len(routes) == 6
    for _, _, actions in routes:
        tapes.extend([bytes(actions), bytes(3) + bytes(actions)])
    return {sha256(a).hexdigest() for a in tapes}, set.union(*(windows(a) for a in tapes))


def manhattan(p, q):
    return abs(p[0] - q[0]) + abs(p[1] - q[1])


def make_episode(sim, graph, distances, seed, attempt, forbidden):
    rng = np.random.default_rng([seed, attempt])
    name = list(CIRCUITS)[(seed - 6000) % len(CIRCUITS)]
    hints = CIRCUITS[name]
    goals = [min(graph, key=lambda p: manhattan(p, (x, y)))
             for x, y in np.asarray(hints) + 4 * rng.integers(-2, 3, (len(hints), 2))]
    # Include the actual easternmost road on every east circuit.
    if name == "east_road":
        goals[1] = (528, 112)
    centered = [p for p in sim.walkable_spawns if sim.get_camera(*p) == (p[0]-88, p[1]-56)]
    start = sorted(centered, key=lambda p: manhattan(p, goals[0]))[rng.integers(4)]
    state = sim.reset(*start)
    states, actions = [state] * 3, [ood.IDLE] * 3
    goal_idx = 0
    while len(actions) < 123:
        p = state.x, state.y
        if p == goals[goal_idx]:
            goal_idx = (goal_idx + 1) % len(goals)
        distance = distances(goals[goal_idx])
        allowed = [a for a in ood.DIR if bytes(actions[-15:] + [a]) not in forbidden]
        if state.collided:
            allowed = [a for a in allowed if a in graph[p]]
        if not allowed:
            return None
        weights = []
        for a in allowed:
            dest = graph[p].get(a)
            if dest is None:
                weight = 0.65
            elif distance[dest] < distance[p]:
                weight = 9.0
            else:
                weight = 0.9
            weights.append(weight)
        action = int(rng.choice(allowed, p=np.array(weights) / sum(weights)))
        state = sim.step(state, action)
        states.append(state)
        actions.append(action)
    return name, states, bytes(actions)


def breakdown(poses, collided, xmax, ymax):
    d = np.diff(poses[2:], axis=0) // 4
    scroll = (d[:, :2] != 0).any(axis=1)
    moving = (d[:, 2:] != 0).any(axis=1)
    prev = poses[2:-1]
    off = ((prev[:, 2:] - prev[:, :2]) != [88, 56]).any(axis=1)
    previous_scroll = np.r_[False, scroll[:-1]]
    cx, cy = poses[3:, :2].T
    return {k: int(mask.sum()) for k, mask in dict(
        border_moves=~scroll & moving, border_exits=~previous_scroll & scroll,
        border_entries=previous_scroll & ~scroll & moving, collisions=collided[3:],
        post_collision_moves=collided[2:-1] & moving, off_center_scrolls=off & scroll,
        off_center_down_scrolls=off & (d[:, 1] == 1), down_scrolls=d[:, 1] == 1,
        west_edge_moves=(cx == 0) & moving, north_edge_moves=(cy == 0) & moving,
        east_reachable_edge_moves=(cx == xmax) & moving, south_edge_moves=(cy == ymax) & moving,
    ).items()}


@torch.inference_mode()
def main():
    if shutil.disk_usage(DATA).free <= 2 * 1024**3 + 64 * 1024**2:
        raise OSError("Insufficient free space for local shard")
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    graph = reachable_graph(sim)
    xmax, ymax = np.max([sim.get_camera(*p) for p in graph], axis=0).tolist()

    @lru_cache(maxsize=32)
    def distances(goal):
        d, queue = {goal: 0}, deque([goal])
        while queue:
            p = queue.popleft()
            for q in graph[p].values():
                if q not in d:
                    d[q] = d[p] + 1
                    queue.append(q)
        return d

    hashes, forbidden = reference_index(sim)
    used = set()
    records, per_episode, totals = {}, [], Counter()
    poses_all, actions_all, collisions_all = [], [], []
    for seed in range(6000, 6032):
        for attempt in range(1000):
            candidate = make_episode(sim, graph, distances, seed, attempt, forbidden)
            if candidate is None:
                continue
            name, states, tape = candidate
            digests = {sha256(a).hexdigest() for a in (tape, tape[3:])}
            if digests.isdisjoint(hashes | used) and windows(tape).isdisjoint(forbidden):
                break
        else:
            raise RuntimeError(f"Exhausted retries for seed {seed}")
        used.update(digests)
        poses = np.array([(*sim.get_camera(s.x, s.y), s.x, s.y) for s in states], dtype=np.int16)
        collided = np.array([s.collided for s in states], dtype=bool)
        assert not (poses % 4).any() and np.abs(np.diff(poses, axis=0)).max() <= 4
        assert (poses[:3] == poses[0]).all() and (poses[0, 2:] - poses[0, :2] == [88, 56]).all()
        counts = breakdown(poses, collided, xmax, ymax)
        totals.update(counts)
        per_episode.append(dict(seed=seed, retry=attempt, circuit=name, start=poses[0, 2:].tolist(),
                                action_sha256=sha256(tape).hexdigest(), scored_sha256=sha256(tape[3:]).hexdigest(),
                                transitions=counts))
        poses_all.append(poses)
        collisions_all.append(collided)
        actions_all.append(np.frombuffer(tape, np.uint8))
        records[seed] = dict(frames=np.stack([sim.render(s) for s in states]))
    assert all(totals.values()), totals
    print("Audited tapes and reachable coverage", totals, flush=True)
    check_gpu()
    assert ood.SCALE == 0.18215
    ood.encode_offline(records, ood.pretrained_snapshot("sd2"))
    z = np.stack([row["gt"].numpy() for row in records.values()])
    assert z.shape == (32, 123, 4, 32, 48) and z.dtype == np.float16 and np.isfinite(z).all()
    audit = dict(archive_episodes=160, ood_routes=6, unique_reference_16mers=len(forbidden),
                 full_hash_matches=0, matching_16mers=0, audited_windows=32 * (123 - 15),
                 leak_audit_passed=True, seed_actions=[0]*3, per_episode=per_episode)
    coords = dict(zip(ood.POSE, np.stack(poses_all).transpose(2, 0, 1)))
    np.savez(SHARD, latents=z, actions=np.stack(actions_all), collided=np.stack(collisions_all),
             **coords, audit=json.dumps(audit))
    manifest = dict(**audit, shape=list(z.shape), dtype=str(z.dtype), finite=True, grid_px=4,
                    scaling_factor=ood.SCALE, encoder="SD2 fp16 posterior mode", bytes=SHARD.stat().st_size,
                    shard_sha256=sha256(SHARD.read_bytes()).hexdigest(), transitions=dict(totals),
                    max_camera_reachable=[xmax, ymax], max_camera_clamp=[sim.map_w - sim.viewport_w_native,
                                                                         sim.map_h - sim.viewport_h_native])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
