"""Generate and leakage-audit targeted 4-pixel Paper Town border transitions."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts import eval_wave5_stage1_ood_stress as ood
from scripts.eval_wave6_ncc_upgrade import check_gpu
from scripts.generate_stage1_border_shard import breakdown, reachable_graph, windows
from src.tuxemon_sim import PaperTownSimulator

DATA = ROOT / "data/papertown_dataset"
SHARD = DATA / "north_border_exit_shard.npz"
MANIFEST = ROOT / "outputs/stage1_north_fix/north_shard_manifest.json"
IDLE, U, D, L, R = ood.IDLE, ood.U, ood.D, ood.L, ood.R
HISTORIES = ((8, 9, 10), (9, 9, 10), (9, 10, 10), (10, 10, 10))
MINIMUMS = dict(north_exit=150, north_exit_x224=20, north_exit_stationary_hist=40,
                down_collisions=40, south_exit=20, west_exit=10, off_center_down_scrolls=40)


def digest(tape):
    return sha256(tape).hexdigest()


def reference_index(sim):
    hashes, forbidden = set(), set()

    def include(tape):
        for version in (tape, tape[3:]):
            hashes.add(digest(version))
            forbidden.update(windows(version))

    for filename, shape in (("meta.npz", (160, 300)), ("border_ood_train_shard.npz", (32, 123))):
        with np.load(DATA / filename) as archive:
            actions = archive["actions"]
            assert actions.shape == shape and np.isin(actions, range(5)).all()
            for row in actions:
                include(row.astype(np.uint8).tobytes())
    routes = list(ood.trajectories(sim))
    assert len(routes) == 6
    for _, _, actions in routes:
        assert len(actions) == 120
        include(bytes([IDLE] * 3 + actions))
    return hashes, forbidden


class RetryRoute(Exception):
    """The requested movement cannot follow this particular action prefix."""


class Route:
    def __init__(self, sim, start, rng, forbidden):
        assert not sim.collides(*start) and sim.get_camera(*start) == (start[0]-88, start[1]-56)
        self.sim = sim
        self.rng = rng
        self.forbidden = forbidden
        self.states = [sim.reset(*start)] * 3
        self.actions = bytearray([IDLE] * 3)

    @property
    def position(self):
        state = self.states[-1]
        return state.x, state.y

    def novel(self, suffix):
        return windows(bytes(self.actions[-15:]) + bytes(suffix)).isdisjoint(self.forbidden)

    def append(self, actions):
        for action in actions:
            self.states.append(self.sim.step(self.states[-1], action))
            self.actions.append(action)

    def step(self, action):
        # Break up straight runs. A blocked lateral tap or idle can also
        # disambiguate a reference suffix without changing the planned path.
        if self.actions[-11:] == bytes([action])*11 or not self.novel([action]):
            x, y = self.position
            pauses = [[IDLE], [IDLE, IDLE]]
            for a, back in ((L, R), (R, L)):
                nx = x + ood.DIR[a][0] * 4
                pauses.append([a] if self.sim.collides(nx, y) else [a, back])
            self.rng.shuffle(pauses)
            for pause in pauses:
                if self.novel(pause + [action]):
                    self.append(pause)
                    break
            else:
                raise RetryRoute
        self.append([action])

    def go(self, x, y):
        for action in ood.path_to(self.sim, self.position, (x, y)):
            self.step(action)
        assert self.position == (x, y)

    def north_exit(self, x, history, end_y):
        """Approach from vy=8 and keep the camera advancing every step to end_y."""
        self.go(x, 48)
        # A lateral tap at the same sprite height provides a second kind of
        # stationary vertical history. Stay in the selected exit column.
        pause = [IDLE] * (3 - len(set(history)))
        pause_y = 52 if history == HISTORIES[1] else 56
        if pause and self.rng.integers(2):
            for a in self.rng.permutation([L, R]):
                if self.sim.collides(x + 4 * ood.DIR[a][0], pause_y):
                    pause[-1] = int(a)
                    break
        steps = [D, *pause, D] if pause_y == 52 else [D, D, *pause]
        steps += [D] * ((end_y - 56) // 4)
        # Search short, position-preserving prefixes before committing the
        # uninterrupted exit. All cells from y=48 to end_y must be open.
        for _ in range(32):
            prefix = []
            for _ in range(self.rng.integers(1, 4)):
                a = int(self.rng.choice([IDLE, L, R]))
                prefix.append(a)
                if a != IDLE and not self.sim.collides(x + 4 * ood.DIR[a][0], 48):
                    prefix.append(R if a == L else L)
            if self.novel(prefix + steps):
                self.append(prefix + steps)
                assert self.position == (x, end_y)
                return
        raise RetryRoute


def deep_route(route, x, number):
    for lap in range(2):
        route.go(x, 16)
        for _ in range(route.rng.integers(1, 4)):
            route.step(U)
            assert route.states[-1].collided
        route.north_exit(x, HISTORIES[(number + lap) % 4], 96)
        route.go(x, int(route.rng.choice([96, 100, 104])))
    assert len(route.actions) <= 123
    route.go(x, 64)
    shallow_crossings(route, x)


def shallow_crossings(route, x):
    # Vary the approach height and dwell time on both sides of the clamp.
    while len(route.actions) < 123:
        route.go(x, int(route.rng.choice([48, 52, 56])))
        for _ in range(route.rng.integers(3)):
            route.step(IDLE)
        route.go(x, int(route.rng.choice([60, 64])))


def zigzag_route(route, x, exit_x):
    route.north_exit(exit_x, HISTORIES[route.rng.integers(4)], 64)
    roof_x = int(route.rng.choice(range(160, 192, 4)))
    route.go(exit_x, 48)
    route.go(roof_x, 48)
    for _ in range(route.rng.integers(3, 6)):
        route.step(D)
        assert route.states[-1].collided
    fence_x = min(176, roof_x)
    route.go(fence_x, 16)
    route.step(U)
    route.go(fence_x, 32)
    route.go(x, 32)
    route.north_exit(x, HISTORIES[route.rng.integers(4)], 96)
    if len(route.actions) > 123:
        raise RetryRoute
    shallow_crossings(route, x)


def west_south_route(route):
    west_x = int(route.rng.choice(range(40, 81, 4)))
    route.go(west_x, 208)
    route.go(west_x, int(route.rng.choice(range(148, 181, 4))))
    route.go(west_x, 216)
    south_x = int(route.rng.choice(range(160, 177, 4)))
    route.go(south_x, 216)
    while len(route.actions) < 123:
        route.go(south_x, int(route.rng.choice([264, 268, 272])))
        route.go(south_x, int(route.rng.choice([232, 236, 240])))


def transition_counts(poses, actions, collided, xmax, ymax):
    counts = breakdown(poses, collided, xmax, ymax)
    cx, cy, x, y = poses.T
    dcx, dcy = np.diff(poses[2:, :2], axis=0).T // 4
    prev = slice(2, -1)
    north = (cy[prev] == 0) & (dcy == 1)
    vy = (y - cy - 16) // 4
    histories = np.lib.stride_tricks.sliding_window_view(vy[:-1], 3)
    masks = dict(north_exit=north, north_exit_x224=north & (x[prev] >= 216) & (x[prev] <= 232),
                 north_exit_stationary_hist=north & (histories != HISTORIES[0]).any(axis=1),
                 down_collisions=(actions[3:] == D) & collided[3:],
                 south_exit=(cy[prev] == ymax) & (dcy == -1),
                 west_exit=(cx[prev] == 0) & (dcx == 1),
                 west_off_center_up_scrolls=(cx[prev] == 0) & (x[prev] < 88) & (dcy == -1),
                 west_off_center_down_scrolls=(cx[prev] == 0) & (x[prev] < 88) & (dcy == 1))
    for history in HISTORIES:
        masks["north_exit_hist_" + "_".join(map(str, history))] = north & (histories == history).all(axis=1)
    for column in (96, *range(192, 241, 4)):
        masks[f"north_exit_column_{column}"] = north & (x[prev] == column)
    counts.update({key: int(mask.sum()) for key, mask in masks.items()})
    return counts


def make_episode(sim, seed, attempt, forbidden, xmax, ymax):
    idx = seed - 7000
    rng = np.random.default_rng([seed, attempt])
    if idx % 4 < 2:
        number = 2 * (idx // 4) + idx % 4
        # The northwest lane and all straight central lanes that reach y=96.
        x = (96, *range(208, 241, 4))[number % 10]
        start = x, int(rng.choice([60, 64, 68]))
        circuit = "north_corridor"
    elif idx % 4 == 2:
        x = int(rng.choice(range(208, 241, 4)))
        start = x, int(rng.choice([60, 64, 68]))
        circuit = "northwest_zigzag"
    else:
        start = int(rng.choice([88, 92, 96, 100])), 208
        circuit = "west_shore_south_pickets"

    route = Route(sim, start, rng, forbidden)
    if circuit == "north_corridor":
        deep_route(route, x, number)
    elif circuit == "northwest_zigzag":
        zigzag_route(route, x, 192 + 4 * ((idx // 4) % 13))
    else:
        west_south_route(route)
    states = route.states[:123]
    tape = bytes(route.actions[:123])
    actions = np.frombuffer(tape, np.uint8)
    poses = np.array([(*sim.get_camera(s.x, s.y), s.x, s.y) for s in states], dtype=np.int16)
    collided = np.array([s.collided for s in states])
    assert poses.shape == (123, 4) and tape[:3] == bytes(3)
    assert (poses % 4 == 0).all() and np.abs(np.diff(poses, axis=0)).max() <= 4
    assert (poses[:3] == poses[0]).all() and tuple(poses[0, 2:] - poses[0, :2]) == (88, 56)
    counts = transition_counts(poses, actions, collided, xmax, ymax)
    if circuit == "north_corridor":
        # Check completed dips in the saved 123 frames, including the fence
        # push and the uninterrupted 0,4,...,40 scroll after each touch.
        cam_y, y = poses[:, 1], poses[:, 3]
        touches = np.flatnonzero((y[1:] == 16) & (y[:-1] > 16)) + 1
        assert len(touches) == 2
        for begin, end in zip(touches, [touches[1], len(y)]):
            push = (actions[begin:end] == U) & collided[begin:end] & (y[begin:end] == 16)
            scrolls = np.lib.stride_tricks.sliding_window_view(cam_y[begin:end], 11)
            assert push.any() and (scrolls == np.arange(0, 41, 4)).all(axis=1).any()
    elif circuit == "northwest_zigzag":
        assert counts["down_collisions"] >= 3 and counts["north_exit"] >= 1
    elif circuit == "west_shore_south_pickets":
        assert all(counts[k] for k in ("west_off_center_up_scrolls", "west_off_center_down_scrolls",
                                       "west_exit", "south_exit"))
    return circuit, states, tape, poses, collided, counts


def check_disk():
    if shutil.disk_usage(DATA).free <= 2 * 1024**3 + 256 * 1024**2:
        raise OSError("Need more than 2 GiB + 256 MiB free for the north shard")


def generate(sim):
    graph = reachable_graph(sim)
    xmax, ymax = np.max([sim.get_camera(*p) for p in graph], axis=0).tolist()
    hashes, forbidden = reference_index(sim)
    pure_runs = {name: bytes([a])*16 in forbidden for name, a in (("U", U), ("D", D))}
    print("Reference 16-mers:", len(forbidden), "pure runs:", pure_runs, flush=True)
    per_episode, poses_all, collisions_all, actions_all = [], [], [], []
    records, used, totals = {}, set(), Counter()
    full_matches = matching_windows = 0
    for seed in range(7000, 7064):
        for attempt in range(1000):
            try:
                circuit, states, tape, poses, collided, counts = make_episode(
                    sim, seed, attempt, forbidden, xmax, ymax)
            except RetryRoute:
                continue
            digests = {digest(tape), digest(tape[3:])}
            if used.isdisjoint(digests):
                break
        else:
            raise RuntimeError(f"Exhausted route attempts for {seed}")
        used.update(digests)
        # Audit every position independently of the suffix checks in the planner.
        full_matches += len(digests & hashes)
        matching_windows += sum(tape[i:i+16] in forbidden for i in range(len(tape)-15))
        totals.update(counts)
        per_episode.append(dict(seed=seed, retry=attempt, circuit=circuit, start=poses[0, 2:].tolist(),
                                action_sha256=digest(tape), scored_sha256=digest(tape[3:]), transitions=counts))
        actions_all.append(np.frombuffer(tape, np.uint8))
        poses_all.append(poses)
        collisions_all.append(collided)
        records[seed] = dict(states=states)
    passed = full_matches == matching_windows == 0
    assert passed and len(used) == 128
    for key, minimum in MINIMUMS.items():
        assert totals[key] >= minimum, (key, totals[key], minimum)
    assert all(v > 0 for k, v in totals.items() if k.startswith(("north_exit_hist_", "north_exit_column_")))
    audit = dict(archive_episodes=160, w6_border_shard_episodes=32, ood_routes=6,
                 unique_reference_16mers=len(forbidden), forbidden_pure_16mers=pure_runs,
                 audited_windows=64*(123-15), full_hash_matches=full_matches, matching_16mers=matching_windows,
                 leak_audit_passed=passed, seed_actions=[IDLE]*3, per_episode=per_episode)
    coords = dict(zip(ood.POSE, np.stack(poses_all).transpose(2, 0, 1)))
    arrays = dict(actions=np.stack(actions_all), collided=np.stack(collisions_all), **coords)
    return records, arrays, audit, dict(totals), [xmax, ymax]


@torch.inference_mode()
def main():
    check_gpu()
    check_disk()
    assert ood.SCALE == 0.18215
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    records, arrays, audit, totals, limits = generate(sim)
    print("Routes audited. Rendering 7,872 frames.", flush=True)
    for row in records.values():
        row["frames"] = np.stack([sim.render(s) for s in row.pop("states")])
    check_gpu()
    ood.encode_offline(records, ood.pretrained_snapshot("sd2"))
    z = np.stack([row["gt"].numpy() for row in records.values()])
    assert z.shape == (64, 123, 4, 32, 48) and z.dtype == np.float16 and np.isfinite(z).all()
    check_disk()
    shard_hash = sha256()
    with NamedTemporaryFile(dir=DATA, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("w+b") as out:
            np.savez(out, latents=z, **arrays, audit=json.dumps(audit))
            shard_size = out.tell()
            out.seek(0)
            for chunk in iter(lambda: out.read(4 << 20), b""):
                shard_hash.update(chunk)
        tmp_path.replace(SHARD)
    finally:
        tmp_path.unlink(missing_ok=True)
    manifest = dict(**audit, transitions=totals, shape=list(z.shape), dtype=str(z.dtype), finite=True,
                    grid_px=4, scaling_factor=ood.SCALE, encoder="SD2 fp16 posterior mode",
                    bytes=shard_size, shard_sha256=shard_hash.hexdigest(), max_camera_reachable=limits,
                    max_camera_clamp=[sim.map_w-sim.viewport_w_native, sim.map_h-sim.viewport_h_native],
                    corridor_note="At x=528 the disconnected north pocket ends at y=64. "
                                  "All deep routes use connected lanes that reach y=96.")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=MANIFEST.parent, delete=False) as tmp:
        tmp.write(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    Path(tmp.name).replace(MANIFEST)
    print(json.dumps(manifest["transitions"], indent=2), flush=True)


if __name__ == "__main__":
    main()
