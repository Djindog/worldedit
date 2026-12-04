"""Wave 5 offline Paper Town stress benchmark. Frame 0 is reset, frames 0..2 seed the rollout."""
from collections import Counter, deque
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_stage1_no_odom import DTYPE, SCALE, TIMES as NATIVE_TIMES, decode
from scripts.train_stage1_papertown_no_odom import load_vae
from src.latent_ncc import gt_delta, two_pass_step
from src.paths import pretrained_snapshot
from src.spatial_memory import SpatialMemoryBank
from src.world_model import EditableWorldModel

TIMES = range(3, 123)
STRIP_TIMES = (3, 30, 60, 90, 120)
POSE = ("cam_x", "cam_y", "x", "y")
OUT = ROOT / "outputs/wave5"
CKPT = ROOT / "checkpoints/world_model/world_model_papertown_ncc_mem.pt"
IDLE, U, D, L, R = range(5)  # Paper Town action vocabulary
DIR = {U: (0, -1), D: (0, 1), L: (-1, 0), R: (1, 0)}
ZERO = (0, 0, 0, 0)
INFERENCE = dict(use_memory=True, probe_steps=1, eps=0.01, protect=True)


def runs(spec):
    """Expand map-native directional runs, e.g. U4 is four 4-pixel steps up."""
    return [dict(U=U, D=D, L=L, R=R)[token[0]]
            for token in spec.split() for _ in range(int(token[1:]))]


def path_to(sim, start, goal):
    queue = deque([start])
    parent = {start: None}
    while queue:
        point = queue.popleft()
        if point == goal:
            path = []
            while point != start:
                point, action = parent[point]
                path.append(action)
            return path[::-1]
        for action, (dx, dy) in DIR.items():
            dest = point[0] + 4 * dx, point[1] + 4 * dy
            if dest not in parent and not sim.collides(*dest):
                parent[dest] = point, action
                queue.append(dest)
    raise ValueError(f"Unreachable waypoint {goal}")


def wall_rams(sim, start):
    # Southern pickets, pond shore, and the west and north faces of the shop.
    position = start
    actions = []
    for goal, push, reverse in [
        ((192, 224), D, U), ((80, 224), D, U), ((80, 176), R, L),
        ((96, 144), D, U), ((80, 160), R, L), ((96, 144), D, U),
    ]:
        actions.extend(path_to(sim, position, goal))
        st = sim.reset(*goal)
        for _ in range(4):
            st = sim.step(st, push)
            assert st.collided
            actions.append(push)
        st = sim.step(st, reverse)
        assert st.moving
        actions.append(reverse)
        position = st.x, st.y
    # Finish by walking the remaining distance along the west road.
    tail = path_to(sim, position, (32, 224))
    assert len(actions) <= len(TIMES) <= len(actions) + len(tail)
    return (actions + tail)[:len(TIMES)]


def exploratory_walk(sim, start):
    rng = np.random.default_rng(5206)
    state = sim.reset(*start)
    visits = Counter({start: 1})
    actions = []
    while len(actions) < len(TIMES):
        options = list(DIR)
        if rng.random() < 0.68:
            costs = []
            for action in options:
                nxt = sim.step(state, action)
                costs.append(visits[nxt.x, nxt.y] + 2 * nxt.collided)
            options = [a for a, cost in zip(options, costs) if cost == min(costs)]
        action = int(rng.choice(options))
        for _ in range(min(int(rng.integers(1, 7)), len(TIMES) - len(actions))):
            state = sim.step(state, action)
            visits[state.x, state.y] += 1
            actions.append(action)
    return actions


def trajectories(sim):
    yield "wall_ram_sequence", (192, 224), wall_rams(sim, (192, 224))
    # North wall, west approach, southern bridge, then east into scrolling.
    yield "border_corners_loop", (96, 64), runs(
        "U13 D24 L8 D4 L8 D24 R8 D9 U12 R7 U1 L1 D1")
    # Two lobes touching at (208,80). Each circuit passes (224,144), the
    # canonical central road spawn. The first includes two house-wall pushes.
    yield "double_figure_eight", (224, 80), runs(
        "D16 L4 U16 L4 L2 U7 R4 D7 R4 D16 L4 U16 L1 U7 R1 D7 R4")
    # Weave north past the house/sign, skirt the northern fence and pines,
    # then turn back into town. Each input run lasts one or two steps.
    zig = (runs("U2 L2 U2 R2") * 2 + runs("U1 L2 D1 L2") * 7
           + runs("D1 R2 U1 R2") * 7 + runs("D2 R1 D2 L1") * 3
           + runs("D1 R1"))
    yield "zigzag_obstacles", (192, 80), zig
    # Walk the shoreline west to the bridge, then the southern channel
    # by the pickets, returning around the narrow southeastern inlet.
    yield "pond_fence_gauntlet", (160, 224), runs(
        "L24 D9 U8 R24 D13 R4 U12 R8 D3 U1 L8 D6")
    yield "long_random_explore", (96, 144), exploratory_walk(sim, (96, 144))


def check_novel(actions, archive_actions):
    # Search scored actions alone (even across different spawns and seed
    # frames). A duplicate full trajectory would necessarily match here.
    sequence = bytes(actions)
    for ep, known in enumerate(archive_actions):
        if sequence in known.astype(np.uint8).tobytes():
            raise ValueError(f"Scored action sequence duplicates archived episode {ep}")
    return sha256(sequence).hexdigest()


def generate():
    from src.tuxemon_sim import PaperTownSimulator

    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    assert (sim.step_native, sim.scale, sim.viewport_w, sim.viewport_h) == (4, 2, 384, 256)
    with np.load(ROOT / "data/papertown_dataset/meta.npz") as data:
        archive = data["actions"]
        assert archive.shape == (160, 300) and not data["is_augmented"][:96].any()
    episodes = {}
    hashes = set()
    for name, start, actions in trajectories(sim):
        assert len(actions) == len(TIMES), (name, len(actions))
        digest = check_novel(actions, archive)
        assert digest not in hashes
        hashes.add(digest)
        state = sim.reset(*start)
        assert start in sim.walkable_spawns and not state.moving and not state.collided
        assert state.walk_step == state.facing == 0
        frames, poses, collisions = [], [], []
        # All seeds are idle at the native centered player position (22,10).
        for t, action in enumerate([IDLE] * 3 + actions):
            if t:
                state = sim.step(state, action)
            x, y = state.x, state.y
            cx, cy = sim.get_camera(x, y)
            assert not sim.collides(x, y)
            assert 0 <= cx <= sim.map_w - sim.viewport_w_native
            assert 0 <= cy <= sim.map_h - sim.viewport_h_native
            assert all(v % 4 == 0 for v in (cx, cy, x, y))
            assert 0 <= x - cx <= sim.viewport_w_native - sim.tile_w
            assert 0 <= y - cy <= sim.viewport_h_native - sim.tile_h
            if t < TIMES.start:
                assert (x - cx, y - cy - 16) == (22 * 4, 10 * 4)
                assert (x, y) == start and not state.moving and not state.collided
            poses.append((cx, cy, x, y))
            frames.append(sim.render(state))
            collisions.append(state.collided)
        poses = np.asarray(poses)
        diffs = np.diff(poses[2:], axis=0)
        borders = (diffs[:, :2] == 0).all(axis=1) & (diffs[:, 2:] != 0).any(axis=1)
        assert np.array_equal((diffs == 0).all(axis=1), collisions[3:])  # no scored idle
        assert any(collisions[3:]) and borders.any(), name
        if name == "double_figure_eight":
            assert np.all(poses[[66, 122], 2:] == start)
            assert np.sum(np.all(poses[3:, 2:] == [224, 144], axis=1)) == 2
        if name == "border_corners_loop":
            assert poses[:, 2].min() == 32 and poses[:, 3].min() == 16
            assert poses[:, 3].max() >= 256 and np.any(borders[:-1] & ~borders[1:]
                                                       & (diffs[1:, :2] != 0).any(axis=1))
        frames = np.stack(frames)
        assert frames.shape == (123, 256, 384, 3) and frames.dtype == np.uint8
        print(f"{name}: collisions={sum(collisions[3:])}, border moves={borders.sum()}", flush=True)
        episodes[name] = dict(frames=frames, poses=poses, actions=actions,
                              collisions=collisions, action_sha256=digest)
    assert len(episodes) == 6
    return episodes


def encode_offline(episodes, snapshot):
    encoder = AutoencoderKL.from_pretrained(
        snapshot, subfolder="vae", torch_dtype=torch.float16
    ).requires_grad_(False).cuda().eval()
    scale = float(encoder.config.scaling_factor)
    assert scale == SCALE
    for ep in episodes.values():
        raw = torch.from_numpy(ep.pop("frames")).permute(0, 3, 1, 2)
        chunks = []
        for batch in raw.split(16):
            imgs = batch.to("cuda", torch.float16) / 127.5 - 1.0
            latent = encoder.encode(imgs).latent_dist.mode() * scale
            chunks.append(latent.cpu())
        gt = torch.cat(chunks)
        assert gt.shape == (123, 4, 32, 48) and gt.isfinite().all()
        ep["gt"] = gt


def rollout(model, seed, actions):
    # The caller supplies only the three observed latents and the action tape.
    bank = SpatialMemoryBank(device=seed.device, dtype=DTYPE)
    assert (bank.player_vx, bank.player_vy) == (22, 10)
    for obs in seed.split(1):
        bank.write_observation(obs)
    hist = list(seed.flip((0,)).split(1))
    rng = torch.Generator("cuda").manual_seed(42)
    predictions, deltas = [], []
    with torch.autocast("cuda", dtype=DTYPE):
        for action in actions:
            history = torch.cat(hist, dim=1)

            def sample(mem, mask, steps):
                return model.sample_frame(history, mem, mask, action, 5,
                                          num_steps=steps, generator=rng)

            frame, delta = two_pass_step(bank, hist[0], action, sample, **INFERENCE)
            predictions.append(frame)
            deltas.append(delta)
            hist = [frame, *hist[:2]]
    return torch.cat(predictions), deltas


def decode_rgb(vae, frames):
    # The native decoder validates exactly 60 frames per call.
    return np.concatenate([decode(vae, z) for z in frames.split(len(NATIVE_TIMES))])


def summarize(counts):
    result = dict(counts)
    for key in ("camera", "collision", "border_move"):
        result[key + "_accuracy"] = counts[key + "_correct"] / counts[key + "_total"]
    for key in ("rgb", "revisit_rgb"):
        mse = counts[key + "_squared_error"] / counts[key + "_samples"]
        result[key + "_psnr_db"] = 10 * math.log10(255**2 / max(mse, 1e-6))
    return result


def score(ep, pred_rgb, gt_rgb, deltas):
    poses = ep["poses"]
    meta = {key: poses[None, :, i] for i, key in enumerate(POSE)}
    seen = set(map(tuple, poses[:3]))
    counts = Counter()
    mismatches = []
    for i, t in enumerate(TIMES):
        truth, pred = gt_delta(meta, 0, t), deltas[i]
        collided = ep["collisions"][t]
        border = truth[:2] == (0, 0) and truth[2:] != (0, 0)
        counts["camera_total"] += 1
        counts["camera_correct"] += pred[:2] == truth[:2]
        counts["collision_total"] += collided
        counts["collision_correct"] += collided and pred == truth == ZERO
        counts["border_move_total"] += border
        counts["border_move_correct"] += border and pred == truth
        if pred != truth:
            counts["mismatch_total"] += 1
            if len(mismatches) < 10:
                mismatches.append(dict(t=t, action=ep["actions"][i], gt=truth,
                                       pred=pred, collided=collided))
        diff = np.subtract(pred_rgb[i], gt_rgb[i], dtype=np.int32)
        sse = int(np.square(diff, out=diff).sum(dtype=np.int64))
        counts["rgb_squared_error"] += sse
        counts["rgb_samples"] += diff.size
        pose = tuple(poses[t])
        if pose in seen:
            counts["revisit_steps"] += 1
            counts["revisit_rgb_squared_error"] += sse
            counts["revisit_rgb_samples"] += diff.size
        seen.add(pose)
    counts.setdefault("mismatch_total", 0)
    return counts, mismatches


def fraction(row, key):
    return f"{row[key + '_correct']}/{row[key + '_total']}"


def save_sheet(rows, strips, path):
    width, height, gutter, pad = 384, 256, 176, 5
    header, band = 84, 44
    block = band + 2 * (height + pad)
    sheet = Image.new("RGB", (gutter + len(STRIP_TIMES) * (width + pad),
                              header + len(rows) * block), "#17212b")
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    label = ImageFont.truetype("DejaVuSans.ttf", 20)
    draw.text((12, 10), "Paper Town   /   Stage 1 OOD stress benchmark", font=bold)
    for col, t in enumerate(STRIP_TIMES):
        draw.text((gutter + col * (width + pad) + width // 2, 61),
                  f"t = {t}", font=label, anchor="mm")
    for n, (name, row) in enumerate(rows.items()):
        top = header + n * block
        draw.rectangle((0, top, sheet.width, top + band - pad), fill="#263646")
        draw.text((12, top + 4), name, font=bold)
        draw.text((435, top + 7), f"RGB {row['rgb_psnr_db']:.2f} dB"
                  f"      Camera {fraction(row, 'camera')}"
                  f"      Collision {fraction(row, 'collision')}", font=label)
        for j, title in enumerate(("GT", "Zero-Odom\nSelf-NCC")):
            y = top + band + j * (height + pad)
            draw.multiline_text((14, y + height // 2 - 22), title, font=label, spacing=4)
            for col, frame in enumerate(strips[name][j]):
                sheet.paste(Image.fromarray(frame), (gutter + col * (width + pad), y))
    sheet.save(path)


def print_table(rows, pooled):
    print("\nTrajectory                  RGB dB     Camera  Collision     Border   Revisit dB (n)   Mismatches")
    for name, row in (*rows.items(), ("POOLED", pooled)):
        print(f"{name:25} {row['rgb_psnr_db']:7.2f} {fraction(row, 'camera'):>10}"
              f" {fraction(row, 'collision'):>10} {fraction(row, 'border_move'):>10}"
              f" {row['revisit_rgb_psnr_db']:10.2f} ({row['revisit_steps']:3})"
              f" {row['mismatch_total']:12}")
    for name, row in rows.items():
        if row["first_mismatches"]:
            print(name, json.dumps(row["first_mismatches"]))


@torch.inference_mode()
def main():
    episodes = generate()
    snap = pretrained_snapshot("sd2")
    encode_offline(episodes, snap)
    torch.cuda.empty_cache()
    vae = load_vae(snap).requires_grad_(False).cuda()
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    model.cuda().eval()
    rows, strips, total = {}, {}, Counter()
    for name, ep in episodes.items():
        gt = ep.pop("gt")
        pred, deltas = rollout(model, gt[:3].to("cuda", DTYPE), ep["actions"])
        truth_rgb = decode_rgb(vae, gt[3:].cuda())
        pred_rgb = decode_rgb(vae, pred)
        counts, mismatches = score(ep, pred_rgb, truth_rgb, deltas)
        total.update(counts)
        rows[name] = dict(**summarize(counts), first_mismatches=mismatches,
                          initial_pose=ep["poses"][0].tolist(), action_sha256=ep["action_sha256"],
                          scored_actions=ep["actions"])
        strips[name] = [[frames[t - TIMES.start].copy() for t in STRIP_TIMES]
                        for frames in (truth_rgb, pred_rgb)]
        print(f"{name}: {rows[name]['rgb_psnr_db']:.2f} dB, "
              f"{counts['mismatch_total']} delta mismatches", flush=True)
    pooled = summarize(total)
    assert pooled["camera_total"] == 720
    fingerprint = sha256()
    with CKPT.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            fingerprint.update(chunk)
    report = dict(checkpoint=str(CKPT.relative_to(ROOT)), checkpoint_sha256=fingerprint.hexdigest(),
                  reference_step=3750, reference_heldout_rgb_psnr_db=34.16279350123915,
                  seed_frames=[0, 1, 2], seed_actions=[IDLE, IDLE], scored_times=[3, 122],
                  seed_pose="Centered at sprite latent (22, 10), facing down, idle",
                  delta_order=list(POSE), delta_unit="4 native pixels", rollout_seed=42,
                  exploration_seed=5206, inference=INFERENCE, generation_steps=3, shift_cls=5,
                  encoder="frozen SD2, fp16 posterior mode * scaling_factor",
                  decoder="decoder_fp16_papertown_only.pt", scaling_factor=SCALE,
                  duplicate_check="Distinct 120-action tapes, absent from every contiguous "
                                  "window of Paper Town episodes 0..159",
                  psnr="255 peak, pooled uint8 RGB squared error across selected frames",
                  revisit="Exact GT pose observed at any earlier frame, including seeds and collisions",
                  per_trajectory=rows, pooled=pooled)
    OUT.mkdir(parents=True, exist_ok=True)
    save_sheet(rows, strips, OUT / "qa_w5_stage1_ood_stress.png")
    (OUT / "stage1_ood_720step_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print_table(rows, pooled)


if __name__ == "__main__":
    main()
