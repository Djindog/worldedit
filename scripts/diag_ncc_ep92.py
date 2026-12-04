"""Sweep closed-loop NCC inference on identical noise streams and held-out actions."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from src.latent_ncc import check_cpu
from scripts.train_stage1_ncc_mem import (
    CKPT, DATA, DTYPE, EPISODES, TIMES, EditableWorldModel, SpatialMemoryBank,
    decode, gt_delta, load_vae, pretrained_snapshot, two_pass_step,
)

OUT = ROOT / "outputs/wave2/ncc_diag_metrics.json"
EPS = (0.0, 0.003, 0.006, 0.01)


def settings():
    for threshold in EPS:
        yield dict(policy="probe_only", probe_steps=2, eps=threshold)
    yield dict(policy="baseline", probe_steps=1, eps=0.01)
    for steps in (1, 2, 3):
        for threshold in EPS:
            for policy in ("protected", "protected_clean"):
                yield dict(policy=policy, probe_steps=steps, eps=threshold)


def options(config):
    policy = config["policy"]
    return dict(probe_only=policy == "probe_only", protect=policy.startswith("protected"),
                clean_write=policy == "protected_clean", probe_steps=config["probe_steps"],
                eps=config["eps"])


def checkpoint_sha256():
    checksum = hashlib.sha256()
    with CKPT.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def digest(*tensors):
    key = hashlib.sha256()
    for tensor in tensors:
        key.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
    return key.digest()


@torch.inference_mode()
def run():
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    model.cuda().eval()
    vae = load_vae(snap).cuda()
    rows = [dict(config=config, episodes={}) for config in settings()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ep in EPISODES:
        gt = torch.from_numpy(latents[ep, :63]).cuda()
        target = decode(vae, gt[3:])
        seed = gt[:3].to(DTYPE)
        # The cache is episode-local. Include the RNG state and all varying model inputs.
        cache, scores = {}, {}
        for row in rows:
            bank = SpatialMemoryBank(device=seed.device, dtype=DTYPE)
            bank.player_vx = int(meta["x"][ep, 0] - meta["cam_x"][ep, 0]) // 4
            bank.player_vy = int(meta["y"][ep, 0] - meta["cam_y"][ep, 0] - 16) // 4
            for i in range(3):
                if i:
                    bank.advance_pose(*gt_delta(meta, ep, i))
                bank.write_observation(seed[i:i+1])
            hist = list(seed.flip((0,)).split(1))
            gen = torch.Generator("cuda").manual_seed(42)
            frames, logs = [], []
            cameras = collisions = collision_total = probe_hits = 0
            with torch.autocast("cuda", dtype=DTYPE):
                for t in TIMES:
                    action = int(meta["actions"][ep, t])
                    history = torch.cat(hist, dim=1)
                    history_key = digest(history)

                    def sample(mem, mask, steps):
                        key = (action, steps, history_key, digest(mem, mask, gen.get_state()))
                        if key in cache:
                            frame, state = cache[key]
                            gen.set_state(state)
                            return frame
                        frame = model.sample_frame(history, mem, mask, action, 5,
                                                   num_steps=steps, generator=gen)
                        cache[key] = frame, gen.get_state()
                        return frame

                    trace = {}
                    frame, delta = two_pass_step(bank, hist[0], action, sample,
                                                 **options(row["config"]), trace=trace)
                    hist = [frame, *hist[:2]]
                    frames.append(frame)
                    truth = gt_delta(meta, ep, t)
                    hit = bool(meta["collided"][ep, t])
                    cameras += delta[:2] == truth[:2]
                    probe_hits += trace["probe"]["delta"][:2] == truth[:2]
                    collisions += hit and delta == truth
                    collision_total += hit
                    if hit or (ep == 92 and 12 <= t <= 25):
                        logs.append(dict(t=t, action=action, gt=truth, collided=hit, **trace))
            prediction = torch.cat(frames)
            key = digest(prediction)
            if key not in scores:
                diff = np.subtract(decode(vae, prediction), target, dtype=np.float32)
                mse = np.square(diff, out=diff).mean(dtype=np.float64)
                scores[key] = 10 * math.log10(255**2 / max(mse, 1e-6))
            row["episodes"][ep] = dict(rgb_psnr_db=scores[key], camera_correct=cameras,
                                       probe_camera_correct=probe_hits, camera_total=len(TIMES),
                                       collision_correct=collisions, collision_total=collision_total,
                                       trace=logs)
            print(ep, row["config"], scores[key], cameras, flush=True)
    for row in rows:
        episodes = list(row["episodes"].values())
        row["mean_psnr_db"] = float(np.mean([e["rgb_psnr_db"] for e in episodes]))
        for metric in ("camera", "probe_camera", "collision"):
            denominator = "collision" if metric == "collision" else "camera"
            row[metric + "_accuracy"] = sum(e[metric + "_correct"] for e in episodes) / sum(
                e[denominator + "_total"] for e in episodes)
    raw = max(r["camera_accuracy"] for r in rows if r["config"]["policy"] == "probe_only")
    candidates = [r for r in rows if r["config"]["policy"] != "probe_only"]
    passing = [r for r in candidates if r["mean_psnr_db"] >= 29 and r["camera_accuracy"] >= 0.95]
    winner = max(passing or candidates, key=lambda r: (r["mean_psnr_db"],
                 r["config"]["policy"] == "protected", r["config"]["eps"]))
    case = "A" if passing else "B" if raw < 0.8 else "C" if winner["mean_psnr_db"] < 29 else "unresolved"
    report = dict(checkpoint=str(CKPT.relative_to(ROOT)), checkpoint_sha256=checkpoint_sha256(), seed=42, times=[3, 62], case=case,
                  best_raw_probe_camera_accuracy=raw, winner=winner["config"],
                  gt_latent_counts=check_cpu(), sweep=rows)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(case, winner["config"], raw, flush=True)


if __name__ == "__main__":
    run()
