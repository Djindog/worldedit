"""Two-hypothesis, parameter-free latent registration for Paper Town."""

from pathlib import Path
import argparse

import numpy as np
import torch

ACTION_TO_DELTA = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
DATA = Path(__file__).resolve().parents[1] / "data/papertown_dataset"


def _ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-8)


@torch.no_grad()
def estimate_deltas_from_latents(
    z_cur,
    z_prev,
    action,
    player_vx,
    player_vy,
    player_h=8,
    player_w=4,
    eps=0.01,
    debug=False,
):
    """Return camera and world-player motion in latent cells for one frame pair."""
    dx, dy = ACTION_TO_DELTA.get(action, (0, 0))
    stats = {"camera_gain": 0.0, "player_gain": 0.0} if debug else {}
    result = (0, 0, 0, 0)
    if dx or dy:
        cur, prev = (
            z.squeeze(0).float() if z.ndim == 4 else z.float() for z in (z_cur, z_prev)
        )
        if cur.ndim != 3 or cur.shape != prev.shape:
            raise ValueError("Expected matching CHW or 1CHW latents")
        _, h, w = cur.shape
        x, y = player_vx, player_vy
        mask = cur.new_ones((h, w))
        mask[
            max(0, y + min(dy, 0) - 2) : min(h, y + player_h + max(dy, 0) + 2),
            max(0, x + min(dx, 0) - 2) : min(w, x + player_w + max(dx, 0) + 2),
        ] = 0
        # Score both hypotheses on identical valid source/destination support.
        weight = mask[1:-1, 1:-1] * mask[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        a = cur[:, 1:-1, 1:-1]

        def background_score(b):
            count = (weight.sum() * a.shape[0]).clamp_min(1)
            ac = (a - (a * weight).sum() / count) * weight
            bc = (b - (b * weight).sum() / count) * weight
            return (ac * bc).sum() / (ac.norm() * bc.norm()).clamp_min(1e-8)

        camera_gain = (
            background_score(prev[:, 1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx])
            - background_score(prev[:, 1:-1, 1:-1])
        ).item()
        if debug:
            stats["camera_gain"] = camera_gain
        if camera_gain > eps:
            result = dx, dy, dx, dy
        if debug or camera_gain <= eps:
            x0, x1 = max(0, -dx, x), min(w, w - dx, x + player_w)
            y0, y1 = max(0, -dy, y), min(h, h - dy, y + player_h)
            if x1 > x0 and y1 > y0:
                patch = prev[:, y0:y1, x0:x1]
                player_gain = (
                    _ncc(patch, cur[:, y0 + dy : y1 + dy, x0 + dx : x1 + dx])
                    - _ncc(patch, cur[:, y0:y1, x0:x1])
                ).item()
                if debug:
                    stats["player_gain"] = player_gain
                if camera_gain <= eps:
                    # Local reveal energy compensates for mixed sprite and background cells.
                    reveal = (cur[:, y0:y1, x0:x1] - patch).abs().mean()
                    noise = ((a - prev[:, 1:-1, 1:-1]).abs() * weight).sum() / (
                        weight.sum() * a.shape[0]
                    ).clamp_min(1)
                    if player_gain > eps or (reveal - noise).item() > 0.44:
                        result = 0, 0, dx, dy
    return (result, stats) if debug else result


def gt_delta(meta, ep, t):
    return tuple(
        (int(meta[k][ep, t]) - int(meta[k][ep, t - 1])) // 4
        for k in ("cam_x", "cam_y", "x", "y")
    )


def check_cpu(episodes=range(92, 96)):
    frames = np.load(DATA / "latents.npy", mmap_mode="r")
    with np.load(DATA / "meta.npz") as f:
        meta = dict(f)
    counts = {k: [0, 0] for k in ("camera", "collision", "border")}
    for ep in episodes:
        z = torch.from_numpy(frames[ep, :63].copy())
        x = int(meta["x"][ep, 2] - meta["cam_x"][ep, 2]) // 4
        y = int(meta["y"][ep, 2] - meta["cam_y"][ep, 2] - 16) // 4
        for t in range(3, 63):
            pred = estimate_deltas_from_latents(
                z[t], z[t - 1], int(meta["actions"][ep, t]), x, y
            )
            gt = gt_delta(meta, ep, t)
            x += pred[2] - pred[0]
            y += pred[3] - pred[1]
            for key, active, correct in (
                ("camera", True, pred[:2] == gt[:2]),
                ("collision", meta["collided"][ep, t], pred == gt),
                ("border", gt[:2] == (0, 0) and gt[2:] != (0, 0), pred == gt),
            ):
                if active:
                    counts[key][0] += int(correct)
                    counts[key][1] += 1
    print(counts, flush=True)
    return counts


def two_pass_step(memory, previous, action, sample, use_memory=True, *,
                  probe_steps=1, eps=0.01, protect=False, clean_write=False,
                  probe_only=False, trace=None):
    """Register a memory-free probe before querying memory at its proposed pose."""
    z0 = torch.zeros_like(previous)
    m0 = z0[:, :1]
    pose = memory.cam_x, memory.cam_y, memory.player_vx, memory.player_vy

    def track(frame):
        return estimate_deltas_from_latents(
            frame, previous, action, *pose[2:], eps=eps, debug=True
        )

    probe = sample(z0, m0, probe_steps)
    proposal, first = track(probe)
    ambiguous = action in (1, 2, 3, 4) and abs(first["camera_gain"]) < 0.02
    read = use_memory and not probe_only and not (protect and ambiguous)
    if probe_only:
        frame, delta, second = probe, proposal, first
    else:
        memory.advance_pose(*proposal)
        try:
            mem, mask = memory.query(mask_player=True) if read else (z0, m0)
            frame = sample(mem, mask, 3)
        finally:
            memory.cam_x, memory.cam_y, memory.player_vx, memory.player_vy = pose
        delta, second = track(frame)
    memory.advance_pose(*delta)
    write = use_memory and not probe_only and (
        not clean_write or (not ambiguous and proposal == delta)
    )
    if write:
        memory.write_observation(frame, ema_alpha=0.10)
    if trace is not None:
        trace.update(probe=dict(**first, delta=proposal), final=dict(**second, delta=delta),
                     ambiguous=ambiguous, memory_read=read, memory_write=write)
    return frame, delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-cpu", action="store_true", required=True)
    parser.parse_args()
    correct, total = check_cpu()["camera"]
    raise SystemExit(int(correct / total < 0.98))
