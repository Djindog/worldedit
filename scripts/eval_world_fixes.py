"""Long free walks with and without src/world_fixes.py, same key sequence per town.

Per step it records the canonical frame and the tracked camera / player position, then measures
  off_tracked : steps whose tracked player box is not at the spawn (centre) position
  caps        : player detections = blobs of the player's cap colour (sampled at reset) of plausible size;
                dup = steps with 2+ detections, off_seen = steps whose detection is > 2 cells from the centre
  flicker     : camera-compensated frame difference in a ring around the player box (box +-4 cells, box excluded)
  sharp       : Laplacian variance of the frame outside the player box
  white       : fraction of near-white pixels (all channels > 240)
  flat        : fraction of the frame in flat untextured non-sand blocks of >= 6 latent cells (half-drawn buildings)
and saves contact sheets.

  python scripts/eval_world_fixes.py --out outputs/world_fixes --towns 42,7,99 --steps 400
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import imageio.v2 as imageio
import numpy as np

from src import world_fixes
from src.paths import project_path
from src.world_engine import WorldEditEngine

CONDS = {"base": dict(camera_lock=False, pin_bg=False), "lock": dict(camera_lock=True, pin_bg=False),
         "pin": dict(camera_lock=False, pin_bg=True), "both": dict(camera_lock=True, pin_bg=True)}
HOME = (world_fixes.HOME_VX, world_fixes.HOME_VY)


def key_sequence(seed, n):
    rng = np.random.default_rng(seed)
    seq = []
    while len(seq) < n:
        seq += [int(rng.integers(1, 5))] * int(rng.integers(4, 21))
    return seq[:n]


def cap_colour(frame):
    """Most common light-blue colour inside the spawn player box (the cap)."""
    y0, x0 = HOME[1] * 8, HOME[0] * 8
    crop = frame[y0:y0 + 64, x0:x0 + 32].reshape(-1, 3).astype(np.int32)
    blue = crop[(crop[:, 2] > 170) & (crop[:, 2] - crop[:, 0] > 50) & (crop[:, 1] > 100)]
    if len(blue) < 10:
        return None, 0
    q = (blue // 8) * 8
    vals, cnt = np.unique(q, axis=0, return_counts=True)
    c = vals[np.argmax(cnt)] + 4
    d = np.abs(crop - c).sum(1)
    return c, int((d < 45).sum())


def detect_caps(frame, colour, area):
    """Player detections: cap-coloured blob of plausible size with orange shirt pixels just below it."""
    f = frame.astype(np.int32)
    d = np.abs(f - colour).sum(-1)
    m = (d < 45).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    shirt = (f[..., 0] > 190) & (f[..., 1] > 70) & (f[..., 1] < 160) & (f[..., 2] < 110)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if not (0.35 * area <= a <= 2.5 * area and w <= 40 and h <= 30):
            continue
        x, y = int(cen[i][0]), int(cen[i][1])
        if shirt[max(0, y + 4):y + 22, max(0, x - 10):x + 10].sum() >= 6:
            out.append((float(cen[i][0]), float(cen[i][1])))
    return out


SAND = np.array([226, 206, 140])


def flat_blocks(frame):
    """Fraction of the frame covered by flat untextured non-sand regions of >= 6 latent cells (half-drawn blocks)."""
    f = frame.astype(np.float32).reshape(32, 8, 48, 8, 3)
    std = f.std(axis=(1, 3)).max(-1)
    mean = f.mean(axis=(1, 3))
    flat = (std < 2.5) & (np.abs(mean - SAND).sum(-1) > 45)
    n, lab, st, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8), connectivity=4)
    big = sum(st[i, cv2.CC_STAT_AREA] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 6)
    return big / (32 * 48)


def ring_mask():
    m = np.zeros((256, 384), bool)
    x0, y0 = HOME[0] * 8, HOME[1] * 8
    m[max(0, y0 - 32):y0 + 64 + 32, max(0, x0 - 32):x0 + 32 + 32] = True
    m[y0:y0 + 64, x0:x0 + 32] = False
    return m


def run(engine, state, town, cond, steps):
    state.update(CONDS[cond])
    engine.reset(seed=town)
    f0 = engine.current_display_rgb if engine.current_display_rgb is not None else engine._decode_active(engine.hist[0])
    colour, area = cap_colour(f0)
    ref = None
    if colour is not None:
        c0 = detect_caps(f0, colour, max(area, 20))
        hx, hy = HOME[0] * 8 + 16, HOME[1] * 8 + 32
        ref = min(c0, key=lambda c: abs(c[0] - hx) + abs(c[1] - hy)) if c0 else None
    m = engine.memory
    keys = key_sequence(town * 7 + 1, steps)
    rec = dict(off_tracked=0, dup=0, off_seen=0, missing=0, flicker=[], sharp=[], white=[], flat=[])
    frames, prev, prev_cam = [], f0, (m.cam_x, m.cam_y)
    ring = ring_mask()
    for a in keys:
        out = engine.step(a)
        fr = out["frame"]
        cam = (m.cam_x, m.cam_y)
        if (m.player_vx, m.player_vy) != HOME:
            rec["off_tracked"] += 1
        if ref is not None:
            caps = detect_caps(fr, colour, max(area, 20))
            if len(caps) >= 2:
                rec["dup"] += 1
            if not caps:
                rec["missing"] += 1
            elif min(abs(x - ref[0]) + abs(y - ref[1]) for x, y in caps) > 12:
                rec["off_seen"] += 1
        rec["flat"].append(flat_blocks(fr))
        dx, dy = (cam[0] - prev_cam[0]) * 8, (cam[1] - prev_cam[1]) * 8
        if abs(dx) <= 8 and abs(dy) <= 8:
            sh = np.roll(prev, (-dy, -dx), axis=(0, 1)).astype(np.float32)
            valid = ring.copy()
            if dy > 0: valid[-dy:] = False
            if dy < 0: valid[:-dy] = False
            if dx > 0: valid[:, -dx:] = False
            if dx < 0: valid[:, :-dx] = False
            rec["flicker"].append(float(np.abs(fr.astype(np.float32) - sh)[valid].mean()))
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        keep = np.ones_like(g, bool)
        keep[HOME[1] * 8:HOME[1] * 8 + 64, HOME[0] * 8:HOME[0] * 8 + 32] = False
        rec["sharp"].append(float(lap[keep].var()))
        rec["white"].append(float((fr.min(-1) > 240).mean()))
        frames.append(fr)
        prev, prev_cam = fr, cam
    n = len(keys)
    summ = dict(town=town, cond=cond, steps=n, cap_colour=None if colour is None else [int(v) for v in colour],
                off_tracked=round(rec["off_tracked"] / n, 3), off_seen=round(rec["off_seen"] / n, 3),
                dup=round(rec["dup"] / n, 3), missing=round(rec["missing"] / n, 3),
                flicker=round(float(np.mean(rec["flicker"])), 2), sharp=round(float(np.mean(rec["sharp"])), 1),
                white=round(float(np.mean(rec["white"])), 4), flat=round(float(np.mean(rec["flat"])), 4),
                flat_steps=round(float(np.mean(np.array(rec["flat"]) > 0.01)), 3), ref=ref)
    return summ, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/world_fixes"))
    ap.add_argument("--towns", default="42,7,99")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--conds", default="base,lock")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=42)
    state = world_fixes.install(engine)
    results = []
    for town in [int(t) for t in a.towns.split(",")]:
        sheets = {}
        for cond in a.conds.split(","):
            summ, frames = run(engine, state, town, cond, a.steps)
            print(json.dumps(summ), flush=True)
            results.append(summ)
            pick = frames[24::25][:16]
            rows = [np.concatenate(pick[i:i + 4], 1) for i in range(0, len(pick), 4)]
            sheets[cond] = np.concatenate(rows, 0)
            cv2.imwrite(os.path.join(a.out, f"sheet_{town}_{cond}.jpg"), cv2.cvtColor(sheets[cond], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
            imageio.mimwrite(os.path.join(a.out, f"walk_{town}_{cond}.mp4"), frames, fps=15, quality=8,
                             macro_block_size=8)
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
