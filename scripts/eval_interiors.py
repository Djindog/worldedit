"""Interiors test: enter four rooms (one per building kind), walk inside, walk out, re-enter the first (cached) room.
Also ranks the frames of saved walks by door score to check the door detector.

  python scripts/eval_interiors.py --out outputs/interiors --walks outputs/world_fixes
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import imageio.v2 as imageio
import numpy as np

from src import world_fixes
from src.interiors import HOME_VX, HOME_VY, REJECT, Interiors, door_score
from src.paths import project_path
from src.world_engine import WorldEditEngine

U, D, L, R = 1, 2, 3, 4
INSIDE = [U] * 12 + [L] * 14 + [R] * 30 + [D] * 6 + [L] * 16 + [D] * 14


def door_check(walk_dir, out):
    rows = []
    for p in sorted(glob.glob(os.path.join(walk_dir, "walk_*_lock.mp4"))):
        for i, fr in enumerate(imageio.get_reader(p)):
            rows.append((door_score(fr), os.path.basename(p), i, fr))
    rows.sort(key=lambda r: -r[0])
    crops = []
    for sc, name, i, fr in rows[:24]:
        c = fr[HOME_VY * 8 - 72:HOME_VY * 8 + 72, HOME_VX * 8 - 56:HOME_VX * 8 + 88].copy()
        cv2.putText(c, f"{sc:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
        crops.append(c)
    if crops:
        sheet = np.concatenate([np.concatenate(crops[k:k + 6], 1) for k in range(0, len(crops) - len(crops) % 6, 6)], 0)
        cv2.imwrite(os.path.join(out, "door_top24.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    sc = np.array([r[0] for r in rows])
    return dict(frames=len(rows), over_030=int((sc >= 0.30).sum()), over_020=int((sc >= 0.20).sum()),
                top=[round(float(r[0]), 3) for r in rows[:10]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/interiors"))
    ap.add_argument("--walks", default=project_path("outputs/world_fixes"))
    ap.add_argument("--strength", type=float, default=0.95)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = {}

    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=42)
    world_fixes.install(engine, camera_lock=True, pin_bg=False)
    it = Interiors(engine, strength=a.strength)
    engine.reset(seed=42)
    frames, log = [], []

    def walk(keys, tag):
        for k in keys:
            out = engine.step(k)
            frames.append((tag, out["frame"]))
            if it.inside is None and tag.startswith("in"):
                return True
        return False

    walk([U] * 8 + [L] * 8 + [R] * 8 + [D] * 8, "out")
    print(json.dumps({d: len(b) for d, b in engine.interiors.sprites.items()}), json.dumps(REJECT), flush=True)
    rows_ = []
    for d in (1, 2, 3, 4):                                  # walk cycle actually shown inside, per direction
        cyc = engine.interiors.walk_cycle(d)
        tiles = []
        for crop, mask in cyc[:8]:
            t = np.full_like(crop, 200)
            t[mask] = crop[mask]
            tiles.append(cv2.resize(t, (64, 128), interpolation=cv2.INTER_NEAREST))
        tiles += [np.zeros((128, 64, 3), np.uint8)] * (8 - len(tiles))
        rows_.append(np.concatenate(tiles, 1))
    cv2.imwrite(os.path.join(a.out, "walk_cycles.jpg"), cv2.cvtColor(np.concatenate(rows_, 0), cv2.COLOR_RGB2BGR))
    for n, kind in enumerate(["shop", "home", "cabin", "lab"]):
        walk([R] * 6 + [D] * 4, "out")
        t = time.perf_counter()
        out = engine.interiors.enter(kind=kind, key=("test", n))
        frames.append((f"in:{kind}", out["frame"]))
        log.append(dict(kind=kind, enter_sec=round(time.perf_counter() - t, 2)))
        exited = walk(INSIDE, f"in:{kind}")
        log[-1]["walked_out"] = exited
        if not exited:
            engine.interiors.exit()
    walk([L] * 4, "out")
    t = time.perf_counter()
    out = engine.interiors.enter(key=("test", 0))
    log.append(dict(reenter_cached_sec=round(time.perf_counter() - t, 2), made=engine.interiors.last.get("made")))
    walk(INSIDE, "in:again")
    info["rooms"] = log
    print(json.dumps(log), flush=True)

    for k, r in engine.interiors.rooms.items():
        cv2.imwrite(os.path.join(a.out, f"room_{r['kind']}.jpg"), cv2.cvtColor(r["map"], cv2.COLOR_RGB2BGR))
    wr = imageio.get_writer(os.path.join(a.out, "interiors_walk.mp4"), fps=12, quality=8, macro_block_size=8)
    for tag, fr in frames:
        f = cv2.resize(fr, (768, 512), interpolation=cv2.INTER_NEAREST)
        cv2.putText(f, tag, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        wr.append_data(f)
    wr.close()
    pick = [fr for tag, fr in frames if tag.startswith("in")][::12][:16]
    if pick:
        rows = [np.concatenate(pick[i:i + 4], 1) for i in range(0, len(pick) - len(pick) % 4, 4)]
        cv2.imwrite(os.path.join(a.out, "inside_sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    inside = [fr for tag, fr in frames if tag.startswith("in")]
    zoom = []
    for fr in inside[5::max(1, len(inside) // 16)][:16]:
        c = fr[70:155, 165:220] if fr.shape[0] == 256 else fr[140:310, 330:440]
        zoom.append(cv2.resize(c, (220, 340), interpolation=cv2.INTER_NEAREST))
    if len(zoom) >= 8:
        cv2.imwrite(os.path.join(a.out, "inside_zoom.jpg"), cv2.cvtColor(
            np.concatenate([np.concatenate(zoom[k:k + 8], 1) for k in range(0, len(zoom) - len(zoom) % 8, 8)], 0),
            cv2.COLOR_RGB2BGR))
    info["sprites"] = {d: len(b) for d, b in engine.interiors.sprites.items()}
    print(json.dumps(info["sprites"]), flush=True)
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
