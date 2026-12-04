"""Walk cycles check: run the start-up pose walk, show the 4-frame cycle per facing, then walk inside a museum and
crop the player from every displayed frame (one row per walking direction).

  python scripts/eval_walk_cycles.py --out outputs/walk_cycles
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from src import interiors as I
from src import world_fixes
from src.paths import project_path
from src.world_engine import WorldEditEngine

NAMES = {I.UP: "up", I.DOWN: "down", I.LEFT_: "left", I.RIGHT_: "right"}
INSIDE = [(I.UP, 8), (I.LEFT_, 10), (I.RIGHT_, 14), (I.DOWN, 8), (I.UP, 6), (I.LEFT_, 6)]


def pad_row(cells, n):
    cells = cells[:n] + [np.zeros_like(cells[0])] * (n - len(cells[:n]))
    return np.concatenate(cells, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/walk_cycles"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e = WorldEditEngine(compile_fast_path=True, num_steps=3)
    e.warmup()
    world_fixes.install(e, camera_lock=True, pin_bg=False)
    it = I.Interiors(e)
    it.enabled = False
    print("session", it.photo_session(), "rejects", I.REJECT, flush=True)
    rows = []
    for d, name in NAMES.items():
        cyc = it.walk_cycle(d)
        cells = []
        for c, mk in cyc:
            t = np.full((64, 32, 3), (176, 128, 84), np.uint8)
            t[mk] = c[mk]
            cells.append(np.pad(cv2.resize(t, (96, 192), interpolation=cv2.INTER_NEAREST), ((2, 2), (2, 2), (0, 0))))
        it.face = d
        st = it.sprite(False)
        t = np.full((64, 32, 3), (60, 60, 60), np.uint8)
        t[st[1]] = st[0][st[1]]
        cells.append(np.pad(cv2.resize(t, (96, 192), interpolation=cv2.INTER_NEAREST), ((2, 2), (2, 2), (0, 0))))
        rows.append(pad_row(cells, 6))
        print(name, "cycle", len(cyc), "from the model's walk" if it.cycles.get(d) else "fallback", flush=True)
    cv2.imwrite(os.path.join(a.out, "cycles.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))

    e.reset(seed=31)
    it.enabled = True
    out = it.enter(kind="gallery", key=("walk-test", 0))
    print("room", it.last, flush=True)
    rows = []
    for d, n in INSIDE:
        cells = []
        for _ in range(n):
            res = e.step(d)
            f = res["frame"]
            s = f.shape[1] / 384.0
            x0, y0 = int((I.HOME_VX * 8 - 8) * s), int((I.HOME_VY * 8 - 8) * s)
            crop = f[y0:y0 + int(80 * s), x0:x0 + int(48 * s)]
            crop = cv2.resize(crop, (72, 120), interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, NAMES[d][0] + ("" if res.get("moved") else "x"), (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 0), 1)
            cells.append(np.pad(crop, ((1, 1), (1, 1), (0, 0))))
        rows.append(pad_row(cells, 14))
    cv2.imwrite(os.path.join(a.out, "inside_walk.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
