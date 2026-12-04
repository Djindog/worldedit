"""Debug sheet of the player poses the world model draws while walking each direction: raw crop at the player box,
remembered ground under it, the cut-out (or why it was rejected). One row per direction and seed.

  python scripts/sprite_session_debug.py --seeds 42,7 --out outputs/sprite_debug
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

PATH = [(I.DOWN, 10), (I.LEFT_, 8), (I.UP, 14), (I.RIGHT_, 10), (I.DOWN, 8), (I.UP, 10), (I.LEFT_, 6), (I.RIGHT_, 6)]
NAMES = {I.UP: "up", I.DOWN: "down", I.LEFT_: "left", I.RIGHT_: "right"}


def tile(raw, bg, cut, why, step):
    s = 3
    cells = [cv2.resize(x, (32 * s, 64 * s), interpolation=cv2.INTER_NEAREST) for x in (raw, bg, cut)]
    im = np.concatenate(cells, 1)
    im = np.concatenate([np.full((18, im.shape[1], 3), 20, np.uint8), im], 0)
    cv2.putText(im, f"{step} {why or 'ok'}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (120, 255, 120) if not why else (255, 120, 120), 1)
    return np.pad(im, ((2, 2), (2, 2), (0, 0)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7")
    ap.add_argument("--out", default=project_path("outputs/sprite_debug"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e = WorldEditEngine(compile_fast_path=True, num_steps=3)
    e.warmup()
    world_fixes.install(e, camera_lock=True, pin_bg=False)
    it = I.Interiors(e)
    it.enabled = False
    rows = {d: [] for d in NAMES}
    store = []
    for seed in [int(x) for x in a.seeds.split(",")]:
        e.reset(seed=seed)
        n = 0
        for d, k in PATH:
            for _ in range(k):
                res = it._step(d, True)
                n += 1
                canon, m = res.get("canon_frame"), e.memory
                if canon is None or (m.player_vx, m.player_vy) != (I.HOME_VX, I.HOME_VY):
                    continue
                y0, x0 = m.cam_y + m.player_vy, m.cam_x + m.player_vx
                valid = not (m.valid[:, y0:y0 + 8, x0:x0 + 4] < 0.5).any()
                bgv = e._decode_active(m.canvas[:, m.cam_y:m.cam_y + I.VIEW_H, m.cam_x:m.cam_x + I.VIEW_W].unsqueeze(0))
                sl = (slice(m.player_vy * 8, (m.player_vy + 8) * 8), slice(m.player_vx * 8, (m.player_vx + 4) * 8))
                I.LAST_WHY[0] = "no piece"
                sp = I.extract_sprite(canon, bgv if valid else None, m.player_vx, m.player_vy)
                why = None if sp is not None else I.LAST_WHY[0]
                cut = np.full((64, 32, 3), (255, 0, 255), np.uint8)
                if sp is not None:
                    cut[sp[1]] = sp[0][sp[1]]
                door = I.door_score(canon)
                rows[d].append(tile(canon[sl], bgv[sl], cut, why if valid else (why or "ok") + " pal", f"s{seed}#{n} d{door:.1f}"))
                store.append(dict(seed=seed, n=n, d=d, raw=canon[sl].copy(), bg=bgv[sl].copy(), valid=valid,
                                  ok=sp is not None, door=door))
    for d, cells in rows.items():
        if not cells:
            continue
        per = 10
        lines = [np.concatenate(cells[i:i + per] + [np.zeros_like(cells[0])] * (per - len(cells[i:i + per])), 1)
                 for i in range(0, len(cells), per)]
        cv2.imwrite(os.path.join(a.out, f"poses_{NAMES[d]}.png"), cv2.cvtColor(np.concatenate(lines, 0), cv2.COLOR_RGB2BGR))
    np.savez_compressed(os.path.join(a.out, "poses.npz"), **{f"{k}_{i}": v for i, r in enumerate(store)
                                                              for k, v in r.items() if isinstance(v, np.ndarray)},
                        meta=np.array([(r["seed"], r["n"], r["d"], r["valid"], r["ok"], r["door"]) for r in store]))
    print("saved", a.out, {NAMES[d]: len(c) for d, c in rows.items()}, "rejects", I.REJECT, flush=True)


if __name__ == "__main__":
    main()
