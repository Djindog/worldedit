"""Region edit on arbitrary boxes (cjm 12/3 17:36: "whatever region is selected, swap or place an object").

Three screens of the seed-42 town; on each, random boxes anywhere (ground, roofs, trees, signs, walls) with random
prompts. Every edit starts from the same state (snapshot / restore). Columns: before with the box | after | 3x zoom
before | 3x zoom after; the row caption gives prompt, the mode region_edit chose (place / swap / overlap) and time.

  python scripts/region_any_eval.py --per_screen 4 --out outputs/region_any
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.region_edit import region_edit
from src.world_engine import WorldEditEngine
from style_bank import EDIT_POOL

IDLE, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
SCREENS = [[IDLE] * 4, [RIGHT] * 24, [DOWN] * 14 + [LEFT] * 30]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def snapshot(e):
    m = e.memory
    return dict(hist=[h.clone() for h in e.hist], canvas=m.canvas.clone(), valid=m.valid.clone(), pinned=m.pinned.clone(),
                edits=list(m.edits))


def restore(e, s):
    m = e.memory
    e.hist = [h.clone() for h in s["hist"]]
    m.canvas.copy_(s["canvas"]); m.valid.copy_(s["valid"]); m.pinned.copy_(s["pinned"]); m.edits = list(s["edits"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per_screen", type=int, default=4)
    ap.add_argument("--out", default="outputs/region_any")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=a.seed, use_memory=True)
    region_edit(engine, "a big oak tree", (40, 40, 80, 84), seed=0, num_steps=4)     # load models before timing
    engine.reset(seed=a.seed, use_memory=True)
    rng = np.random.default_rng(a.seed)
    font = ImageFont.truetype(FONT, 20)
    rows, log = [], []
    for si, walk in enumerate(SCREENS):
        for act in walk:
            engine.step(act)
        snap = snapshot(engine)
        before = engine._decode_canonical(engine.hist[0])
        p0, q0, p1, q1 = engine.memory._player_box_in_viewport(pad=0)
        for k in range(a.per_screen):
            while True:                                   # anywhere on screen, but not mostly on the player
                w, h = int(rng.integers(32, 76)), int(rng.integers(30, 68))
                x, y = int(rng.integers(0, 384 - w)), int(rng.integers(0, 256 - h))
                ix = max(0, min(x + w, q1 * 8) - max(x, q0 * 8)) * max(0, min(y + h, p1 * 8) - max(y, p0 * 8))
                if ix < 0.25 * w * h:
                    break
            box = (x, y, x + w, y + h)
            prompt = EDIT_POOL[int(rng.integers(len(EDIT_POOL)))]
            res = region_edit(engine, prompt, box, seed=a.seed + 10 * si + k, num_steps=16)
            after = res["edited_canon"]
            restore(engine, snap)
            fx0, fy0, fx1, fy1 = res["footprint"]
            zx0, zy0 = max(0, min(x, fx0) - 14), max(0, min(y, fy0) - 14)
            zx1, zy1 = min(384, max(x + w, fx1) + 14), min(256, max(y + h, fy1) + 14)
            b_img = before.copy()
            cv2.rectangle(b_img, (x, y), (x + w - 1, y + h - 1), (255, 220, 40), 1)
            zoom = lambda im: cv2.resize(im[zy0:zy1, zx0:zx1], (384, 256), interpolation=cv2.INTER_NEAREST)
            row = np.concatenate([b_img, after, zoom(b_img), zoom(after)], 1)
            cap = Image.new("RGB", (row.shape[1], 30), (20, 22, 28))
            ImageDraw.Draw(cap).text((8, 4), f"screen {si + 1}  box {box}  \"{prompt}\"  ->  {res['mode']}  "
                                             f"({res['loc']}, {res['total_sec']} s)", font=font, fill=(235, 235, 240))
            rows.append(np.concatenate([np.asarray(cap), row], 0))
            log.append(dict(screen=si + 1, box=box, prompt=prompt, mode=res["mode"], loc=res["loc"],
                            footprint=res["footprint"], sec=res["total_sec"]))
            print(log[-1], flush=True)
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, "region_any.jpg"), quality=90)
    json.dump(log, open(os.path.join(a.out, "region_any.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
