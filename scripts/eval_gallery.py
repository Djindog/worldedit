"""Museum test: explore a town, enter a museum, walk past both rows of paintings, look at each, walk out.

  python scripts/eval_gallery.py --out outputs/gallery --town 42 --explore 220
"""

from __future__ import annotations

import argparse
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
from src.interiors import Interiors
from src.paths import project_path
from src.world_engine import WorldEditEngine

U, D, L, R = 1, 2, 3, 4


def key_sequence(seed, n):
    rng = np.random.default_rng(seed)
    seq = []
    while len(seq) < n:
        seq += [int(rng.integers(1, 5))] * int(rng.integers(4, 21))
    return seq[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/gallery"))
    ap.add_argument("--town", type=int, default=42)
    ap.add_argument("--explore", type=int, default=220)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    world_fixes.install(engine, camera_lock=True, pin_bg=False)
    it = Interiors(engine)
    engine.reset(seed=a.town)
    frames, looks, info = [], [], {}

    def go(keys, tag):
        for k in keys:
            out = engine.step(k)
            frames.append((tag, out["frame"]))

    go(key_sequence(a.town * 7 + 1, a.explore), "outside")
    it.next_kind = "gallery"
    t = time.perf_counter()
    out = it.enter()
    info["enter_sec"] = round(time.perf_counter() - t, 2)
    room = it.inside
    info["art_sec"] = room.get("art_sec")
    info["sprites"] = {d: len(b) for d, b in it.sprites.items()}
    frames.append(("museum", out["frame"]))
    cv2.imwrite(os.path.join(a.out, "museum_map.png"), cv2.cvtColor(room["map"], cv2.COLOR_RGB2BGR))

    def look(tag):
        hit = it.look()
        looks.append((tag, None if hit is None else hit[1]["title"]))
        if hit is not None:
            cv2.imwrite(os.path.join(a.out, f"look_{len(looks):02d}_{hit[1]['title'].replace(' ', '_')}.jpg"),
                        cv2.cvtColor(hit[1]["img"], cv2.COLOR_RGB2BGR))

    go([U] * 20, "museum")                     # up to the display wall (blocked by it)
    look("display wall, centre")
    go([L] * 10, "museum"); look("display wall, left")
    go([L] * 16, "museum")                     # to the left edge
    go([U] * 24, "museum")                     # past the display wall, up to the top wall
    look("top wall, left")
    for _ in range(4):
        go([R] * 12, "museum"); look("top wall")
    go([R] * 4, "museum")
    go([D] * 30, "museum")
    go([L] * 24, "museum")
    go([D] * 20, "museum")                     # back to the door
    info["walked_out"] = it.inside is None
    if it.inside is not None:
        it.exit()
    go([D] * 6, "outside")
    info["looks"] = looks
    print(json.dumps(info), flush=True)

    wr = imageio.get_writer(os.path.join(a.out, "museum_walk.mp4"), fps=12, quality=8, macro_block_size=8)
    for tag, fr in frames[-260:]:
        f = cv2.resize(fr, (768, 512), interpolation=cv2.INTER_NEAREST)
        cv2.putText(f, tag, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        wr.append_data(f)
    wr.close()
    pick = [fr for tag, fr in frames if tag == "museum"][::10][:16]
    rows = [np.concatenate(pick[i:i + 4], 1) for i in range(0, len(pick) - len(pick) % 4, 4)]
    if rows:
        cv2.imwrite(os.path.join(a.out, "museum_sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
