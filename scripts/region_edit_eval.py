"""Original box edit (SAM grows the box to a whole object, best-of-3 x 34 steps) vs region edit v2 (exact region +
ring + boundary band repaint, 1 x 16 steps) on the same world state, then a walk away and back for v2.

    python scripts/region_edit_eval.py --out outputs/region_edit
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.region_edit import region_edit
from src.world_engine import WorldEditEngine

IDLE, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
# canonical-pixel boxes on the first screen after the intro walk (temporary test regions)
EDITS = [
    ("a large stone fountain", (244, 62, 304, 112)),
    ("a small pond with lily pads", (6, 60, 66, 110)),
    ("a big oak tree", (160, 160, 198, 204)),
    ("a wooden market stall", (204, 168, 284, 228)),
    ("a red car", (40, 130, 104, 162)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/region_edit_v3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--skip_orig", type=int, default=1)
    ap.add_argument("--compare_seam", type=int, default=0)   # column 2 = baseline (--base_kw), column 3 = default
    ap.add_argument("--base_kw", default="seam=soft,invert_steps=0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=a.seed, use_memory=True)
    for act in [UP] * 6 + [RIGHT] * 6:
        engine.step(act)
    m = engine.memory
    snap = dict(hist=[h.clone() for h in engine.hist], canvas=m.canvas.clone(), valid=m.valid.clone(),
                pinned=m.pinned.clone(), edits=list(m.edits), cam=(m.cam_x, m.cam_y), pl=(m.player_vx, m.player_vy),
                gen=engine._gen.get_state())

    def restore():
        engine.hist = [h.clone() for h in snap["hist"]]
        m.canvas.copy_(snap["canvas"]); m.valid.copy_(snap["valid"]); m.pinned.copy_(snap["pinned"])
        m.edits = list(snap["edits"]); m.cam_x, m.cam_y = snap["cam"]; m.player_vx, m.player_vy = snap["pl"]
        engine._gen.set_state(snap["gen"])

    before = engine._decode_canonical(engine.hist[0])
    if not a.skip_orig:
        engine.edit_object(EDITS[0][0], seed=a.seed, override_box_px=EDITS[0][1])     # warm-up (loads models)
    region_edit(engine, EDITS[0][0], EDITS[0][1], seed=a.seed, num_steps=a.steps)
    restore()
    log = {"seed": a.seed, "steps_v2": a.steps, "runs": []}
    rows = []
    for prompt, box in EDITS:
        if a.compare_seam:
            t0 = time.perf_counter()
            kw = {k: (int(v) if v.isdigit() else v) for k, v in (x.split("=") for x in a.base_kw.split(","))}
            region_edit(engine, prompt, box, seed=a.seed, num_steps=a.steps, **kw)
            r0, t_orig, f_orig = {"loc_method": a.base_kw}, time.perf_counter() - t0, engine._decode_canonical(engine.hist[0])
            restore()
        elif a.skip_orig:
            r0, t_orig, f_orig = {"loc_method": "skipped"}, 0.0, before
        else:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r0 = engine.edit_object(prompt, seed=a.seed, override_box_px=box)
            torch.cuda.synchronize(); t_orig = time.perf_counter() - t0
            f_orig = engine._decode_canonical(engine.hist[0])
            restore()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        r1 = region_edit(engine, prompt, box, seed=a.seed, num_steps=a.steps)
        torch.cuda.synchronize(); t_v2 = time.perf_counter() - t0
        f_v2 = engine._decode_canonical(engine.hist[0])
        # walk away and back with the v2 edit
        for act in [RIGHT] * 24 + [LEFT] * 24 + [IDLE] * 3:
            engine.step(act)
        f_back = engine._decode_canonical(engine.hist[0])
        restore()
        log["runs"].append({"prompt": prompt, "box": box, "orig_sec": round(t_orig, 2), "orig_loc": r0["loc_method"],
                            "v2_sec": round(t_v2, 2), "v2_gen_sec": r1["gen_sec"]})
        print(log["runs"][-1], flush=True)
        panel = []
        for img in (before, f_orig, f_v2, f_back):
            im = Image.fromarray(img.copy()); d = ImageDraw.Draw(im)
            d.rectangle(box, outline=(255, 255, 0))
            panel.append(np.asarray(im))
        rows.append(np.concatenate(panel, 1))
        if a.compare_seam:                      # 4x zoom on the region: before | soft seam | dithered seam | after walk
            x0, y0, x1, y1 = box
            zy0, zy1, zx0, zx1 = max(0, y0 - 12), min(256, y1 + 12), max(0, x0 - 12), min(384, x1 + 12)
            zz = [cv2.resize(img[zy0:zy1, zx0:zx1], (384, 256), interpolation=cv2.INTER_NEAREST)
                  for img in (before, f_orig, f_v2, f_back)]
            rows.append(np.concatenate(zz, 1))
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, "region_edit_compare.png"))
    log["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    json.dump(log, open(os.path.join(a.out, "region_edit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
