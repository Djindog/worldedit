"""How fast can a WorldEdit object edit be without losing quality? Same world state, same prompt, several settings
of the team's edit pipeline (SDXL + team Tuxemon LoRA RePaint, best-of-K by CLIP).

    python scripts/edit_speed_probe.py --out outputs/edit_speed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from src.world_engine import WorldEditEngine

IDLE, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
CONFIGS = [("base_K3_s34", 3, 34), ("K2_s20", 2, 20), ("K1_s20", 1, 20), ("K1_s14", 1, 14)]
EDITS = [("Turn the house on the right into a medieval fortress", None),
         ("a large stone fountain", (150, 150, 230, 230))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/edit_speed")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=a.seed, use_memory=True)
    for act in [UP] * 6 + [RIGHT] * 6:
        engine.step(act)
    m = engine.memory
    snap = dict(hist=[h.clone() for h in engine.hist], canvas=m.canvas.clone(), valid=m.valid.clone(),
                pinned=m.pinned.clone(), edits=list(m.edits))

    def restore():
        engine.hist = [h.clone() for h in snap["hist"]]
        m.canvas.copy_(snap["canvas"]); m.valid.copy_(snap["valid"]); m.pinned.copy_(snap["pinned"])
        m.edits = list(snap["edits"])

    before = engine._decode_canonical(engine.hist[0])
    orig = engine.editor.edit_object
    engine.edit_object(EDITS[0][0], seed=a.seed)                 # warm-up: loads SDXL, LoRA, detectors
    restore()
    log = {"seed": a.seed, "runs": []}
    rows = {}
    for prompt, box in EDITS:
        for name, K, S in CONFIGS:
            last = {}

            def wrapped(*ar, K=K, S=S, last=last, **kw):
                res = orig(*ar, num_candidates=K, num_steps=S, **kw)
                last.update(res)
                return res
            engine.editor.edit_object = wrapped
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r = engine.edit_object(prompt, seed=a.seed, override_box_px=box)
            torch.cuda.synchronize(); sec = time.perf_counter() - t0
            after = engine._decode_canonical(engine.hist[0])
            rows.setdefault(prompt, []).append(after)
            log["runs"].append({"prompt": prompt, "box": box, "config": name, "K": K, "steps": S, "sec": round(sec, 2),
                                "loc_sec": last.get("loc_sec"), "pipeline_sec": r["total_sec"], "loc": r["loc_method"]})
            print(log["runs"][-1], flush=True)
            restore()
        engine.editor.edit_object = orig
    for i, (prompt, _) in enumerate(EDITS):
        Image.fromarray(np.concatenate([before] + rows[prompt], 1)).save(os.path.join(a.out, f"edit{i}_configs.png"))
    log["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    json.dump(log, open(os.path.join(a.out, "edit_speed.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
