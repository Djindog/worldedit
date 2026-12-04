"""Does play quality drop the longer you play? One long walk with the play-server settings (camera lock on), measured
per window of steps:
  sharp     Laplacian variance of the canonical frame outside the player box
  flat      fraction of the frame in flat untextured non-sand blocks (half-drawn buildings)
  flicker   camera-compensated frame difference in a ring around the player
  revisit   mean abs difference to the frame first seen at the same camera position (world drift), player box excluded
  player    frames with the player missing / off-centre / doubled (cap detection)
  wc_sharp  sharpness of the same latents decoded by the watercolor preset (Knob 2), wc_sprite = sprite pixel error
The world model does not see the decoder, so the preset decode of the recorded latents is what live play shows.

  python scripts/eval_long_rollout.py --out outputs/long_rollout --town 42 --steps 1500 --window 150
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
import torch

from src import world_fixes
from src.paths import project_path
from src.world_engine import WorldEditEngine
from eval_world_fixes import cap_colour, detect_caps, flat_blocks, key_sequence, ring_mask, HOME


def sharp(fr):
    g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    keep = np.ones_like(g, bool)
    s = fr.shape[0] // 256
    keep[HOME[1] * 8 * s:(HOME[1] * 8 + 64) * s, HOME[0] * 8 * s:(HOME[0] * 8 + 32) * s] = False
    return float(lap[keep].var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/long_rollout"))
    ap.add_argument("--town", type=int, default=42)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--window", type=int, default=150)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    world_fixes.install(engine, camera_lock=True, pin_bg=False)
    engine.reset(seed=a.town)
    m = engine.memory
    f0 = engine.current_display_rgb
    colour, area = cap_colour(f0)
    c0 = detect_caps(f0, colour, max(area, 20)) if colour is not None else []
    ref = c0[0] if c0 else (HOME[0] * 8 + 16, HOME[1] * 8 + 32)
    ring = ring_mask()
    box = np.zeros((256, 384), bool)
    box[HOME[1] * 8:HOME[1] * 8 + 64, HOME[0] * 8:HOME[0] * 8 + 32] = True
    first, rows, lat, frames = {}, [], [], {}
    prev, prev_cam = f0, (m.cam_x, m.cam_y)
    keys = key_sequence(a.town * 13 + 5, a.steps)
    for i, k in enumerate(keys):
        out = engine.step(k)
        fr = out["frame"]
        cam = (m.cam_x, m.cam_y)
        caps = detect_caps(fr, colour, max(area, 20)) if colour is not None else []
        bad = (not caps) or len(caps) >= 2 or min(abs(x - ref[0]) + abs(y - ref[1]) for x, y in caps) > 12
        dx, dy = (cam[0] - prev_cam[0]) * 8, (cam[1] - prev_cam[1]) * 8
        fl = None
        if abs(dx) <= 8 and abs(dy) <= 8:
            sh = np.roll(prev, (-dy, -dx), axis=(0, 1)).astype(np.float32)
            v = ring.copy()
            if dy > 0: v[-dy:] = False
            if dy < 0: v[:-dy] = False
            if dx > 0: v[:, -dx:] = False
            if dx < 0: v[:, :-dx] = False
            fl = float(np.abs(fr.astype(np.float32) - sh)[v].mean())
        rv = None
        if cam in first and i - first[cam][0] >= 40:
            rv = float(np.abs(fr.astype(np.float32) - first[cam][1].astype(np.float32))[~box].mean())
        elif cam not in first:
            first[cam] = (i, fr.copy())
        rows.append(dict(step=i, sharp=sharp(fr), flat=flat_blocks(fr), flicker=fl, revisit=rv, bad=bool(bad)))
        lat.append(engine.hist[0].detach().clone())
        if (i + 1) % (a.steps // 6) == 0:
            frames[i + 1] = fr.copy()
        prev, prev_cam = fr, cam
    pre = engine.restyler.get_preset("watercolor")
    engine._swap_vae_decoder_inplace(pre.decoder_sd, pre.post_quant_sd, tag="lr:wc", hd_sd=pre.hd_head_sd)
    wc_frames = {}
    with torch.no_grad():
        for i, z in enumerate(lat):
            hd = engine._decode_active(z)
            rows[i]["wc_sharp"] = sharp(hd)
            if (i + 1) in frames:
                wc_frames[i + 1] = hd
    engine._activate_pixelart_decoder()
    win = []
    for s0 in range(0, a.steps, a.window):
        w = rows[s0:s0 + a.window]
        mean = lambda key: (round(float(np.mean([r[key] for r in w if r[key] is not None])), 3)
                            if any(r[key] is not None for r in w) else None)
        win.append(dict(steps=f"{s0}-{s0 + len(w)}", sharp=mean("sharp"), flat=mean("flat"), flicker=mean("flicker"),
                        revisit=mean("revisit"), n_revisit=sum(r["revisit"] is not None for r in w),
                        player_bad=round(float(np.mean([r["bad"] for r in w])), 3), wc_sharp=mean("wc_sharp")))
        print(json.dumps(win[-1]), flush=True)
    json.dump(dict(windows=win, cam_cells=len(first)), open(os.path.join(a.out, "windows.json"), "w"), indent=1)
    ks = sorted(frames)
    top = np.concatenate([frames[k] for k in ks], 1)
    bot = np.concatenate([cv2.resize(wc_frames[k], (384, 256), interpolation=cv2.INTER_AREA) for k in ks], 1)
    sheet = np.concatenate([top, bot], 0)
    for j, k in enumerate(ks):
        cv2.putText(sheet, f"step {k}", (j * 384 + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 0), 2)
    cv2.imwrite(os.path.join(a.out, "rollout_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("done", flush=True)


if __name__ == "__main__":
    main()
