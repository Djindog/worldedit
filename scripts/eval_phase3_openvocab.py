"""Phase 3 Track A checks for the open-vocabulary decoder (checkpoints/phase3_styles/openvocab/model.pt).

  1. switching : wall time from set_global_style(<new prompt>) to the first HD frame, first call (text encoder load) and
                 later calls, through the public engine path (preset lookup misses, open-vocabulary path runs)
  2. seen media on a town never used for training (default 99): L1 / detail kept vs that medium's teacher map, next to the
                 Track B preset of the same medium when one exists
  3. unseen media (never trained): prompt-match matrix - for each unseen medium's teacher map, L1 of the decoder output
                 under every unseen prompt; the matching prompt should give the lowest error
  4. grid of one held-out frame under every prompt, with the teacher crop where it exists

  python scripts/eval_phase3_openvocab.py --data /root/worldedit/outputs/style_bank --holdout 99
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
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.paths import project_path
from src.world_engine import WorldEditEngine

LH, LW = 32, 48
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SEEN = {"watercolor": "watercolor painting", "clay": "3D clay diorama", "oil": "oil painting", "ink": "ink wash painting",
        "winter": "snowy winter watercolor", "neon": "neon cyberpunk night"}
UNSEEN = {"pointillism": "pointillism painting", "cyanotype": "cyanotype print", "batik": "batik fabric",
          "tapestry": "woven tapestry", "risograph": "risograph print", "aquarelle": "aquarelle sketch"}


def hf(x):
    g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)).mean())


def label(img, text, size=16):
    im = Image.fromarray(np.ascontiguousarray(img))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size)
    l, t, r, b = d.textbbox((8, 6), text, font=f)
    d.rectangle((l - 4, t - 3, r + 4, b + 3), fill=(0, 0, 0))
    d.text((8, 6), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/worldedit/outputs/style_bank")
    ap.add_argument("--holdout", type=int, default=99)
    ap.add_argument("--out", default=project_path("outputs/phase3/eval_openvocab"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=42)
    r = engine.restyler
    res = dict(gpu=torch.cuda.get_device_name(0))

    # ---------------------------------------------------------------- 1. switching through the public path
    sw = []
    for p in ["watercolor painting", "pointillism painting", "Render the world as a cyanotype print", "woven tapestry",
              "watercolor painting"]:
        torch.cuda.synchronize(); t = time.perf_counter()
        out = engine.set_global_style(p)
        torch.cuda.synchronize()
        sw.append(dict(prompt=p, wall_sec=round(time.perf_counter() - t, 3), switch_sec=out["switch_sec"],
                       reused=out["reused"], frame=list(out["frame"].shape)))
        print(sw[-1], flush=True)
    res["switch"] = sw
    ov = r._openvocab
    assert ov is not None, "open-vocabulary model not installed"

    # ---------------------------------------------------------------- data of the held-out town
    wdir = os.path.join(a.data, f"world_{a.holdout}")
    d = torch.load(os.path.join(wdir, "world.pt"), weights_only=False)
    canvas = d["canvas"].to(engine.device, engine.dtype)
    v = d["valid"].float().numpy()
    ii = np.pad(v, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = ii[LH:, LW:] - ii[:-LH, LW:] - ii[LH:, :-LW] + ii[:-LH, :-LW]
    wins = [(y, x) for (y, x) in zip(*[t.tolist() for t in np.where(s >= 0.95 * LH * LW)]) if y % 8 == 0 and x % 12 == 0]
    teach = {k: np.array(Image.open(os.path.join(wdir, f"hd_{k}.png")).convert("RGB"))
             for k in list(SEEN) + list(UNSEEN) if os.path.exists(os.path.join(wdir, f"hd_{k}.png"))}

    def use(sess, tag):
        engine._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag=tag, hd_sd=sess.hd_head_sd)

    def score(key):
        hd = teach[key]
        l1, hr = [], []
        for (y, x) in wins:
            out = engine._decode_active(canvas[:, y:y + LH, x:x + LW].unsqueeze(0))
            tgt = hd[y * 16:(y + LH) * 16, x * 16:(x + LW) * 16]
            l1.append(np.abs(out.astype(np.float32) - tgt).mean()); hr.append(hf(out) / max(1e-3, hf(tgt)))
        return round(float(np.mean(l1)), 2), round(float(np.mean(hr)), 3)

    # ---------------------------------------------------------------- 2. seen media: open-vocab vs preset
    seen = {}
    for k, phrase in SEEN.items():
        if k not in teach:
            continue
        use(ov.session(phrase), f"ov:{phrase}")
        l1, dk = score(k)
        row = dict(prompt=phrase, openvocab_l1=l1, openvocab_detail=dk)
        pre = r.get_preset(k)
        if pre is not None:
            use(pre, f"preset:{k}")
            row["preset_l1"], row["preset_detail"] = score(k)
        seen[k] = row
        print(k, row, flush=True)
    res["seen_media_holdout_town"] = seen

    # ---------------------------------------------------------------- 3. unseen media: prompt-match matrix
    ks = [k for k in UNSEEN if k in teach]
    mat = np.zeros((len(ks), len(ks)))
    for j, kp in enumerate(ks):
        use(ov.session(UNSEEN[kp]), f"ov:{kp}")
        outs = {(y, x): engine._decode_active(canvas[:, y:y + LH, x:x + LW].unsqueeze(0)).astype(np.float32) for (y, x) in wins}
        for i, kt in enumerate(ks):
            mat[i, j] = np.mean([np.abs(outs[(y, x)] - teach[kt][y * 16:(y + LH) * 16, x * 16:(x + LW) * 16]).mean()
                                 for (y, x) in wins])
    res["unseen_prompt_match"] = dict(media=ks, l1_teacher_rows_prompt_cols=np.round(mat, 2).tolist(),
                                      diagonal_is_row_min=[bool(np.argmin(mat[i]) == i) for i in range(len(ks))])
    print(res["unseen_prompt_match"], flush=True)

    # ---------------------------------------------------------------- 4. grid
    y, x = wins[len(wins) // 2]
    z = canvas[:, y:y + LH, x:x + LW].unsqueeze(0)
    tiles = []
    for k, phrase in list(SEEN.items()) + list(UNSEEN.items()):
        use(ov.session(phrase), f"ov:{phrase}")
        tiles.append(label(cv2.resize(engine._decode_active(z), (384, 256), interpolation=cv2.INTER_AREA), f'"{phrase}"'))
        if k in teach:
            tiles.append(label(cv2.resize(teach[k][y * 16:(y + LH) * 16, x * 16:(x + LW) * 16], (384, 256),
                                          interpolation=cv2.INTER_AREA), f"teacher: {k}"))
        else:
            tiles.append(np.zeros((256, 384, 3), np.uint8))
    while len(tiles) % 4:
        tiles.append(np.zeros((256, 384, 3), np.uint8))
    Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)).save(
        os.path.join(a.out, "openvocab_grid.jpg"), quality=90)
    res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    json.dump(res, open(os.path.join(a.out, "eval_openvocab.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
