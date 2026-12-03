"""Demo video: walk the town, draw a box, name an object, keep walking, across the style bank.

The world-model run happens first (pixel-art decoder, pinned background as in the play UI), recording every frame's
latents and the region edits; decoders do not influence the world model, so decoding the same latents afterwards with
each style decoder is exactly what the play UI shows. Every world pixel in the video is a decoder output; the selection
box, captions, title and the pixel-art <-> style cross-fades are presentation overlays. Style <-> style transitions are
decoder weight interpolation.

  python scripts/edit_season_video.py --bank outputs/style_bank/decoders/bank_H.pt --out outputs/edit_video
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
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src.region_edit import region_edit
from src.world_engine import WorldEditEngine
from style_bank import pick_box

IDLE, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
LABEL = {"pixel": "Pixel art", "spring": "Spring", "autumn": "Autumn", "winter": "Winter", "ink": "Ink wash",
         "neon": "Neon night"}
SEQ = [
    ("walk", IDLE, 6), ("walk", UP, 4), ("walk", RIGHT, 10),
    ("edit", "a large stone fountain"),
    ("walk", RIGHT, 16), ("walk", LEFT, 16),                       # away and back: the fountain stays
    ("style", "spring", 12), ("walk", DOWN, 6), ("walk", LEFT, 18),
    ("edit", "a cherry blossom tree"),
    ("walk", LEFT, 10),
    ("style", "autumn", 12), ("walk", UP, 8), ("walk", RIGHT, 20),
    ("edit", "a red car"),
    ("walk", RIGHT, 12),
    ("style", "winter", 12), ("walk", DOWN, 8), ("walk", RIGHT, 14),
    ("edit", "a stone statue"),
    ("walk", RIGHT, 10),
    ("style", "neon", 12), ("walk", UP, 8), ("walk", LEFT, 22),
    ("edit", "a street lamp"),
    ("walk", LEFT, 12),
    ("style", "ink", 12), ("walk", DOWN, 6), ("walk", LEFT, 16), ("walk", IDLE, 4),
]
W2, H2 = 1536, 1024
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def pin_background(engine):
    m = engine.memory
    _wo, _fs = m.write_observation, engine._fast_sample
    m.write_observation = lambda z, rgb_frame=None, ema_alpha=0.1: _wo(z, rgb_frame, ema_alpha=0.0)

    def fast_sample(*args, z_pinned=None, m_pinned=None, **kw):
        if kw.get("has_mem_flag", args[5] if len(args) > 5 else 0):
            y0, x0 = m.cam_y, m.cam_x
            z = m.canvas[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w].clone()
            keep = ((m.valid[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w] > 0.5)
                    | m.pinned[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w]).to(m.dtype)
            p0, q0, p1, q1 = m._player_box_in_viewport(pad=0)
            keep[:, p0:p1, q0:q1] = 0
            z[:, p0:p1, q0:q1] = 0
            z_pinned, m_pinned = z.unsqueeze(0), keep.unsqueeze(0)
        return _fs(*args, z_pinned=z_pinned, m_pinned=m_pinned, **kw)
    engine._fast_sample = fast_sample


def smooth(t):
    return t * t * (3 - 2 * t)


def pill(d, xy, text, font, fill=(255, 255, 255), bg=(0, 0, 0, 150), pad=(14, 8), anchor="la"):
    l, t, r, b = d.textbbox(xy, text, font=font, anchor=anchor)
    d.rounded_rectangle((l - pad[0], t - pad[1], r + pad[0], b + pad[1]), radius=12, fill=bg)
    d.text(xy, text, font=font, fill=fill, anchor=anchor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="outputs/style_bank/decoders/bank_F.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/edit_video")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--any_region", type=int, default=1)   # boxes wherever the path goes (roofs, trees, signs, ground)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    pin_background(engine)
    engine.reset(seed=a.seed, use_memory=True)
    region_edit(engine, "a big oak tree", (40, 40, 80, 84), seed=0, num_steps=4)   # load SDXL / LoRA before timing
    engine.reset(seed=a.seed, use_memory=True)
    m, dev = engine.memory, engine.device
    rng = np.random.default_rng(a.seed + 1)

    # ---------------------------------------------------------------- 1. world-model run (pixel art)
    frames, edits, cur, blend = [], [], "pixel", None
    t0 = time.perf_counter()

    def look():
        nonlocal blend
        if blend is None:
            return (cur, cur, 1.0)
        src, dst, n, k = blend
        blend[3] += 1
        if blend[3] >= n:
            blend = None
        return (src, dst, smooth((k + 1) / (n + 1)))

    AHEAD = {RIGHT: (100, -56), LEFT: (-100, -56), UP: (64, -64), DOWN: (64, 64), IDLE: (90, -40)}  # beside the path
    for oi, op in enumerate(SEQ):
        if op[0] == "style":
            blend, cur = [cur, op[1], op[2], 0], op[1]
        elif op[0] == "walk":
            for _ in range(op[2]):
                engine.step(op[1])
                frames.append(dict(z=engine.hist[0].clone(), look=look()))
        elif op[0] == "edit":
            while blend is not None:                       # finish a pending transition on a held frame
                frames.append(dict(z=engine.hist[0].clone(), look=look()))
            canon = engine._decode_canonical(engine.hist[0])
            pb = tuple(m._player_box_in_viewport(pad=0))
            nxt = next((o[1] for o in SEQ[oi + 1:] if o[0] == "walk" and o[1] != IDLE), IDLE)
            pc = ((pb[1] + pb[3]) * 4, (pb[0] + pb[2]) * 4)          # player centre in canonical px
            pref = (pc[0] + AHEAD[nxt][0], pc[1] + AHEAD[nxt][1])
            box = (pick_box(canon, pb, rng, prefer=pref, min_ground=0.0, quiet_frac=1.0) if a.any_region  # anything there
                   else pick_box(canon, pb, rng, prefer=pref))                                         # open ground
            pre = engine.hist[0].clone()
            res = region_edit(engine, op[1], box, seed=a.seed + len(edits), num_steps=16)
            post = engine.hist[0].clone()
            edits.append(dict(prompt=op[1], target=res["target"], box=box, sec=res["total_sec"], style=cur,
                              frame=len(frames), mode=res.get("mode", "place"), loc=res.get("loc", "")))
            print(edits[-1], flush=True)
            for k in range(16):
                frames.append(dict(z=pre, look=(cur, cur, 1.0), ov=("select", box, op[1], k / 15)))
            for k in range(13):
                frames.append(dict(z=post, look=(cur, cur, 1.0), ov=("done", box, res["target"], res["total_sec"], k / 12,
                                                                     res.get("mode", "place"))))
    run_sec = time.perf_counter() - t0
    print("frames", len(frames), "run_sec", round(run_sec, 1), flush=True)

    # ---------------------------------------------------------------- 2. render
    bank = torch.load(a.bank, map_location="cpu", weights_only=False)
    gpu = {k: tuple({q: t.to(dev) for q, t in sd.items()} for sd in v) for k, v in bank.items()}

    def decode(z, style_a, style_b=None, t=0.0):
        if style_a == "pixel" and (style_b in (None, "pixel")):
            engine._activate_pixelart_decoder()
            return cv2.resize(engine._decode_active(z), (W2, H2), interpolation=cv2.INTER_NEAREST)
        if style_b is None or style_b == style_a:
            A = gpu[style_a]
            engine._swap_vae_decoder_inplace(A[0], A[1], tag=style_a, hd_sd=A[2])
        else:
            A, B = gpu[style_a], gpu[style_b]
            mix = [{q: (A[j][q].float() * (1 - t) + B[j][q].float() * t).half() for q in A[j]} for j in range(3)]
            engine._swap_vae_decoder_inplace(mix[0], mix[1], tag=f"{style_a}>{style_b}:{t:.3f}", hd_sd=mix[2])
        return cv2.resize(engine._decode_active(z), (W2, H2), interpolation=cv2.INTER_CUBIC)

    f_big, f_mid, f_small = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT_R, 24)
    wr = imageio.get_writer(os.path.join(a.out, "edit_season_walk.mp4"), fps=a.fps, codec="libx264", quality=8,
                            macro_block_size=8)
    # title
    title = Image.new("RGB", (W2, H2), (12, 14, 20))
    d = ImageDraw.Draw(title)
    d.text((W2 // 2, H2 // 2 - 70), "Draw a box. Name a thing. Keep walking.", font=ImageFont.truetype(FONT, 56),
           fill=(255, 255, 255), anchor="mm")
    d.text((W2 // 2, H2 // 2 + 10), "one remembered world, six looks", font=ImageFont.truetype(FONT_R, 36),
           fill=(190, 200, 215), anchor="mm")
    d.text((W2 // 2, H2 // 2 + 90), "every world pixel is a decoder output of the SD2 world model  ·  edits: SDXL + team LoRA",
           font=f_small, fill=(130, 140, 155), anchor="mm")
    for _ in range(int(a.fps * 2.4)):
        wr.append_data(np.asarray(title))
    for i, f in enumerate(frames):
        sa, sb, t = f["look"]
        if sa == sb:
            img = decode(f["z"], sa)
            label = LABEL[sa]
        elif "pixel" in (sa, sb):                          # pixel art <-> style: image cross-fade (presentation)
            ia, ib = decode(f["z"], sa), decode(f["z"], sb)
            img = (ia.astype(np.float32) * (1 - t) + ib.astype(np.float32) * t).astype(np.uint8)
            label = f"{LABEL[sa]}  →  {LABEL[sb]}"
        else:                                              # style <-> style: decoder weight interpolation
            img = decode(f["z"], sa, sb, t)
            label = f"{LABEL[sa]}  →  {LABEL[sb]}"
        im = Image.fromarray(img).convert("RGBA")
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        pill(d, (36, 30), label, f_mid)
        ov = f.get("ov")
        if ov is not None:
            x0, y0, x1, y1 = [v * 4 for v in ov[1]]
            if ov[0] == "select":
                p = min(1.0, ov[3] / 0.55)
                xe, ye = x0 + (x1 - x0) * p, y0 + (y1 - y0) * p
                d.rectangle((x0, y0, xe, ye), outline=(255, 220, 60, 255), width=5)
                n = int(len(ov[2]) * max(0.0, min(1.0, (ov[3] - 0.45) / 0.45)))
                pill(d, (W2 // 2, H2 - 80), "Region edit:  “" + ov[2][:n] + ("”" if n == len(ov[2]) else "|"),
                     f_mid, anchor="mm")
            else:
                al = int(255 * (1 - ov[4]))
                d.rectangle((x0, y0, x1, y1), outline=(255, 220, 60, al), width=5)
                verb = {"place": "placed", "swap": "swapped in", "overlap": "drawn over the building"}[ov[5]]
                pill(d, (W2 // 2, H2 - 80), f"{ov[2]}  {verb}   ({ov[3]:.0f} s edit, cut)   ·   remembered by the world",
                     f_small, anchor="mm")
        wr.append_data(np.asarray(Image.alpha_composite(im, lay).convert("RGB")))
    # ending: the last spot in every look
    z = frames[-1]["z"]
    looks = ["pixel", "spring", "autumn", "winter", "neon", "ink"]
    tiles = []
    for s in looks:                                        # 3 x 2 tiles of 512 x 341 (3:2 like the screen)
        t_img = Image.fromarray(cv2.resize(decode(z, s), (512, 341), interpolation=cv2.INTER_AREA)).convert("RGBA")
        lay = Image.new("RGBA", t_img.size, (0, 0, 0, 0))
        pill(ImageDraw.Draw(lay), (18, 14), LABEL[s], f_small)
        tiles.append(np.asarray(Image.alpha_composite(t_img, lay).convert("RGB")))
    body = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    end = Image.new("RGB", (W2, H2), (12, 14, 20))
    end.paste(Image.fromarray(body), (0, (H2 - body.shape[0]) // 2 + 40))
    ImageDraw.Draw(end).text((W2 // 2, 100), "same latents, same edits, six decoders", font=f_mid, fill=(230, 235, 245),
                             anchor="mm")
    grid = np.asarray(end)
    for _ in range(int(a.fps * 3.5)):
        wr.append_data(grid)
    wr.close()
    Image.fromarray(grid).save(os.path.join(a.out, "ending_grid.jpg"), quality=92)
    json.dump(dict(seed=a.seed, bank=a.bank, frames=len(frames), fps=a.fps, run_sec=round(run_sec, 1), edits=edits,
                   seq=[list(map(str, op)) for op in SEQ]), open(os.path.join(a.out, "edit_video.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
