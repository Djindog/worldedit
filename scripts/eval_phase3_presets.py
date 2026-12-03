"""Phase 3 Track B checks for HD presets in checkpoints/phase3_styles (guide section 6).

  1. drop-in   : pixel art -> preset A -> preset B -> pixel art through the public set_global_style path; canonical RGB
                 and latent unchanged; CUDA-graph HD output vs eager decode of the same weights
  2. switching : wall time to the first HD frame for the first preset of the process (includes the engine's SDXL load),
                 a new preset (disk read + weight copy), and the same preset again
  3. speed     : B=1, 3-step engine, graph walk of 60 steps with a preset active: frames / wall seconds, peak VRAM
  4. quality on a town never used for training (default seed 99), per preset whose teacher map exists:
                 detail kept (HD high-frequency / teacher high-frequency), L1 to the teacher, sprite error for each of
                 the four walking directions, temporal shift PSNR on the overlap of windows one latent cell apart
  5. grids     : Original x (Pixel / Watercolor / Clay / Oil) on a held-out frame, all presets, 4-direction sprite crops

  python scripts/eval_phase3_presets.py --data /root/worldedit/outputs/style_bank --holdout 99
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

from src.global_restyler import decode_sd2_with_features
from src.paths import project_path
from src.world_engine import WorldEditEngine

LH, LW = 32, 48
SHIFTS = {"right": (0, 1), "left": (0, -1), "down": (1, 0), "up": (-1, 0)}
ACT_NAME = {1: "up", 2: "down", 3: "left", 4: "right"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def hf(x):
    g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)).mean())


def sprite_mask(f):
    n, lab, st, _ = cv2.connectedComponentsWithStats(f["mask"], connectivity=8)
    msk = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8) if n > 1 else f["mask"]
    return cv2.resize(msk, (LW * 16, LH * 16), interpolation=cv2.INTER_NEAREST).astype(bool)


def label(img, text, size=22):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size)
    l, t, r, b = d.textbbox((10, 8), text, font=f)
    d.rectangle((l - 6, t - 4, r + 6, b + 4), fill=(0, 0, 0))
    d.text((10, 8), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/worldedit/outputs/style_bank")
    ap.add_argument("--holdout", type=int, default=99)
    ap.add_argument("--presets", default="", help="comma list; default: every preset in checkpoints/phase3_styles")
    ap.add_argument("--out", default=project_path("outputs/phase3/eval"))
    ap.add_argument("--walk", type=int, default=60)
    ap.add_argument("--extra", default="", help="name=path,... preset files outside the preset dir (quality only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_proc = time.perf_counter()
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=42)
    r = engine.restyler
    names = [n for n in (a.presets.split(",") if a.presets else sorted(set(os.path.splitext(os.path.basename(p))[0]
                                                                            for p in r.preset_paths.values())))]
    print("presets", names, flush=True)
    res = dict(presets=names, gpu=torch.cuda.get_device_name(0), dtype=str(engine.dtype))

    # ---------------------------------------------------------------- 1-2. drop-in and switching (public path)
    z0 = engine.hist[0].clone()
    pix0 = engine._decode_active(engine.hist[0]).copy()
    timings = []

    def switch(name):
        torch.cuda.synchronize(); t = time.perf_counter()
        out = engine.set_global_style(name)
        torch.cuda.synchronize()
        timings.append(dict(preset=name, wall_sec=round(time.perf_counter() - t, 3), switch_sec=out["switch_sec"],
                            preset_load_sec=r.last_preset_load_sec, frame=list(out["frame"].shape)))
        print(timings[-1], flush=True)
        return out
    A, B = names[0], names[min(1, len(names) - 1)]
    switch(A)
    eng_graph = engine._decode_active(engine.hist[0]).astype(np.int16)
    with torch.no_grad():                               # eager decode of the same loaded weights
        feat, rgb = decode_sd2_with_features(engine.vae, engine.hist[0] / engine.scaling_factor)
        eager = engine.hd_head(feat, rgb).float().clamp(-1, 1)[0]
        eager = ((eager.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.int16)
    switch(B)
    switch(A)                                           # same preset again (CPU cache)
    switch("pixel art")
    pix1 = engine._decode_active(engine.hist[0])
    res["drop_in"] = dict(canonical_restored=bool(np.array_equal(pix0, pix1)),
                          latent_unchanged=bool(torch.equal(z0, engine.hist[0])),
                          graph_vs_eager_max_abs=int(np.abs(eng_graph - eager).max()),
                          graph_vs_eager_mean_abs=round(float(np.abs(eng_graph - eager).mean()), 3))
    res["switch"] = timings
    print(res["drop_in"], flush=True)

    # ---------------------------------------------------------------- 3. speed / VRAM with a preset active
    switch(A)
    res["peak_gb_process_until_walk"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)   # includes SDXL the engine loads
    torch.cuda.reset_peak_memory_stats()
    walk = ([4] * 15 + [2] * 10 + [3] * 20 + [1] * 15) * (a.walk // 60 + 1)
    torch.cuda.synchronize(); t = time.perf_counter()
    for act in walk[:a.walk]:
        engine.step(act)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t
    res["speed"] = dict(preset=A, frames=a.walk, fps=round(a.walk / sec, 2), walk_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        process_sec=round(time.perf_counter() - t_proc, 1))
    print(res["speed"], flush=True)

    # ---------------------------------------------------------------- 4. held-out town quality
    d = torch.load(os.path.join(a.data, f"world_{a.holdout}", "world.pt"), weights_only=False)
    canvas = d["canvas"].to(engine.device, engine.dtype)
    v = d["valid"].float().numpy()
    ii = np.pad(v, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = ii[LH:, LW:] - ii[:-LH, LW:] - ii[LH:, :-LW] + ii[:-LH, :-LW]
    ok = set(zip(*[t.tolist() for t in np.where(s >= 0.95 * LH * LW)]))
    eval_wins = [(y, x) for (y, x) in sorted(ok) if y % 8 == 0 and x % 12 == 0]
    shift_pairs = [(y, x, k) for (y, x) in sorted(ok) if y % 6 == 0 and x % 9 == 0
                   for k, (dy, dx) in SHIFTS.items() if (y + dy, x + dx) in ok]
    frames = d["frames"]
    picks = {}
    for i, f in enumerate(frames):
        picks.setdefault(ACT_NAME.get(f["act"]), i) if f["act"] in ACT_NAME and i > len(frames) // 3 else None
    quality, grid_imgs, sprite_rows = {}, {}, {}
    extra = dict(x.split("=", 1) for x in a.extra.split(",") if x)
    for name in names + list(extra):
        if name in extra:
            from src.global_restyler import StyleDecoderSession
            sess = StyleDecoderSession(**torch.load(extra[name], map_location="cpu", weights_only=False), switch_sec=0.0,
                                       num_teacher_tiles=0)
        else:
            sess = r.get_preset(name)
        engine._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag=f"eval:{name}", hd_sd=sess.hd_head_sd)
        dec = lambda z: engine._decode_active(z)
        q = dict()
        tpath = os.path.join(a.data, f"world_{a.holdout}", f"hd_{name.split('_')[0]}.png")
        if os.path.exists(tpath):
            hd = np.array(Image.open(tpath).convert("RGB"))
            l1s, hfr = [], []
            for (y, x) in eval_wins:
                out = dec(canvas[:, y:y + LH, x:x + LW].unsqueeze(0))
                tgt = hd[y * 16:(y + LH) * 16, x * 16:(x + LW) * 16]
                l1s.append(np.abs(out.astype(np.float32) - tgt).mean()); hfr.append(hf(out) / max(1e-3, hf(tgt)))
            q.update(map_l1=round(float(np.mean(l1s)), 2), detail_kept=round(float(np.mean(hfr)), 3), windows=len(eval_wins))
        errs = {k: [] for k in ACT_NAME.values()}
        for f in frames:
            if f["act"] not in ACT_NAME:
                continue
            out = dec(f["z"].to(engine.device))
            m2 = sprite_mask(f)
            spr = cv2.resize(f["canon"], (LW * 16, LH * 16), interpolation=cv2.INTER_NEAREST)
            errs[ACT_NAME[f["act"]]].append(np.abs(out[m2].astype(np.float32) - spr[m2]).mean())
        q["sprite_err"] = {k: round(float(np.mean(vv)), 2) for k, vv in errs.items() if vv}
        q["sprite_err_mean"] = round(float(np.mean([e for vv in errs.values() for e in vv])), 2)
        psnr = {k: [] for k in SHIFTS}
        cache = {}
        for (y, x, k) in shift_pairs:
            dy, dx = SHIFTS[k]
            for key in ((y, x), (y + dy, x + dx)):
                if key not in cache:
                    cache[key] = dec(canvas[:, key[0]:key[0] + LH, key[1]:key[1] + LW].unsqueeze(0)).astype(np.float32) / 255
            o1, o2 = cache[(y, x)], cache[(y + dy, x + dx)]
            H, W = o1.shape[:2]; mg = 16
            y1a, y1b = max(0, 16 * dy) + mg, H + min(0, 16 * dy) - mg
            x1a, x1b = max(0, 16 * dx) + mg, W + min(0, 16 * dx) - mg
            mse = float(((o2[y1a - 16 * dy:y1b - 16 * dy, x1a - 16 * dx:x1b - 16 * dx] - o1[y1a:y1b, x1a:x1b]) ** 2).mean())
            psnr[k].append(10 * np.log10(1.0 / max(mse, 1e-10)))
        q["shift_psnr"] = {k: round(float(np.mean(vv)), 2) for k, vv in psnr.items() if vv}
        q["shift_psnr_mean"] = round(float(np.mean([p for vv in psnr.values() for p in vv])), 2)
        quality[name] = q
        print(name, q, flush=True)
        ref = picks.get("down", next(iter(picks.values())))
        grid_imgs[name] = dec(frames[ref]["z"].to(engine.device))
        crops = []
        for k in ("up", "down", "left", "right"):
            if k not in picks:
                continue
            f = frames[picks[k]]
            out = dec(f["z"].to(engine.device))
            ys, xs = np.where(sprite_mask(f))                 # centre the crop on the sprite itself
            cy, cx = int(ys.mean()), int(xs.mean())
            y0, x0 = int(np.clip(cy - 72, 0, 512 - 144)), int(np.clip(cx - 108, 0, 768 - 216))
            crops.append(cv2.resize(out[y0:y0 + 144, x0:x0 + 216], (216, 144), interpolation=cv2.INTER_NEAREST))
        sprite_rows[name] = np.concatenate(crops, 1)
    res["quality_holdout"] = dict(town=a.holdout, per_preset=quality)

    # ---------------------------------------------------------------- 5. grids
    engine._activate_pixelart_decoder()
    ref = picks.get("down", next(iter(picks.values())))
    pix = cv2.resize(engine._decode_active(frames[ref]["z"].to(engine.device)), (768, 512), interpolation=cv2.INTER_NEAREST)
    cols = [("Pixel Art", pix)] + [(n.title(), grid_imgs[n]) for n in ("watercolor", "clay", "oil") if n in grid_imgs]
    Image.fromarray(np.concatenate([label(im, f"Original | {t}") for t, im in cols], 1)).save(
        os.path.join(a.out, "original_row.jpg"), quality=90)
    tiles = [label(cv2.resize(pix, (384, 256), interpolation=cv2.INTER_AREA), "pixel art", 16)] + \
            [label(cv2.resize(grid_imgs[n], (384, 256), interpolation=cv2.INTER_AREA), n, 16) for n in names]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)).save(
        os.path.join(a.out, "all_presets.jpg"), quality=90)
    rows = [label(np.ascontiguousarray(sprite_rows[n]), n, 14) for n in sprite_rows]
    Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, "sprite_4dir.jpg"), quality=92)
    res["peak_gb_after_walk"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    json.dump(res, open(os.path.join(a.out, "eval_phase3.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
