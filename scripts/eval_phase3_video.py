"""Phase 3 before/after video on one walk of the held-out town (seed 99, not used to train any Phase 3 decoder).

  segments 1-3 : the same latents decoded side by side - left: the team's HD adaptation path (teacher tiles from the
                 view at the moment the style is asked for, activate_style(use_preset=False, use_openvocab=False)),
                 right: the Phase 3 preset of the same medium; adaptation / switch times are measured in this run
  segment 4    : the open-vocabulary decoder switching prompts while walking, with the measured prompt-to-frame time
  end card     : measured numbers of this run (switch time, character error on this walk)

Every world pixel is a decoder output of the same world-model latents; labels and cards are overlays.

  python scripts/eval_phase3_video.py --out outputs/phase3/video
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
import torch
from PIL import Image, ImageDraw, ImageFont

from src.paths import project_path
from src.world_engine import WorldEditEngine

IDLE, UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3, 4
SEG = 105
COMPARE = [("watercolor", "Watercolor", "Render the world as a delicate watercolor painting"),
           ("clay", "Clay diorama", "Render the world as a handmade 3D clay diorama"),
           ("oil", "Oil painting", "Render the world as a thick impasto oil painting")]
OV_PROMPTS = ["watercolor painting", "oil painting", "neon cyberpunk night", "ink wash painting", "snowy winter watercolor",
              "3D clay diorama"]
ROUTE = ([RIGHT] * 26 + [DOWN] * 10 + [LEFT] * 44 + [UP] * 14 + [RIGHT] * 30 + [DOWN] * 6) * 4
W, H = 1536, 704
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def sprite_mask(engine, canon):
    m = engine.memory
    cy, cx = m.cam_y, m.cam_x
    p0, q0, p1, q1 = m._player_box_in_viewport(pad=1)
    bg = engine._decode_canonical(m.canvas[:, cy:cy + m.latent_h, cx:cx + m.latent_w].unsqueeze(0))
    diff = np.abs(canon.astype(np.int32) - bg.astype(np.int32)).sum(-1)
    msk = np.zeros(diff.shape, np.uint8)
    msk[p0 * 8:p1 * 8, q0 * 8:q1 * 8] = (diff[p0 * 8:p1 * 8, q0 * 8:q1 * 8] > 60).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(msk, connectivity=8)
    if n <= 1:
        return None
    msk = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return msk if msk.sum() > 20 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/phase3/video"))
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--town", type=int, default=99, help="99 = the Track B / Track A held-out town")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=a.town)
    r = engine.restyler
    engine._ensure_shared_sdxl()
    # one throw-away teacher adaptation, so the timed ones below do not pay the first-call warm-up
    canon = engine._decode_canonical(engine.hist[0])
    r.activate_style(style_prompt="Render the world as a soft pastel illustration", current_latent=engine.hist[0],
                     current_canon_rgb=canon, memory_bank=engine.memory, decode_canon_fn=engine._decode_canonical,
                     lookahead_fn=engine._generate_self_lookahead_views, seed=7, strength=0.72, force_rebuild=True,
                     use_preset=False, use_openvocab=False)
    r.sessions.pop(r.active_style, None)
    r.active_style = None
    engine._activate_pixelart_decoder()
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- walk; the team adapts when each segment starts
    team, team_sec, frames = {}, {}, []
    n_total = SEG * (len(COMPARE) + 1)
    for i in range(n_total):
        k = i // SEG
        if i % SEG == 0 and k < len(COMPARE):
            key, _, prompt = COMPARE[k]
            canon = engine._decode_canonical(engine.hist[0])
            torch.cuda.synchronize(); t = time.perf_counter()
            r.activate_style(style_prompt=prompt, current_latent=engine.hist[0], current_canon_rgb=canon,
                             memory_bank=engine.memory, decode_canon_fn=engine._decode_canonical,
                             lookahead_fn=engine._generate_self_lookahead_views, seed=42, strength=0.72,
                             force_rebuild=True, use_preset=False, use_openvocab=False)
            torch.cuda.synchronize()
            team_sec[key] = round(time.perf_counter() - t, 1)
            team[key] = r.sessions[r.active_style]            # stored under the cleaned prompt
            r.active_style = None
            engine._activate_pixelart_decoder()
            print("team", key, team_sec[key], "s", flush=True)
        out = engine.step(ROUTE[i % len(ROUTE)])
        frames.append(dict(z=engine.hist[0].clone(), mask=sprite_mask(engine, out["frame"]), canon=out["frame"].copy()))

    # ---------------------------------------------------------------- decode
    def use(sess, tag):
        engine._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag=tag, hd_sd=sess.hd_head_sd)

    def spr_err(img, f):
        if f["mask"] is None:
            return None
        m2 = cv2.resize(f["mask"], (768, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
        spr = cv2.resize(f["canon"], (768, 512), interpolation=cv2.INTER_NEAREST)
        return float(np.abs(img[m2].astype(np.float32) - spr[m2]).mean())

    left, right, stats = {}, {}, {}
    for k, (key, title, prompt) in enumerate(COMPARE):
        idx = range(k * SEG, (k + 1) * SEG)
        use(team[key], f"team:{key}")
        left[key] = [engine._decode_active(frames[i]["z"]) for i in idx]
        pre = r.get_preset(key)
        torch.cuda.synchronize(); t = time.perf_counter()
        use(pre, f"preset:{key}")
        first = engine._decode_active(frames[idx[0]]["z"])
        torch.cuda.synchronize()
        pre_sec = round(time.perf_counter() - t + r.last_preset_load_sec, 3)
        right[key] = [first] + [engine._decode_active(frames[i]["z"]) for i in list(idx)[1:]]
        el = [e for e in (spr_err(im, frames[i]) for im, i in zip(left[key], idx)) if e is not None]
        er = [e for e in (spr_err(im, frames[i]) for im, i in zip(right[key], idx)) if e is not None]
        stats[key] = dict(team_adapt_sec=team_sec[key], preset_switch_sec=pre_sec,
                          sprite_err_team=round(float(np.mean(el)), 1), sprite_err_preset=round(float(np.mean(er)), 1),
                          frames_with_sprite=len(er))
        print(key, stats[key], flush=True)
    ov_frames, ov_info = [], []
    per = SEG // len(OV_PROMPTS) + 1
    base = len(COMPARE) * SEG
    engine.set_global_style(OV_PROMPTS[0])                 # loads the open-vocabulary model (first-call cost)
    for j, p in enumerate(OV_PROMPTS):
        torch.cuda.synchronize(); t = time.perf_counter()
        sess = r._openvocab.session(p)
        use(sess, f"ov:{p}")
        idx = list(range(base + j * per, min(base + (j + 1) * per, n_total)))
        if not idx:
            break
        imgs = [engine._decode_active(frames[idx[0]]["z"])]
        torch.cuda.synchronize()
        ov_info.append(dict(prompt=p, prompt_to_frame_sec=round(time.perf_counter() - t, 3)))
        imgs += [engine._decode_active(frames[i]["z"]) for i in idx[1:]]
        ov_frames += [(p, im, ov_info[-1]["prompt_to_frame_sec"]) for im in imgs]
    print(ov_info, flush=True)

    # ---------------------------------------------------------------- render
    fb, fm, fs = ImageFont.truetype(FB, 34), ImageFont.truetype(FB, 24), ImageFont.truetype(FR, 21)

    def card(lines, sub=None):
        im = Image.new("RGB", (W, H), (12, 14, 20))
        d = ImageDraw.Draw(im)
        y = H // 2 - 40 * len(lines) // 2 - (30 if sub else 0)
        for ln in lines:
            d.text((W // 2, y), ln, font=fb, fill=(240, 242, 248), anchor="mm"); y += 52
        if sub:
            for s_ in sub:
                d.text((W // 2, y + 10), s_, font=fs, fill=(170, 178, 192), anchor="mm"); y += 34
        return np.asarray(im)

    wr = imageio.get_writer(os.path.join(a.out, "phase3_before_after.mp4"), fps=a.fps, codec="libx264", quality=8,
                            macro_block_size=8)
    for _ in range(int(a.fps * 2.5)):
        wr.append_data(card(["Knob 2: the same walk, two decoders"],
                            ["left: team HD adaptation (teachers from the current view)   ·   right: Phase 3 preset",
                             f"same world-model latents; town {a.town} was held out from training every Phase 3 decoder",
                             "character error = mean pixel difference to the game's own sprite (lower = character kept)"]))
    for k, (key, title, prompt) in enumerate(COMPARE):
        st = stats[key]
        for li, ri in zip(left[key], right[key]):
            im = Image.new("RGB", (W, H), (12, 14, 20))
            im.paste(Image.fromarray(li), (0, 96)); im.paste(Image.fromarray(ri), (768, 96))
            d = ImageDraw.Draw(im)
            d.text((W // 2, 46), title, font=fb, fill=(240, 242, 248), anchor="mm")
            d.text((384, 640), f"before: team adaptation  ({st['team_adapt_sec']:.0f} s to adapt)", font=fm,
                   fill=(255, 196, 120), anchor="mm")
            d.text((1152, 640), f"after: Phase 3 preset  ({st['preset_switch_sec']:.2f} s to switch)", font=fm,
                   fill=(140, 230, 160), anchor="mm")
            d.text((384, 676), f"character error {st['sprite_err_team']}", font=fs, fill=(200, 200, 210), anchor="mm")
            d.text((1152, 676), f"character error {st['sprite_err_preset']}", font=fs, fill=(200, 200, 210), anchor="mm")
            wr.append_data(np.asarray(im))
    for _ in range(int(a.fps * 1.6)):
        wr.append_data(card(["Open-vocabulary decoder: type a style, keep walking"],
                            ["one decoder for 32 media; the prompt's text embedding is folded into the decoder weights"]))
    for p, img, sec in ov_frames:
        im = Image.new("RGB", (W, H), (12, 14, 20))
        im.paste(Image.fromarray(cv2.resize(img, (1056, 704), interpolation=cv2.INTER_CUBIC)), ((W - 1056) // 2, 0))
        d = ImageDraw.Draw(im)
        l, t_, r_, b = d.textbbox((W // 2, 640), f"“{p}”   prompt → frame {sec:.2f} s", font=fm, anchor="mm")
        d.rounded_rectangle((l - 16, t_ - 10, r_ + 16, b + 10), radius=12, fill=(0, 0, 0))
        d.text((W // 2, 640), f"“{p}”   prompt → frame {sec:.2f} s", font=fm, fill=(255, 255, 255), anchor="mm")
        wr.append_data(np.asarray(im))
    lines = [f"{COMPARE[k][1]}: adapt {stats[c]['team_adapt_sec']:.0f} s → switch {stats[c]['preset_switch_sec']:.2f} s,"
             f"  character error {stats[c]['sprite_err_team']} → {stats[c]['sprite_err_preset']}"
             for k, c in enumerate(stats)]
    for _ in range(int(a.fps * 4)):
        wr.append_data(card(["Measured in this run"], lines + [
            f"open-vocabulary prompt → first frame: {np.mean([o['prompt_to_frame_sec'] for o in ov_info]):.2f} s on average",
            "presets: 19.8 FPS with HD, peak 16.3 GB (separate eval)",
            "times on a shared 20 GB vGPU after one warm-up adaptation; they vary with GPU load"]))
    wr.close()
    json.dump(dict(town=a.town, stats=stats, openvocab=ov_info, frames=n_total), open(os.path.join(a.out, "video.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
