"""Feature showcase of the merged branch, recorded from one engine process (every world pixel is a decoder output;
titles, captions, boxes and frames around close-ups are overlays). Waiting time (edits, room generation, the team's
adaptation) is cut and the measured time is printed on screen.

  1 world model walk            2 camera lock: before / after (same keys)
  3 edits: 6 box sizes / places, team default 2x20 vs play-UI 1x14 (+ region: times)      4 Knob 2 presets while walking
  5 Knob 2 before / after       6 open-vocabulary prompts
  7 doors -> generated rooms    8 museum of the journey (close-ups)

  python scripts/showcase_video.py --out outputs/showcase
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from src import world_fixes
from src.interiors import HOME_VX, HOME_VY, PARTITION, Interiors, door_score
from src.paths import project_path
from src.region_edit import region_edit
from src.world_engine import WorldEditEngine
from eval_world_fixes import cap_colour, detect_caps, key_sequence
from style_bank import ground_mask, pick_box

U, D, L, R = 1, 2, 3, 4
W, H = 1536, 864
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
F_T, F_M, F_S = ImageFont.truetype(FB, 36), ImageFont.truetype(FB, 24), ImageFont.truetype(FR, 22)
F_L = ImageFont.truetype(FR, 27)
F_MONO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 24)
GREEN, ORANGE, WHITE, GREY = (140, 230, 160), (255, 196, 120), (240, 242, 248), (170, 178, 192)
NUM = {}


def up(fr):
    return cv2.resize(fr, (768, 512), interpolation=cv2.INTER_NEAREST) if fr.shape[0] == 256 else fr


def text(d, xy, s, font, fill, anchor="mm", box=False):
    if box:
        l, t, r, b = d.textbbox(xy, s, font=font, anchor=anchor)
        d.rounded_rectangle((l - 12, t - 8, r + 12, b + 8), radius=10, fill=(0, 0, 0))
    d.text(xy, s, font=font, fill=fill, anchor=anchor)


def single(view, title, sub="", badge=None, badge_col=GREEN):
    im = Image.new("RGB", (W, H), (12, 14, 20))
    v = cv2.resize(up(view), (1080, 720), interpolation=cv2.INTER_NEAREST if view.shape[0] == 256 else cv2.INTER_CUBIC)
    im.paste(Image.fromarray(v), ((W - 1080) // 2, 78))
    d = ImageDraw.Draw(im)
    text(d, (W // 2, 40), title, F_T, WHITE)
    if sub:
        text(d, (W // 2, 830), sub, F_S, GREY)
    if badge:
        text(d, ((W - 1080) // 2 + 20, 110), badge, F_M, badge_col, anchor="lm", box=True)
    return np.asarray(im)


def pair(a, b, title, la, lb, sub="", ca=ORANGE, cb=GREEN):
    im = Image.new("RGB", (W, H), (12, 14, 20))
    for i, v in enumerate((a, b)):
        v = cv2.resize(up(v), (744, 496), interpolation=cv2.INTER_NEAREST if v.shape[0] == 256 else cv2.INTER_AREA)
        im.paste(Image.fromarray(v), (16 + i * 760, 150))
    d = ImageDraw.Draw(im)
    text(d, (W // 2, 44), title, F_T, WHITE)
    text(d, (16 + 372, 118), la, F_M, ca)
    text(d, (776 + 372, 118), lb, F_M, cb)
    if sub:
        for k, line in enumerate(sub.split("\n")):
            text(d, (W // 2, 700 + 34 * k), line, F_S, GREY)
    return np.asarray(im)


def card(title, lines=(), image=None, frame=False, mono=False):
    im = Image.new("RGB", (W, H), (12, 14, 20))
    d = ImageDraw.Draw(im)
    if image is not None:
        h = 560 if lines else 640
        w = int(image.shape[1] * h / image.shape[0])
        if w > 1400:
            w, h = 1400, int(image.shape[0] * 1400 / image.shape[1])
        x, y = (W - w) // 2, 96
        if frame:
            d.rectangle((x - 22, y - 22, x + w + 22, y + h + 22), fill=(96, 64, 26))
            d.rectangle((x - 16, y - 16, x + w + 16, y + h + 16), fill=(204, 164, 72))
            d.rectangle((x - 6, y - 6, x + w + 6, y + h + 6), fill=(120, 88, 40))
        im.paste(Image.fromarray(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)), (x, y))
        text(d, (W // 2, 48), title, F_T, WHITE)
        for k, line in enumerate(lines):
            text(d, (W // 2, y + h + 50 + 34 * k), line, F_S, GREY)
    else:
        y = H // 2 - 30 * len(lines) - 20
        text(d, (W // 2, y), title, F_T, WHITE)
        for k, line in enumerate(lines):
            text(d, (W // 2, y + 76 + 46 * k), line, F_MONO if mono else F_L, GREY)
    return np.asarray(im)


class Seg:
    def __init__(self, out, name):
        self.path = os.path.join(out, f"{name}.mp4")
        self.tmp = os.path.join(out, f"{name}.part.mp4")
        self.w = imageio.get_writer(self.tmp, fps=30, codec="libx264", quality=None, macro_block_size=8,
                                    ffmpeg_params=["-crf", "20", "-preset", "veryfast"])

    def add(self, img, n=2):
        for _ in range(n):
            self.w.append_data(img)

    def hold(self, img, sec):
        self.add(img, int(30 * sec))

    def close(self):
        self.w.close()
        os.replace(self.tmp, self.path)


def snapshot(engine):
    m = engine.memory
    return dict(mem={k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in m.__dict__.items()},
                hist=[h.clone() for h in engine.hist])


def restore(engine, s):
    m = engine.memory
    for k, v in s["mem"].items():
        setattr(m, k, v.clone() if torch.is_tensor(v) else copy.deepcopy(v))
    engine.hist = [h.clone() for h in s["hist"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/showcase"))
    ap.add_argument("--town", type=int, default=42)
    ap.add_argument("--only", default="", help="comma list of segment names to (re)render; others are kept")
    ap.add_argument("--numbers", default="", help="numbers.json of an earlier run (for the end card)")
    a = ap.parse_args()
    if a.numbers and os.path.isfile(a.numbers):
        NUM.update(json.load(open(a.numbers)))
    os.makedirs(a.out, exist_ok=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    fixes = world_fixes.install(engine, camera_lock=True, pin_bg=False)
    it = Interiors(engine)
    it.enabled = False                       # doors only in the door / museum segments
    print("walk cycles:", it.photo_session(), flush=True)     # start-up walk, as in the play UI
    r = engine.restyler
    engine.reset(seed=a.town)
    for p in ("watercolor", "pointillism painting", "pixel art"):      # load SDXL, a preset, the open-vocab decoder
        engine.set_global_style(p)
    segs = []

    def segment(name, fn):
        t = time.perf_counter()
        try:
            fn(name)
            segs.append(os.path.join(a.out, f"{name}.mp4"))
            print(f"segment {name} ok {time.perf_counter() - t:.0f} s", flush=True)
        except Exception:
            print(f"segment {name} FAILED\n{traceback.format_exc()}", flush=True)

    # ------------------------------------------------------------------ 0 + 1
    def s1(name):
        s = Seg(a.out, name)
        s.hold(card("WorldEdit: a world model you can walk, edit and restyle",
                    ["every frame is generated by our SD2 world model from the last frames and the key you press",
                     "nothing is played back from the game; the town is new for every seed"]), 3.0)
        engine.reset(seed=99)
        lat = []
        for k in key_sequence(99 * 7 + 1, 90):
            out = engine.step(k)
            lat.append(out["latency_ms"])
            s.add(single(out["frame"], "Walking in a generated town",
                         "pixel-art decoder; this recording runs on a shared vGPU (19.8 FPS with HD in the idle-GPU eval)",
                         badge=f"{np.median(lat):.0f} ms / step  ({1000 / np.median(lat):.0f} FPS now)"))
        NUM["step_ms"] = round(float(np.median(lat)), 1)
        s.close()

    # ------------------------------------------------------------------ 2 camera lock
    def s2(name):
        keys = key_sequence(a.town * 7 + 1, 500)
        runs = {}
        for cond in (False, True):
            fixes["camera_lock"] = cond
            engine.reset(seed=a.town)
            f0 = engine.current_display_rgb
            colour, area = cap_colour(f0)
            c0 = detect_caps(f0, colour, max(area, 20)) if colour is not None else []
            ref = c0[0] if c0 else (HOME_VX * 8 + 16, HOME_VY * 8 + 32)
            fr, off = [], []
            for k in keys:
                out = engine.step(k)
                f = out["frame"].copy()
                cv2.drawMarker(f, (int(ref[0]), int(ref[1]) + 10), (255, 60, 60), cv2.MARKER_CROSS, 22, 2)
                fr.append(f)
                caps = detect_caps(out["frame"], colour, max(area, 20)) if colour is not None else []
                off.append(bool(caps) and min(abs(x - ref[0]) + abs(y - ref[1]) for x, y in caps) > 12 or len(caps) >= 2)
            runs[cond] = (fr, off)
        fixes["camera_lock"] = True
        ob, ol = np.array(runs[False][1]), np.array(runs[True][1])
        NUM["off_before"], NUM["off_after"] = round(100 * ob.mean(), 1), round(100 * ol.mean(), 1)
        win = int(np.argmax(np.convolve(ob.astype(float), np.ones(150), "valid")))
        s = Seg(a.out, name)
        sub = (f"red + = where the player should be. Same seed, same 500 keys: player off-centre or doubled in "
               f"{NUM['off_before']}% of frames before, {NUM['off_after']}% after\nthe odometry learned the game's "
               f"map-edge camera stop; a generated town has no edge, so the camera now always follows the player")
        for i in range(win, win + 150):
            s.add(pair(runs[False][0][i], runs[True][0][i], "Fix 1: the camera follows the player",
                       "before: team engine", "after: camera lock", sub))
        s.close()

    # ------------------------------------------------------------------ 3 box edits: team default 2x20 vs 1x14
    FAST_EDIT = dict(num_candidates=1, num_steps=14)                 # = ui/play_p3.py FAST_EDIT

    def team_edit(prompt, box, fast):
        ed = engine.editor
        if fast:
            ed.edit_object = functools.partial(type(ed).edit_object, ed, **FAST_EDIT)
        try:
            return engine.edit_object(prompt, 42, box)
        finally:
            ed.__dict__.pop("edit_object", None)

    def timed(fn, *args, **kw):
        t = time.perf_counter()
        out = fn(*args, **kw)
        return out, time.perf_counter() - t
    EDIT_CASES = [("small", (32, 32), "a small campfire", "ground"),
                  ("medium", (64, 48), "a red sports car", "ground"),
                  ("wide", (160, 40), "a row of flower beds", "ground"),
                  ("tall", (40, 96), "a tall stone tower", "ground"),
                  ("large", (128, 96), "a pond with lily pads", "ground"),
                  ("on a building", (96, 80), "a castle", "building")]

    def place(canon, size, where):
        """box of the given size away from the player: the most ground-like (or most building-like) spot"""
        g = ground_mask(canon)
        w, h = size
        best, score = None, None
        for y in range(8, 256 - h - 8, 8):
            for x in range(8, 384 - w - 8, 8):
                if x < (HOME_VX + 6) * 8 and x + w > (HOME_VX - 2) * 8 and y < (HOME_VY + 10) * 8 and y + h > (HOME_VY - 2) * 8:
                    continue
                f = g[y:y + h, x:x + w].mean()
                sc = f if where == "ground" else -f
                sc -= 0.002 * (abs(x + w / 2 - 192) + abs(y + h / 2 - 128)) / 8   # stay near the middle
                if score is None or sc > score:
                    best, score = (x, y, x + w, y + h), sc
        return best

    def s3(name):
        s = Seg(a.out, name)
        engine.reset(seed=a.town)
        rows_ = []
        snap = snapshot(engine)                                   # load the editor models before timing
        team_edit("a small campfire", (40, 40, 72, 72), True)
        restore(engine, snap)
        region_edit(engine, "a small campfire", (40, 40, 72, 72), seed=0, num_steps=4)
        restore(engine, snap)
        walks = [[R] * 10 + [D] * 6, [L] * 14, [D] * 12, [R] * 16, [U] * 14, [L] * 10 + [U] * 6]
        for (label, size, prompt, where), wk in zip(EDIT_CASES, walks):
            for k in wk:
                out = engine.step(k)
                s.add(single(out["frame"], "Edit any region with words", "drag a box, type what should be there"))
            canon = engine.current_canon_rgb if engine.current_canon_rgb is not None else out["frame"]
            box = place(canon, size, where)
            shown = canon.copy()
            cv2.rectangle(shown, box[:2], (box[2] - 1, box[3] - 1), (255, 220, 0), 2)
            s.hold(single(shown, "Edit any region with words", f"case: {label} box {size[0]}x{size[1]} px",
                          badge=f'"{prompt}"', badge_col=(255, 220, 0)), 1.0)
            snap = snapshot(engine)
            hq, hq_s = timed(team_edit, prompt, box, False)
            restore(engine, snap)
            reg, reg_s = timed(region_edit, engine, prompt, box, seed=42)
            restore(engine, snap)
            fast, fast_s = timed(team_edit, prompt, box, True)          # the play-UI default; this one stays
            rows_.append((label, f"{size[0]}x{size[1]}", round(hq_s, 1), round(fast_s, 1), round(reg_s, 1)))
            ta, fb = hq["canon_frame"].copy(), fast["canon_frame"].copy()
            for f in (ta, fb):
                cv2.rectangle(f, box[:2], (box[2] - 1, box[3] - 1), (255, 220, 0), 1)
            s.hold(pair(ta, fb, f"Edit: {label} box ({size[0]}x{size[1]} px), \"{prompt}\"",
                        f"team editor default, 2x20 ({hq_s:.1f} s)", f"play-UI default, 1x14 ({fast_s:.1f} s)",
                        "same editor, box, prompt and seed; waiting cut, measured times shown\n"
                        "SDXL + team LoRA fill the box (SAM may snap it to the object); 1 candidate x 14 steps "
                        "instead of 2 x 20"), 2.6)
        NUM["edits"] = rows_
        lines = [f"{'':14s} {'box':>8s}   {'2x20':>7s}   {'1x14':>7s}   {'region:':>7s}"]
        lines += [f"{l:14s} {sz:>8s}   {hs:5.1f} s   {fs:5.1f} s   {rs:5.1f} s" for l, sz, hs, fs, rs in rows_]
        s.hold(card("Edit time by box size and place", lines + [
            "", "1x14 is the play-UI default; hq: gives 2x20; region: changes only the box",
            "shared 20 GB vGPU; times vary with its load"], mono=True), 4.5)
        for k in [L] * 10 + [R] * 10:
            out = engine.step(k)
            s.add(single(out["frame"], "Walk away and come back: the edits stay", "pinned in the spatial memory"))
        s.close()

    # ------------------------------------------------------------------ 4 presets + 5 before/after
    walk_lat = []

    def s4(name):
        s = Seg(a.out, name)
        names = [("watercolor", "Watercolor"), ("oil", "Oil paint"), ("clay", "Clay diorama"), ("ink", "Ink wash"),
                 ("neon", "Neon night"), ("winter", "Winter")]
        keys = key_sequence(5, 18 * len(names) + 10)
        sw = []
        for i, (key, title) in enumerate(names):
            torch.cuda.synchronize()
            t = time.perf_counter()
            engine.set_global_style(key)
            torch.cuda.synchronize()
            sw.append(time.perf_counter() - t)
            for k in keys[i * 18:(i + 1) * 18]:
                out = engine.step(k)
                walk_lat.append(engine.hist[0].clone())
                s.add(single(out["frame"], "Knob 2: restyle the whole world instantly",
                             "HD 768x512 decoder presets trained on 8 generated towns (not on this one)",
                             badge=f"{title}: switched in {sw[-1]:.2f} s"))
        engine.set_global_style("pixel art")
        NUM["preset_switch_s"] = round(float(np.median(sw)), 2)
        s.close()

    def s5(name):
        engine.set_global_style("pixel art")
        canon = engine._decode_canonical(engine.hist[0])
        torch.cuda.synchronize()
        t = time.perf_counter()
        r.activate_style(style_prompt="Render the world as a delicate watercolor painting", current_latent=engine.hist[0],
                         current_canon_rgb=canon, memory_bank=engine.memory, decode_canon_fn=engine._decode_canonical,
                         lookahead_fn=engine._generate_self_lookahead_views, seed=42, strength=0.72, force_rebuild=True,
                         use_preset=False, use_openvocab=False)
        torch.cuda.synchronize()
        team_s = time.perf_counter() - t
        sess = r.sessions[r.active_style]
        r.sessions.pop(r.active_style, None)
        r.active_style = None
        lat = walk_lat[:72]
        engine._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag="team:wc", hd_sd=sess.hd_head_sd)
        left = [engine._decode_active(z) for z in lat]
        pre = r.get_preset("watercolor")
        engine._swap_vae_decoder_inplace(pre.decoder_sd, pre.post_quant_sd, tag="preset:wc", hd_sd=pre.hd_head_sd)
        right = [engine._decode_active(z) for z in lat]
        engine._activate_pixelart_decoder()
        NUM["team_adapt_s"] = round(team_s, 1)
        s = Seg(a.out, name)
        sub = (f"same latents; the team path adapts to teacher images of the current view ({team_s:.0f} s in this run), "
               f"the preset is trained offline\ncharacter error on the held-out town: 57.3 -> 7.0, temporal shift "
               f"PSNR +1.06 dB with the shift loss (separate eval)")
        for li, ri in zip(left, right):
            s.add(pair(li, ri, "Knob 2: before / after", "before: team adaptation", "after: Phase 3 preset", sub))
        s.close()

    def s6(name):
        s = Seg(a.out, name)
        keys = key_sequence(17, 60)
        for i, p in enumerate(["stained glass window", "japanese ukiyo-e woodblock print", "pencil sketch on paper"]):
            torch.cuda.synchronize()
            t = time.perf_counter()
            engine.set_global_style(p)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t
            NUM.setdefault("openvocab_s", []).append(round(sec, 2))
            for k in keys[i * 18:(i + 1) * 18]:
                out = engine.step(k)
                s.add(single(out["frame"], "Open vocabulary: type any style",
                             "one decoder for 32 media; the prompt's text embedding is folded into its weights",
                             badge=f'"{p}"  {sec:.2f} s', badge_col=(140, 200, 255)))
        engine.set_global_style("pixel art")
        s.close()

    # ------------------------------------------------------------------ 7 doors, 8 museum
    def find_door(s, title, sub, limit=700, seed=23):
        """walk until a door is right above the player, then step into it; returns True if a room was entered"""
        keys = key_sequence(seed, limit)
        frames = []
        for k in keys:
            m = engine.memory
            canon = engine.current_canon_rgb if engine.current_canon_rgb is not None else engine._decode_canonical(engine.hist[0])
            key_now = (it.pos[0] // 4, it.pos[1] // 4)
            if door_score(canon, m.player_vx, m.player_vy) >= 0.45:      # a door: step in, unless it is a known room
                act = U if key_now not in it.rooms else (L if k == U else k)
            else:
                act = k
            t = time.perf_counter()
            out = engine.step(act)
            if it.inside is not None:
                NUM.setdefault("room_s", []).append(round(time.perf_counter() - t, 1))
                for f in frames[-75:]:
                    s.add(single(f, title, sub))
                return out
            frames.append(out["frame"])
        for f in frames[-45:]:
            s.add(single(f, title, sub))
        t = time.perf_counter()
        out = it.enter()
        NUM.setdefault("room_s", []).append(round(time.perf_counter() - t, 1))
        NUM["door_fallback_E"] = True
        return out

    def exit_room(s, title, sub, badge=None):
        m, rm = engine.memory, it.inside
        gal = rm["kind"] == "gallery"
        seq = []
        if gal and (m.cam_y - rm["y"]) * 8 + HOME_VY * 8 + 46 < PARTITION[3] + 4:
            seq += [L] * ((m.cam_x - rm["x"]) + 1)
        for _ in range(200):
            if it.inside is None:
                break
            if seq:
                k = seq.pop(0)
            elif m.cam_y < rm["y"] + 32:
                k = D
            elif m.cam_x != rm["x"] + 24:
                k = R if m.cam_x < rm["x"] + 24 else L
            else:
                k = D
            out = engine.step(k)
            s.add(single(out["frame"], title, sub, badge=badge))
        return out

    def s7(name):
        s = Seg(a.out, name)
        NUM["room_s"] = []
        NUM.pop("door_fallback_E", None)
        NUM.pop("reenter_s", None)
        if it.inside is not None:
            it.exit()
        it.enabled = True
        out = find_door(s, "Experimental: doors open into generated rooms", "off by default in the demo UI (Rooms checkbox)")
        kind = it.inside["kind"]
        s.hold(single(out["frame"], f"Inside: a generated {kind}",
                      "drawn once by SDXL + the team pixel-art LoRA from a code-drawn layout, stored in memory",
                      badge=f"new room {NUM['room_s'][-1]:.1f} s (wait cut)"), 1.6)
        for k in [U] * 10 + [L] * 12 + [R] * 24 + [L] * 12:
            out = engine.step(k)
            s.add(single(out["frame"], f"Inside: a generated {kind}",
                         "the player walks with 4 frames our world model drew walking outdoors, cut out and carried inside"))
        exit_room(s, f"Inside: a generated {kind}", "walk down at the door to leave")
        for k in [D] * 3:
            out = engine.step(k)
            s.add(single(out["frame"], "Back outside, where we left", ""))
        for k in [U] * 5:
            t = time.perf_counter()
            out = engine.step(k)
            sec = time.perf_counter() - t
            s.add(single(out["frame"], "Back to the same door", ""))
            if it.inside is not None:
                break
        if it.inside is not None:
            same = not it.last.get("made", True)
            if same:
                NUM["reenter_s"] = round(sec, 2)
            s.hold(single(out["frame"], "Same door, same room" if same else "Another room",
                          "rooms are keyed by the door's position",
                          badge=f"remembered: {sec:.2f} s" if same else f"new room {sec:.1f} s (wait cut)"), 1.5)
            exit_room(s, "Same door, same room" if same else "Another room", "")
        it.enabled = False
        fix = cv2.cvtColor(cv2.imread(project_path("docs/cjm/interior_player_fix.jpg")), cv2.COLOR_BGR2RGB)
        s.hold(card("Fix 3: a clean player inside rooms", ["earlier test: the world model never saw indoor floors and "
                    "drew a blurred player in a shimmering patch (top);", "now the room shows the sprite it drew outdoors "
                    "(bottom)"], image=fix), 3.5)
        s.close()

    def s8(name):
        s = Seg(a.out, name)
        it.next_kind, it.enabled = "gallery", True
        out = find_door(s, "Experimental: a museum of your journey", "a building set to be a museum (Rooms checkbox on)", seed=31)
        it.next_kind = None
        s.hold(single(out["frame"], "A museum of your journey",
                      "9 places you walked through, each painted by a Knob 2 preset; re-hung on every visit",
                      badge=f"museum {NUM['room_s'][-1]:.1f} s, paintings {it.inside.get('art_sec', 0):.1f} s (wait cut)"),
               1.8)
        looks = []

        def walk(keys, sub="stand under a painting and press F"):
            o = None
            for k in keys:
                o = engine.step(k)
                s.add(single(o["frame"], "A museum of your journey", sub))
            return o

        def look():
            hit = it.look()
            if hit is None:
                return
            rect, art = hit
            looks.append(art["title"])
            s.hold(card(art["title"], [f"a place you walked through, painted by the {art['title'].lower()} decoder"],
                        image=art["img"], frame=True), 2.2)

        walk([U] * 20); look()
        walk([L] * 26 + [U] * 24); look()
        for _ in range(3):
            walk([R] * 12); look()
        NUM["museum_looks"] = looks
        exit_room(s, "A museum of your journey", "")
        it.enabled = False
        s.close()

    def s9(name):
        s = Seg(a.out, name)
        ov = NUM.get("openvocab_s", [])
        lines = [f"world model: {NUM.get('step_ms', '?')} ms per step (camera-locked walk, pixel decoder)",
                 f"camera lock: player off-centre / doubled {NUM.get('off_before', '?')}% -> {NUM.get('off_after', '?')}% "
                 f"of frames (town {a.town})",
                 "box edits (1x14): " + ", ".join(f"{r[0]} {r[3]} s" for r in NUM.get("edits", [])),
                 f"Knob 2 preset switch {NUM.get('preset_switch_s', '?')} s vs team adaptation {NUM.get('team_adapt_s', '?')} s",
                 f"open-vocabulary prompt -> first frame {np.mean(ov) if ov else 0:.2f} s",
                 f"new room {', '.join(str(x) for x in NUM.get('room_s', []))} s"
                 + (f", same door again {NUM['reenter_s']} s" if "reenter_s" in NUM else ""),
                 "measured in this recording on a shared 20 GB vGPU; times vary with its load"]
        s.hold(card("Measured in this run", lines), 6.0)
        s.close()

    order = [("s1_walk", s1), ("s2_camera_lock", s2), ("s3_edit", s3), ("s4_presets", s4),
             ("s5_knob2_compare", s5), ("s6_openvocab", s6), ("s7_doors", s7), ("s8_museum", s8), ("s9_numbers", s9)]
    only = [x for x in a.only.split(",") if x]
    for name, fn in order:
        if not only or name in only:
            segment(name, fn)
    lst = os.path.join(a.out, "concat.txt")
    with open(lst, "w") as f:
        for name, _ in order:
            p = os.path.join(a.out, f"{name}.mp4")
            if os.path.isfile(p):
                f.write(f"file '{p}'\n")
    final = os.path.join(a.out, "worldedit_showcase.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", final], check=True)
    json.dump({k: v for k, v in NUM.items()}, open(os.path.join(a.out, "numbers.json"), "w"), indent=1)
    print("done", json.dumps(NUM), flush=True)


if __name__ == "__main__":
    main()
