"""Record the Waves 1–7 showcase from one live Strategy C engine, then verify the encode."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts import eval_wave7_region_edit as region
from scripts.train_strategy_c_translator import UNSEEN
from scripts.verify_strategy_c_e2e import STYLES
from src.world_engine import WorldEditEngine

W, H, FPS = 1536, 864, 30
BG, LINE, WHITE, MUTED, AQUA = "#0c0e14", "#38434d", "#f1f4ef", "#b4c0c5", "#83ece1"
AMBER = "#f1c783"
SEEN = [(s.replace("_", " ").title(), s) for s in
        ("original", "edo_sakura", "chinese_imperial", "medieval_stone", "cyberpunk_neon", "roman_marble")]
OPEN = [(label, UNSEEN["unseen_" + key]) for label, key in (
    ("Winter Alpine", "winter_alpine"), ("Egypt Pyramid", "egypt_pyramid"),
    ("Atlantis Coral", "atlantis_coral"), ("Medieval Lava [Comp]", "comp_medieval_lava"),
    ("Snowy Edo [Comp]", "comp_snowy_edo"))]
EDIT_IDS = ("grass_fountain", "road_car", "shopfront_stall", "snow_fountain", "pumpkin_house")
NUM = {}
SEED = 42


@lru_cache(None)
def font(size, style="normal"):
    names = {"normal": "DejaVuSans", "bold": "DejaVuSans-Bold", "mono": "DejaVuSansMono"}
    return ImageFont.truetype(names[style] + ".ttf", size)


def lettering(im, x, y, value, size, width, color=WHITE, style="normal", center=False):
    """Fit one line into its allocated column, y anchored to the top of the ink."""
    draw = ImageDraw.Draw(im)
    face = font(size, style)
    while draw.textlength(value, font=face) > width and size > 16:
        size -= 1
        face = font(size, style)
    anchor = "mt" if center else "lt"
    bounds = draw.textbbox((x, y), value, font=face, anchor=anchor)
    if bounds[0] < 0 or bounds[1] < 0 or bounds[2] > W or bounds[3] > H or bounds[2]-bounds[0] > width + 2:
        raise ValueError(f"Text outside its frame: {value}")
    draw.text((x, y), value, fill=color, font=face, anchor=anchor)


def pill(im, x, y, value, width=450):
    f = font(22, "mono")
    draw = ImageDraw.Draw(im)
    w = int(draw.textlength(value, font=f)) + 36
    if w > width:
        raise ValueError(f"Badge too wide: {value}")
    draw.rounded_rectangle((x, y, x+w, y+43), radius=21, fill="#163034")
    lettering(im, x+18, y+12, value, 22, w-33, AQUA, "mono")
    return w


def studio(section):
    im = Image.new("RGB", (W, H), BG)
    lettering(im, 48, 29, "CREATIVEGEN   /   WORLDEDIT v3.4+", 20, 680, AQUA, "mono")
    lettering(im, 860, 29, section, 20, 628, MUTED, "mono")
    ImageDraw.Draw(im).line((48, 66, W-48, 66), fill=LINE, width=2)
    return im


def mount(im, rgb, xy, size):
    source = Image.fromarray(rgb)
    method = Image.Resampling.NEAREST if source.height <= 256 else Image.Resampling.LANCZOS
    im.paste(source.resize(size, method), xy)


def scene(section, title, description, badges, rgb, *, box=None):
    im = studio(section)
    for i, line in enumerate(title.split("\n")):
        lettering(im, 48, 178+i*68, line, 55, 438, WHITE, "bold")
    for i, line in enumerate(description.split("\n")):
        lettering(im, 48, 370+i*40, line, 27, 430, MUTED)
    for i, val in enumerate(badges):
        pill(im, 48, 594+55*i, val)
    x, y = 528, 118
    mount(im, rgb, (x, y), (960, 640))
    if box:
        left, top, right, bottom = box
        ImageDraw.Draw(im).rectangle((x+left*2.5, y+top*2.5, x+right*2.5-1, y+bottom*2.5-1),
                                     outline="#5efff5", width=5)
    lettering(im, x, 786, f"DECODER OUTPUT   /   {rgb.shape[1]} × {rgb.shape[0]}", 19, 650, MUTED, "mono")
    return np.asarray(im)


def pair(section, title, a, b, left, right, caption, badges=()):
    im = studio(section)
    lettering(im, 48, 96, title, 46, W-96, WHITE, "bold")
    for x, label, view in ((48, left, a), (790, right, b)):
        lettering(im, x, 177, label, 28, 696, AQUA, "bold")
        mount(im, view, (x, 229), (696, 464))
    lettering(im, 48, 728, caption, 25, W-96, MUTED)
    x = 48
    for val in badges:
        x += pill(im, x, 785, val, 750) + 16
    return np.asarray(im)


def intro(noise, start, contact):
    im = studio("MODEL SHOWCASE   /   WAVES 1–7")
    lettering(im, 48, 111, "CreativeGen — WorldEdit v3.4+", 72, W-96, WHITE, "bold")
    lettering(im, 50, 215, "Dual-Stream Zero-Odometry Interactive World Model (Waves 1–7)", 36, W-100)
    for i, (rgb, name) in enumerate(((noise, "GAUSSIAN INPUT"), (start, "GENERATED START"),
                                     (contact, "LIVE WALK"))):
        x = 48 + 486*i
        mount(im, rgb, (x, 319), (468, 312))
        lettering(im, x, 656, name, 20, 462, AQUA, "mono")
    lettering(im, 48, 766, "100% Gaussian Noise Start · Zero Simulator Assets · Single 20 GB A100", 34, W-96)
    return np.asarray(im)


def evidence(filename, section, title, metrics):
    im = studio(section)
    with Image.open(ROOT / "docs/showcase" / filename) as src:
        figure = ImageOps.contain(src.convert("RGB"), (880, 730), Image.Resampling.LANCZOS)
    im.paste(figure, (1038-figure.width//2, 98+(730-figure.height)//2))
    for i, line in enumerate(title):
        lettering(im, 48, 146+i*68, line, 51, 525, WHITE, "bold")
    for i, (label, value, detail) in enumerate(metrics):
        y = 373 + i*201
        lettering(im, 48, y, label, 20, 520, MUTED, "mono")
        lettering(im, 48, y+40, value, 49, 526, AQUA, "bold")
        lettering(im, 48, y+109, detail, 23, 530)
    return np.asarray(im)


class Seg:
    def __init__(self, out, name, offset, marks):
        self.path = out / (name + ".mp4")
        self.offset, self.count, self.marks = offset, 0, marks
        self.writer = imageio.get_writer(str(self.path), fps=FPS, codec="libx264", quality=None,
                                         macro_block_size=16, ffmpeg_params=["-crf", "20", "-preset", "veryfast",
                                                                            "-threads", "4"])

    def add(self, rgb, n=2, mark=None):
        if mark:
            if mark in self.marks:
                raise ValueError(mark)
            self.marks[mark] = self.offset + self.count + n//2
        for _ in range(n):
            self.writer.append_data(rgb)
        self.count += n

    def hold(self, rgb, sec, mark=None):
        self.add(rgb, round(FPS*sec), mark)


class Film:
    def __init__(self, out):
        self.out, self.frames = out, 0
        self.chapters, self.marks = {}, {}

    @contextmanager
    def chapter(self, name):
        seg = Seg(self.out, name, self.frames, self.marks)
        try:
            yield seg
        finally:
            seg.writer.close()
        self.chapters[name] = {"first_frame": self.frames, "frames": seg.count}
        self.frames += seg.count
        print(f"{name}: {seg.count} frames ({seg.count/FPS:.2f} s)", flush=True)


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, perf_counter()-start


def step(engine, action):
    result, elapsed = timed(engine.step, action)
    return dict(frame=result["frame"], action=action, seconds=elapsed, cam=result["cam_pos"],
                player=result["player_vpos"], moved=result["moved"])


def trace(frames):
    seconds = [row["seconds"] for row in frames]
    return dict(actions=[r["action"] for r in frames], step_sec=seconds, walk_fps=len(seconds)/sum(seconds))


def reset_take(engine):
    # Reproduce precisely the first Gaussian draw in _fast_sample without advancing its generator.
    gen = torch.Generator(device=engine.device).manual_seed(SEED)
    z = torch.randn((1, 4, engine.latent_h, engine.latent_w), generator=gen,
                    device=engine.device, dtype=engine.dtype)
    noise = engine._decode_active(z)
    start, elapsed = timed(engine.reset, seed=SEED)
    return noise, start, elapsed


def shop_route(engine):
    # Approach the shop along its southern frontage, then retrace accepted moves.
    # Only publish a take if the model reports contact and both camera and player return.
    for approach, inbound in [
        ([3]*6+[2]*14+[4]*20, 1),
        ([3]*6+[2]*13+[4]*22, 1),
        ([3]*6+[2]*7, 4),
        ([3]*5+[2]*4, 4),
        ([2]*12+[4]*13, 1),
        ([2]*16+[4]*18, 1),
        ([], 4),
    ]:
        noise, start, elapsed = reset_take(engine)
        origin = start["cam_pos"]
        player = (engine.memory.player_vx, engine.memory.player_vy)
        frames = [step(engine, k) for k in approach]
        for _ in range(25):
            frames.append(step(engine, inbound))
            if not frames[-1]["moved"]:
                break
        last = frames[-1]
        # Foot coordinates projected onto the seed-42 start frame, in display pixels.
        foot = ((last["cam"][0]-origin[0]+last["player"][0]+2)*8,
                (last["cam"][1]-origin[1]+last["player"][1]+8)*8)
        x0, y0, x1, y1 = region.SHOP
        if last["moved"] or not (x0-24 <= foot[0] <= x1+16 and y0-16 <= foot[1] <= y1+24):
            print("Shop approach missed", foot, last["moved"], flush=True)
            continue
        contact = len(frames)-1
        reverse = [region.OPPOSITE[r["action"]] for r in reversed(frames) if r["moved"]]
        frames.extend(step(engine, k) for k in reverse)
        if frames[-1]["cam"] == origin and frames[-1]["player"] == player:
            NUM["start_ms"] = 1000*elapsed
            NUM["original_walk"] = dict(**trace(frames), origin=origin, final_camera=frames[-1]["cam"],
                                        contact_step=contact+1, shop_foot_px=foot, returned_to_origin=True)
            return noise, start["frame"], frames, contact
        print("Shop return missed", frames[-1]["cam"], frames[-1]["player"], flush=True)
    raise RuntimeError("No verified shop collision and return on the seed-42 routes")


def opening(film, engine):
    noise, start, frames, contact = shop_route(engine)
    with film.chapter("s0_intro") as s:
        s.hold(intro(noise, start, frames[contact]["frame"]), 3.5, "Title")
    section = "01   /   NOISE START & WALK"
    with film.chapter("s1_noise_start_walk") as s:
        s.hold(scene(section, "Gaussian\nnoise", "The pixel decoder renders\nthe initial noise latent.", ["Seed 42"], noise), 0.9)
        s.hold(scene(section, "First frame", "Six start steps generate a town\nfrom empty spatial memory.",
                     [f"Start {NUM['start_ms']:.2f} ms", engine.stage1_mode], start), 1.1)
        fps = NUM["original_walk"]["walk_fps"]
        for i, r in enumerate(frames):
            motion = "Walking back" if i > contact else "Along the road"
            if i == contact:
                motion = "Shop barrier"
            view = scene(section, motion, "The engine tracks camera and\nplayer motion from its latents.",
                         [f"Live walk {fps:.2f} FPS", "Collision" if i == contact else "Seed 42"], r["frame"])
            s.add(view)
            if i == contact:
                s.hold(view, 1.0, "Shop collision")
        s.hold(scene(section, "Back at spawn", "Camera and player returned\nto their starting coordinates.",
                     [f"Live walk {fps:.2f} FPS"], frames[-1]["frame"]), 0.9)
        s.hold(evidence("hero1_odometry_ablation_q1.jpg", "WAVE 6   /   HELD-OUT EVALUATION",
                        ["Zero-odometry", "tracking"], [
                            ("HELD-OUT EP 92–95", "36.93 dB", "100% camera and collision recovery"),
                            ("OOD WALL-RAM", "35.74 dB", "120/120 camera shifts recovered")]), 3.5, "Hero 1")


def architectures(film, engine, *, seen):
    label = "seen" if seen else "open_vocab"
    name = "s2_knob1_seen_arch" if seen else "s3_knob1_open_vocab"
    section = "02   /   KNOB 1 · SEEN ARCHITECTURES" if seen else "03   /   KNOB 1 · OPEN VOCABULARY"
    engine.reset(seed=SEED)
    records = NUM[label] = {}
    with film.chapter(name) as s:
        for i, (title, prompt) in enumerate(SEEN if seen else OPEN):
            switched, elapsed = timed(engine.set_world_architecture, prompt, seed=SEED)
            # Alternating traverse on the same world state keeps all 8 steps per seen theme in view.
            actions = [3 if i%2 == 0 else 4] * (8 if seen else 14)
            frames = [step(engine, k) for k in actions]
            rec = records[title] = dict(**trace(frames), prompt=prompt, switch_ms=elapsed*1000,
                                        active_arch=switched["active_arch"])
            badges = [f"Switch {rec['switch_ms']:.2f} ms", f"Live walk {rec['walk_fps']:.2f} FPS"]
            desc = ("One continuous walk through\nsix learned architectures." if seen else
                    "A held-out text prompt changes\nthe world around the player.")
            def view(rgb):
                return scene(section, title.replace(" [Comp]", "\n[Comp]"), desc, badges, rgb)
            mark = "Edo Sakura" if title == "Edo Sakura" else "Medieval Lava" if title.startswith("Medieval Lava") else None
            s.hold(view(switched["frame"]), 1.13 if seen else 0.97, mark)
            for r in frames:
                s.add(view(r["frame"]))
            s.hold(view(frames[-1]["frame"]), 1.0)
        if not seen:
            s.hold(evidence("hero2_iterative_evolution_v3_to_v3_4.jpg", "WAVE 4   /   CHECKPOINT COMPARISON",
                            ["Architecture", "from v3 to v3.4"], [
                                ("EDO SAKURA", "+16.87 dB", "Gain against the paired target"),
                                ("EGYPT PYRAMID", "2.17% → 0.15%", "Green pixels in the desert scene")]), 3.5, "Hero 2")


def edits(film, engine):
    groups = {case[0]: case for case in region.CASES}
    records = NUM["edits"] = {}
    section = "04   /   WAVE 7 · FAST REGION EDITING"
    with film.chapter("s4_fast_region_edit") as s:
        for case_id in EDIT_IDS:
            _, arch, prompt, box, expected = groups[case_id]
            title = "Giant pumpkin house" if expected == "swap" else prompt.capitalize()
            world = arch.replace("_", " ").title()
            before = region.reset(engine, arch)
            s.hold(scene(section, title, f"{world}\nSelect the edit region.", ["Input box"], before, box=box), 0.8)
            edited, elapsed = timed(engine.edit_region, prompt, box, seed=SEED, mode="auto", invert_steps=32)
            mode = edited["region_mode"]
            assert mode == expected and np.isfinite(edited["inv_loss"])
            if mode == "swap":
                assert not edited["is_small_prop"] and engine._z_trans_prev is not None
            records[case_id] = dict(architecture=arch, prompt=prompt, input_box_px=box, box_px=edited["box_px"],
                                    mode=mode, time_sec=elapsed, invert_steps=32, inv_loss=edited["inv_loss"],
                                    candidates=2 if mode == "swap" else 1, localization=edited["loc_method"])
            badges = [f"Mode  {mode}", f"Edit  {elapsed:.2f} s · wait cut"]
            s.hold(scene(section, title, f"{world}\nEdit pinned to world memory.", badges, edited["frame"]), 1.35)
            def detail(frame):
                return np.asarray(region.zoom(Image.fromarray(frame), box))
            caption = ("Best of two candidates · 32-step masked latent inversion · architecture-specific pin"
                       if mode == "swap" else f"{world} · 32-step masked latent inversion on the selected surface")
            s.hold(pair(section, title, detail(before), detail(edited["frame"]), "Before  /  2× detail",
                        "Edited  /  2× detail", caption, badges), 1.8,
                   {"snow_fountain": "Alpine fountain", "pumpkin_house": "Pumpkin swap"}.get(case_id))
            if case_id == "grass_fountain":
                fountain = detail(edited["frame"])
            if case_id == "shopfront_stall":
                s.hold(pair(section, "Two ways to use a selection", fountain, detail(edited["frame"]),
                            "Place  /  fountain", "Overlap  /  market stall",
                            "On open ground the editor adds a prop. At the shopfront it blends into the existing façade."),
                       1.2, "Place and overlap")
            print(f"{case_id}: {mode}, {elapsed:.3f} s", flush=True)
    return edited


def persistence(film, engine, edited):
    section = "05   /   EDIT PERSISTENCE"
    initial = edited["frame"]
    origin = engine.memory.cam_x, engine.memory.cam_y
    player = engine.memory.player_vx, engine.memory.player_vy
    pin_count = region.visible(engine)
    frames, cells = [], []
    for action in [3]*28 + [4]*28:
        frames.append(step(engine, action))
        cells.append(region.visible(engine))
    off = [t for t, n in enumerate(cells, 1) if n == 0]
    revisit = frames[-1]["frame"]
    x0, y0, x1, y1 = edited["box_px"]
    delta = np.subtract(initial[y0:y1, x0:x1], revisit[y0:y1, x0:x1], dtype=np.float64)
    psnr = region.psnr(delta)
    rec = NUM["revisit"] = dict(**trace(frames), box_px=edited["box_px"], origin=origin, player_origin=player,
                                 cam_path=[r["cam"] for r in frames], player_path=[r["player"] for r in frames],
                                 visible_cells=cells, offscreen_steps=off, offscreen_frames=len(off),
                                 offscreen_20_to_28=all(n == 0 for n in cells[19:28]),
                                 returned_to_origin=frames[-1]["cam"] == origin,
                                 player_returned=frames[-1]["player"] == player, revisit_psnr_db=psnr)
    assert rec["returned_to_origin"] and rec["player_returned"] and rec["offscreen_20_to_28"]
    assert pin_count == cells[-1] > 0 and np.isfinite(psnr)
    print(f"Pumpkin revisit: {psnr:.4f} dB, {len(off)} offscreen steps, origin verified", flush=True)
    with film.chapter("s5_edit_persistence") as s:
        s.hold(scene(section, "Leave the\npumpkin house", "Chinese Imperial\n28 steps west, then 28 east.",
                     [f"Start  ·  {pin_count} visible cells"], initial), 2.3)
        reentry = next(t for t in range(29, 57) if cells[t-1])
        for t, r in enumerate(frames, 1):
            title = "Walking west" if t <= 28 else "Walking east"
            desc = "The edit is outside the viewport." if not cells[t-1] else "Tracking the edit in world memory."
            view = scene(section, title, desc, [f"Step {t:02d} / 56", f"Visible pin cells  {cells[t-1]}"], r["frame"])
            s.add(view)
            if t in (20, 28, reentry):
                s.hold(view, 2.35)
        s.hold(pair(section, "The pumpkin house returns", initial, revisit,
                    "Before Walk (t=0)", "After 56-Step Return (t=56)",
                    "Camera and player returned to origin. PSNR uses RGB pixels inside the selected shop box.",
                    [f"Revisit {psnr:.2f} dB", f"{len(off)} offscreen frames"]), 2.5, "56-step revisit")


def surfaces(film, engine):
    section = "06   /   KNOB 2 · SURFACE MEDIUM"
    records = NUM["hd"] = {}
    with film.chapter("s6_knob2_surface_medium") as s:
        for arch, prompt in [SEEN[0], SEEN[1], OPEN[3]]:
            for medium in ("HD Clay Diorama", "HD Watercolor"):
                engine.reset(seed=SEED)
                pixel = engine.set_world_architecture(prompt)["frame"]
                styled, elapsed = timed(engine.set_global_style, STYLES[medium], seed=SEED)
                assert styled["frame"].shape == (512, 768, 3) and not styled["reused"]
                frames = [step(engine, k) for k in [3]*8+[4]*8]
                assert all(r["frame"].shape == styled["frame"].shape for r in frames)
                walk = trace(frames)
                records[f"{arch} / {medium}"] = dict(**walk, adapt_sec=elapsed,
                    hd_walk_fps=walk["walk_fps"], teacher_tiles=styled["num_teacher_tiles"],
                    prompt=STYLES[medium], architecture_prompt=prompt)
                print(f"{arch} / {medium}: adapted {elapsed:.2f} s; walk {walk['walk_fps']:.2f} FPS", flush=True)
                badges = [f"Adapt {elapsed:.2f} s · wait cut", f"HD walk {walk['walk_fps']:.2f} FPS"]
                label = arch.replace(" [Comp]", "")
                def view(rgb):
                    return scene(section, medium.replace("HD ", "HD\n"), f"{label}\nAdapted 768 × 512 decoder.", badges, rgb)
                s.hold(view(styled["frame"]), 1.5)
                for r in frames:
                    s.add(view(r["frame"]))
                if arch == "Original" and medium == "HD Clay Diorama":
                    clay_pair = pair(section, "One scene, two surfaces", pixel, styled["frame"],
                                     "16-bit Pixel Art (384×256)", "HD Clay Diorama (768×512)",
                                     "Both decoders render the same pose and architecture before the first walking step.", badges)
        s.hold(clay_pair, 2.6, "HD Clay pair")


def span(values, digits=2):
    lo, hi = min(values), max(values)
    return f"{lo:.{digits}f}" if lo == hi else f"{lo:.{digits}f}–{hi:.{digits}f}"


def closing(film):
    measured = studio("07   /   RECORDING METRICS")
    lettering(measured, 48, 100, "Measured Live in This Recording", 52, W-96, WHITE, "bold")
    all_arches = [*NUM["seen"].values(), *NUM["open_vocab"].values()]
    def edit_times(mode):
        return span([r["time_sec"] for r in NUM["edits"].values() if r["mode"] == mode])
    metrics = [
        ("Noise start", f"{NUM['start_ms']:.2f} ms"),
        ("Original walk", f"{NUM['original_walk']['walk_fps']:.2f} FPS"),
        ("Seen walk", span([r["walk_fps"] for k, r in NUM["seen"].items() if k != "Original"])+" FPS"),
        ("Open-vocabulary walk", span([r["walk_fps"] for r in NUM["open_vocab"].values()])+" FPS"),
        ("HD walk", span([r["hd_walk_fps"] for r in NUM["hd"].values()])+" FPS"),
        ("Knob 1 switch", span([r["switch_ms"] for r in all_arches])+" ms"),
        ("Place", edit_times("place")+" s"),
        ("Overlap", edit_times("overlap")+" s"),
        ("Swap", edit_times("swap")+" s"),
        ("56-step revisit", f"{NUM['revisit']['revisit_psnr_db']:.2f} dB"),
        ("Peak allocated VRAM", f"{NUM['peak_vram_gb']:.3f} GB"),
    ]
    for i, (label, value) in enumerate(metrics):
        col, row = divmod(i, 6)
        x, y = 48+col*747, 213+row*95
        ImageDraw.Draw(measured).line((x, y, x+693, y), fill=LINE, width=2)
        lettering(measured, x, y+24, label, 29, 330)
        lettering(measured, x+340, y+24, value, 30, 351, AQUA, "mono")
    status = studio("07   /   PROJECT STATUS")
    lettering(status, 48, 100, "Project Status & Open Frontiers (Waves 1–7)", 50, W-96, WHITE, "bold")
    rows = [
        ("VERIFIED MILESTONES", 213, AQUA),
        ("Zero-odometry, episodes 92–95", 282, WHITE),
        ("36.93 dB · 100% camera and collision recovery", 327, MUTED),
        ("OOD wall_ram and long_random", 395, WHITE),
        ("100% camera shifts on both routes", 440, MUTED),
        ("v3.4 translator and architecture-aware edit pins", 508, WHITE),
        ("34.36 dB validation · 61.9% lower border MAE", 553, MUTED),
        ("Wave 7 fast region edits and WebSocket streaming", 621, WHITE),
        ("4:4:4 Q96 · 12.52 / 16.73 FPS", 666, MUTED),
    ]
    for line, y, color in rows:
        lettering(status, 48, y, line, 22 if y == 213 else 28, 770, color, "mono" if y == 213 else "normal")
    ImageDraw.Draw(status).line((840, 207, 840, 755), fill=LINE, width=2)
    lettering(status, 887, 213, "OPEN FRONTIERS", 22, 590, AMBER, "mono")
    for i, line in enumerate(["4 of 6 adversarial OOD routes", "still stall at corners or off-center", "with probe_steps=1."]):
        lettering(status, 886, 282+i*43, line, 31, 601)
    for i, line in enumerate(["Knob 2 teacher adaptation takes", "about 25 s. Watercolor softens", "the player’s pixel sprite."]):
        lettering(status, 886, 508+i*43, line, 31, 601)
    with film.chapter("s7_summary_status") as s:
        s.hold(np.asarray(measured), 5, "Live measurements")
        s.hold(np.asarray(status), 5)


def finish(film):
    out = film.out
    listing = out / "concat.txt"
    listing.write_text("".join(f"file '{name}.mp4'\n" for name in film.chapters))
    video = out / "worldedit_v3_4_full_showcase.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat",
                    "-safe", "0", "-i", str(listing), "-c", "copy", str(video)], check=True)
    with imageio.get_reader(str(video), "ffmpeg") as reader:
        meta = reader.get_meta_data()
    assert meta["codec"] == "h264" and meta["size"] == (W, H) and meta["fps"] == FPS, meta
    assert 85 <= meta["duration"] <= 140 and abs(meta["duration"]-film.frames/FPS) < 0.08, meta
    if shutil.which("ffprobe"):
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                         "stream=codec_name,width,height,r_frame_rate,nb_frames", "-of", "json", str(video)])
        stream = json.loads(probe)["streams"][0]
        assert stream["codec_name"] == "h264" and int(stream["nb_frames"]) == film.frames
        assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (W, H, "30/1")
    assert len(film.marks) == len(set(film.marks.values())) == 12
    labels = {idx: (i, label) for i, (label, idx) in enumerate(film.marks.items())}
    sheet = Image.new("RGB", (2304, 1296), BG)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened()
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.dtype == np.uint8 and frame.shape == (H, W, 3)
            # uint8 contains only finite values. Check every decoded frame for image content.
            assert np.ptp(frame[::8, ::8]) > 16, count
            if count in labels:
                index, label = labels[count]
                x, y = (index%3)*768, (index//3)*324
                thumb = cv2.resize(frame, (568, 320), interpolation=cv2.INTER_AREA)
                sheet.paste(Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)), (x+3, y+2))
                draw = ImageDraw.Draw(sheet)
                draw.line((x+580, y+20, x+580, y+300), fill=LINE, width=2)
                draw.text((x+597, y+103), f"{count//FPS//60:02d}:{count//FPS%60:02d}.{count%FPS:02d}",
                          font=font(18, "mono"), fill=AQUA)
                words, lines = label.split(), [""]
                for word in words:
                    candidate = (lines[-1] + " " + word).strip()
                    if lines[-1] and draw.textlength(candidate, font=font(20, "bold")) > 160:
                        lines.append(word)
                    else:
                        lines[-1] = candidate
                draw.multiline_text((x+596, y+144), "\n".join(lines), font=font(20, "bold"), fill=WHITE, spacing=5)
            count += 1
    finally:
        cap.release()
    assert count == film.frames and max(labels) < count
    sheet_path = out / "qa_showcase_keyframes.png"
    sheet.save(sheet_path)
    with Image.open(sheet_path) as validated:
        assert validated.size == (2304, 1296)
        validated.verify()
    NUM.update(chapters=film.chapters, qa_keyframe_indices=film.marks,
               video=dict(codec=meta["codec"], size=meta["size"], fps=meta["fps"], frames=count,
                          duration_sec=meta["duration"], verified_decoded_frames=count))
    (out / "showcase_numbers.json").write_text(json.dumps(NUM, indent=2, allow_nan=False)+"\n")
    for name in film.chapters:
        (out / (name+".mp4")).unlink()
    listing.unlink()
    print(f"Verified {count} frames, {meta['duration']:.2f} s, 12 decoded QA stills.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/showcase")
    args = parser.parse_args()
    check = subprocess.run(["pgrep", "-af", "[u]i/server.py"], capture_output=True, text=True)
    if check.returncode != 1:
        raise RuntimeError("UI server preflight failed: "+check.stdout+check.stderr)
    print("UI server check clear. Loading one Strategy C engine.", flush=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True, num_steps=3)
    assert engine.stage1_mode == "ncc_no_odom" and not hasattr(engine, "odometry")
    region.warmup(engine)
    torch.cuda.reset_peak_memory_stats()
    print("Decoder graphs, SDXL, LoRA and SAM warm. Recording.", flush=True)
    NUM.update(seed=SEED, gpu=torch.cuda.get_device_name(), stage1_mode=engine.stage1_mode,
               num_steps=engine.num_steps, source="Live engine display decoder; offline figures on evidence cards.",
               timing="CUDA-synchronized wall time through host-visible RGB; walks exclude studio and pin queries.")
    args.out.mkdir(parents=True, exist_ok=True)
    film = Film(args.out)
    opening(film, engine)
    architectures(film, engine, seen=True)
    architectures(film, engine, seen=False)
    pumpkin = edits(film, engine)
    persistence(film, engine, pumpkin)
    surfaces(film, engine)
    NUM["peak_vram_gb"] = torch.cuda.max_memory_allocated()/1e9
    closing(film)
    finish(film)


if __name__ == "__main__":
    main()
