"""Audit 13 region edits at native resolution and after an out-and-back walk."""
import os

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_v3_1_switch_cfg import PROMPTS
from scripts.eval_wave8_perspective import STEPS_OUT, walk
from src.region_edit import _axis_ortho_score, _context_crop, _orientation_fit_metrics, _square_crop
from src.tuxemon_sim import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/region_edit_audit"
SEED = 42
RING_PX = 6
CAR_CASES = [
    ("red_car_56x32", "original", "red car", (92, 174, 148, 206), "right"),
    ("red_car_80x36_wide", "original", "red car", (78, 174, 158, 210), "right"),
    ("red_car_96x40_wide", "original", "red car", (70, 174, 166, 214), "right"),
    ("red_car_104x40_top", "original", "red car", (92, 44, 196, 84), "right"),
    ("red_car_38x76_tall", "original", "red car", (112, 54, 150, 130), "right"),
    ("red_car_56x48_square", "original", "red car", (92, 168, 148, 216), "right"),
    ("winter_red_sports_car", "winter_alpine", "red sports car", (92, 174, 148, 206), "right"),
]
DIVERSE_CASES = [
    ("blue_van_84x36", "original", "a blue delivery van", (80, 174, 164, 210), "right"),
    ("stone_fountain_56x40", "original", "a stone fountain", (92, 174, 148, 214), "up_left"),
    ("street_lamp_28x64_tall", "original", "a glowing street lamp", (132, 44, 160, 108), "right"),
    ("park_bench_84x36_grass", "original", "a wooden park bench", (12, 24, 96, 60), "right"),
    ("pumpkin_house_swap", "original", "replace this building with a gothic pumpkin house", (196, 138, 304, 216), "left"),
    ("edo_lantern_shrine_swap", "edo_sakura", "replace this building with a stone lantern shrine", (196, 138, 304, 216), "left"),
]
CASES = CAR_CASES + DIVERSE_CASES
WALKS = {
    "right": [(ACTION_RIGHT, ACTION_LEFT, STEPS_OUT)],
    "left": [(ACTION_LEFT, ACTION_RIGHT, STEPS_OUT)],
    "up_left": [(ACTION_UP, ACTION_DOWN, 16), (ACTION_LEFT, ACTION_RIGHT, 8)],
}
COLUMNS = ("Before (Yellow Box)", "Edited (Full View)", "3x Zoom on Box", "Revisit (24-step Return)")


def box_fit_metrics(before, initial, box, orient):
    """Compare display RGB inside the requested box, preserving its aspect ratio."""
    h, w = initial.shape[:2]
    x0, y0, x1, y1 = box
    core = np.zeros((h, w), dtype=np.uint8)
    core[y0:y1, x0:x1] = 1
    crop, side = _context_crop(box, (h, w), RING_PX)

    def upscale(array, border):
        patch = _square_crop(array, crop, side, border)
        return cv2.resize(patch, (1024, 1024), interpolation=cv2.INTER_NEAREST)

    _, _, tilt_err, clip_ratio = _orientation_fit_metrics(
        upscale(initial, cv2.BORDER_REPLICATE), upscale(core, cv2.BORDER_CONSTANT),
        orient, upscale(before, cv2.BORDER_REPLICATE))
    return tilt_err, clip_ratio


def measure(engine, case):
    case_id, arch, prompt, box, direction = case
    before = engine.reset(seed=SEED, arch_theme=PROMPTS.get(arch, arch))["frame"]
    torch.cuda.synchronize()
    start = perf_counter()
    edited = engine.edit_region(prompt, box, seed=SEED, ring_px=RING_PX)
    torch.cuda.synchronize()
    total_sec = perf_counter() - start

    initial = edited["frame"]
    if not (before.shape == initial.shape == edited["canon_frame"].shape == (256, 384, 3)):
        raise ValueError(f"{case_id} requires aligned 384×256 display and canonical RGB")
    orient = edited["orientation"]
    hv_ratio, axis_ratio = _axis_ortho_score(initial, box, orient)
    tilt_err, clip_ratio = box_fit_metrics(before, initial, box, orient)
    revisit, walk_metrics = walk(engine, WALKS[direction], initial, box)
    edit_keys = ("region_mode", "orientation", "is_small_prop", "num_candidates", "loc_method", "gen_sec", "inv_loss")
    row = dict(case_id=case_id, arch=arch, prompt=prompt, box_px=box, box_wh=(box[2] - box[0], box[3] - box[1]),
               **{key: edited[key] for key in edit_keys}, total_sec=total_sec, hv_ratio=hv_ratio, axis_ratio=axis_ratio,
               tilt_err=tilt_err, clip_ratio=clip_ratio, direction=direction, **walk_metrics)
    return row, (before, initial, revisit)


def zoom_panel(image, box):
    w, h = image.size
    x0, y0, x1, y1 = box
    left = max(0, min(2 * w, (3 * (x0 + x1) - w) // 2))
    top = max(0, min(2 * h, (3 * (y0 + y1) - h) // 2))
    zoom = image.resize((3 * w, 3 * h), Image.Resampling.NEAREST)
    return zoom.crop((left, top, left + w, top + h))


def save_sheet(results, path):
    w, h = results[0][1][0].shape[1::-1]
    margin, gap, header, label = 12, 6, 40, 48
    sheet = Image.new("RGB", (2 * margin + 4 * w + 3 * gap, header + len(results) * (label + h + gap)), "#151b24")
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for j, column in enumerate(COLUMNS):
        draw.text((margin + j * (w + gap), 10), column, fill="white", font=title)
    for i, (row, frames) in enumerate(results):
        before, initial, revisit = map(Image.fromarray, frames)
        x0, y0, x1, y1 = row["box_px"]
        ImageDraw.Draw(before).rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffdc51", width=2)
        y = header + i * (label + h + gap)
        bw, bh = row["box_wh"]
        left = f'{row["case_id"]} — "{row["prompt"]}" ({bw}x{bh})'
        score = row["revisit_psnr_db"]
        psnr_label = "N/A" if score is None else f"{float(score):.2f}"
        right = (f"{row['region_mode']} / {row['orientation']} / small={row['is_small_prop']} / K={row['num_candidates']}"
                 f"  tilt={row['tilt_err']:.3f}  clip={row['clip_ratio']:.3f}"
                 f"  {row['total_sec']:.2f}s  {psnr_label} dB  offscreen={row['offscreen']} ({row['loc_method']})")
        for line, offset, face, color in ((left, 3, bold, "white"), (right, 25, font, "#b8deee")):
            x_min, _, x_max, _ = draw.textbbox((0, 0), line, font=face)
            if x_max - x_min > sheet.width - 2 * margin:
                raise ValueError(f"Row header exceeds sheet width for {row['case_id']}")
            draw.text((margin - x_min, y + offset), line, fill=color, font=face)
        for j, panel in enumerate((before, initial, zoom_panel(initial, row["box_px"]), revisit)):
            sheet.paste(panel, (margin + j * (w + gap), y + label))
    sheet.save(path)


def print_summary(rows):
    columns = ("case_id", "region_mode", "orientation", "num_candidates", "total_sec",
               "tilt_err", "clip_ratio", "revisit_psnr_db", "revisit_box_psnr_db", "offscreen")
    table = [columns]
    for row in rows:
        cells = []
        for key in columns:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:.3f}" if key in ("tilt_err", "clip_ratio") else f"{value:.2f}")
            else:
                cells.append("N/A" if value is None else str(value))
        table.append(cells)
    widths = [max(map(len, column)) for column in zip(*table)]
    for cells in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip())


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom")
    engine.warmup()
    # Exercise both candidate counts, translated edits, and building localization before timing.
    for case in (CAR_CASES[0], CAR_CASES[-1], DIVERSE_CASES[-1]):
        _, arch, prompt, box, _ = case
        engine.reset(seed=SEED, arch_theme=PROMPTS.get(arch, arch))
        engine.edit_region(prompt, box, seed=SEED)
        engine.step(ACTION_RIGHT)
    torch.cuda.synchronize()
    print("Warmup complete.", flush=True)

    results = []
    for case in CASES:
        row, frames = measure(engine, case)
        results.append((row, frames))
        print(f"[{len(results)}/{len(CASES)}] {row['case_id']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    save_sheet(results[:len(CAR_CASES)], OUT / "region_edit_cars_audit.png")
    save_sheet(results[len(CAR_CASES):], OUT / "region_edit_diverse_audit.png")
    rows = [row for row, _ in results]
    report = dict(seed=SEED, gpu=torch.cuda.get_device_name(), stage1_mode=engine.stage1_mode,
                  timing="CUDA-synchronized wall time for edit_region, in seconds.",
                  orientation_fit="Before/edited display RGB and requested box mask, square context crop resized to 1024 with nearest neighbor.",
                  revisit="PSNR against the initial edited display, at the camera origin only.",
                  cases=rows)
    (OUT / "audit_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    returned = sum(row["returned_to_origin"] for row in rows)
    offscreen = sum(row["offscreen"] for row in rows)
    print_summary(rows)
    print(f"{len(rows)} cases on {report['gpu']}, {offscreen} offscreen at turn, {returned} returned to origin.")
    print(f"Median warm edit {median(row['total_sec'] for row in rows):.2f}s. Results in {OUT}")


if __name__ == "__main__":
    main()
