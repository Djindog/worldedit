"""Evaluate orientation-aware region edits and their persistence after a 24-step walk."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_v3_1_switch_cfg import PROMPTS
from src.region_edit import _axis_ortho_score
from src.tuxemon_sim import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_UP
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/wave8"
SEED = 42
STEPS_OUT = 24
CASES = [
    ("road_car_showcase", "original", "red sports car", (92, 174, 148, 206)),
    ("road_car_cjm", "original", "a red car", (40, 130, 104, 162)),
    ("winter_sports_car", "winter_alpine", "red sports car", (92, 174, 148, 206)),
    ("blue_van", "original", "a blue delivery van", (92, 174, 152, 206)),
    ("square_fountain", "original", "a stone fountain", (92, 174, 148, 214)),
    ("pumpkin_swap", "original", "replace this building with a gothic pumpkin house", (196, 138, 304, 216)),
]


def walk(engine, legs, initial, box):
    origin = engine.memory.cam_x, engine.memory.cam_y
    waypoints = []
    for outbound, inbound, steps in legs:
        waypoints.append(((engine.memory.cam_x, engine.memory.cam_y), inbound))
        for _ in range(steps):
            turn = engine.step(outbound)
    _, visible = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
    midpoint_cells = int(visible.count_nonzero())
    # Camera motion can stall on a step. Sample the aligned viewport on return.
    steps_back = 0
    result = turn
    for waypoint, inbound in reversed(waypoints):
        while result["cam_pos"] != waypoint and steps_back < 2 * STEPS_OUT:
            result = engine.step(inbound)
            steps_back += 1
    returned = result["cam_pos"] == origin
    revisit = result["frame"]
    x0, y0, x1, y1 = box
    patch = np.s_[y0:y1, x0:x1]
    return revisit, dict(steps_out=STEPS_OUT, steps_back=steps_back, origin=origin,
                         turn_position=turn["cam_pos"], revisit_position=result["cam_pos"],
                         offscreen=midpoint_cells == 0, visible_pin_cells_at_turn=midpoint_cells,
                         returned_to_origin=returned, revisit_psnr_db=psnr(initial, revisit) if returned else None,
                         revisit_box_psnr_db=psnr(initial[patch], revisit[patch]) if returned else None)


def psnr(initial, revisit):
    mse = np.square(initial.astype(np.float64) - revisit).mean()
    # JSON has no positive infinity. Preserve the exact-match case explicitly.
    return float(10 * np.log10(255 ** 2 / mse)) if mse else "Infinity"


def measure(engine, case):
    name, arch, prompt, box = case
    before = engine.reset(seed=SEED, arch_theme=PROMPTS.get(arch, arch))["frame"]
    torch.cuda.synchronize()
    start = perf_counter()
    edited = engine.edit_region(prompt, box, seed=SEED)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start

    initial = edited["frame"]
    orient = edited["orientation"]
    hv_ratio, axis_ratio = _axis_ortho_score(initial, box, orient)
    # The south street blocks the return from a 24-step downward walk at the shop.
    if name == "pumpkin_swap":
        direction = "right 18, down 6"
        legs = [(ACTION_RIGHT, ACTION_LEFT, 18), (ACTION_DOWN, ACTION_UP, 6)]
    else:
        direction = "right"
        legs = [(ACTION_RIGHT, ACTION_LEFT, STEPS_OUT)]
    revisit, metrics = walk(engine, legs, initial, box)
    row = dict(case_id=name, arch=arch, prompt=prompt, box_px=box, total_sec=elapsed,
               region_mode=edited["region_mode"], orientation=orient, num_candidates=edited["num_candidates"],
               hv_ratio=hv_ratio, axis_ratio=axis_ratio, direction=direction,
               **metrics)
    if not metrics["offscreen"] and metrics["returned_to_origin"]:
        # Check the opposite edge using the unobstructed streets from the Wave 7 walks.
        if name != "pumpkin_swap":
            direction = "up 16, left 8"
            legs = [(ACTION_UP, ACTION_DOWN, 16), (ACTION_LEFT, ACTION_RIGHT, 8)]
        else:
            direction = "left 24"
            legs = [(ACTION_LEFT, ACTION_RIGHT, STEPS_OUT)]
        _, followup = walk(engine, legs, revisit, box)
        row["followup_walk"] = dict(direction=direction, **followup)
    return row, (before, initial, revisit)


def save_sheet(rows, frames, path):
    h, w = frames[0][0].shape[:2]
    margin, gap, header, label = 12, 6, 40, 32
    sheet = Image.new("RGB", (2 * margin + 4 * w + 3 * gap, header + len(rows) * (h + label + gap)), "#151b24")
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, title in enumerate(("Before", "Edited", "3× Zoom on Box", "Revisit")):
        draw.text((margin + j * (w + gap), 10), title, fill="white", font=bold)
    for i, (row, triplet) in enumerate(zip(rows, frames)):
        before, initial, revisit = map(Image.fromarray, triplet)
        box = row["box_px"]
        zoom = initial.resize((3 * w, 3 * h), Image.Resampling.NEAREST)
        x = max(0, min(2 * w, (3 * (box[0] + box[2]) - w) // 2))
        top = max(0, min(2 * h, (3 * (box[1] + box[3]) - h) // 2))
        panel = zoom.crop((x, top, x + w, top + h))
        ImageDraw.Draw(before).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline="#ffcf62", width=2)
        y = header + i * (label + h + gap)
        draw.text((margin, y + 4), row["case_id"], fill="white", font=bold)
        psnr_db = row["revisit_psnr_db"]
        psnr_label = f"{float(psnr_db):.2f} dB" if psnr_db is not None else "camera missed origin"
        metrics = (f"{row['region_mode']}  /  {row['orientation']}  /  {row['num_candidates']} candidates"
                   f"     {row['total_sec']:.3f} s     H/V {row['hv_ratio']:.3f}     Axis {row['axis_ratio']:.3f}"
                   f"     Offscreen {row['offscreen']}     Revisit {psnr_label}")
        draw.text((sheet.width - margin, y + 4), metrics, anchor="ra", fill="#b8deee", font=font)
        for j, image in enumerate((before, initial, panel, revisit)):
            sheet.paste(image, (margin + j * (w + gap), y + label))
    sheet.save(path)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom")
    engine.warmup()
    engine.reset(seed=SEED)
    engine.edit_region(CASES[0][2], CASES[0][3], seed=SEED)
    engine.reset(seed=SEED, arch_theme=PROMPTS["winter_alpine"])
    engine.step(ACTION_RIGHT)
    print("Warmup complete.", flush=True)

    rows, frames = [], []
    for case in CASES:
        row, triplet = measure(engine, case)
        rows.append(row)
        frames.append(triplet)
        print(json.dumps(row, allow_nan=False), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(seed=SEED, gpu=torch.cuda.get_device_name(), stage1_mode=engine.stage1_mode,
                  walk="24 steps outward, then reverse until the camera returns to its origin.",
                  timing="CUDA-synchronized wall time for edit_region, in seconds.",
                  edges="Native edited display RGB inside box_px, exclusive upper bounds.",
                  revisit="PSNR against the display at the start of each walk, full frame and inside box_px.",
                  cases=rows)
    metrics = OUT / "perspective_metrics.json"
    sheet = OUT / "qa_w8_perspective.png"
    metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_sheet(rows, frames, sheet)
    print(metrics, sheet, sep="\n")


if __name__ == "__main__":
    main()
