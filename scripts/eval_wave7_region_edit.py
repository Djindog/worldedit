"""Warm region edits, measured pin persistence, and paired RGB inversion fidelity."""
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV, PROMPTS
from scripts.eval_wave2_edit_visibility import SHOP
from src import region_edit
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/wave7"
SEED = 42
GRASS = (118, 22, 166, 62)
ROAD = (92, 174, 148, 206)
SHOPFRONT = (254, 178, 314, 226)
CASES = [
    ("grass_fountain", "original", "fountain", GRASS, "place"),
    ("road_car", "original", "red sports car", ROAD, "place"),
    ("shopfront_stall", "original", "wooden market stall", SHOPFRONT, "overlap"),
    ("pumpkin_house", "chinese_imperial", "replace this building with a giant pumpkin house", SHOP, "swap"),
    ("snow_fountain", "winter_alpine", "glowing stone fountain", GRASS, "place"),
    ("lantern_shrine", "edo_sakura", "replace this building with a stone lantern shrine", SHOP, "swap"),
]
# First halves in camera coordinates. Steps are one 8 px cell apiece.
HALF = {
    "grass_fountain": [2] * 14 + [3] * 7 + [4] * 7,
    "road_car": [1] * 16 + [3] * 12,
    "shopfront_stall": [3] * 28,
    "pumpkin_house": [3] * 28,
    "snow_fountain": [2] * 14 + [3] * 7 + [4] * 7,
    # The shrine has seven pinned cells still visible after 20 steps west.
    "lantern_shrine": [1] * 20 + [3] * 8,
}
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3}
RING = 16


def reset(engine, arch):
    result = engine.reset(seed=SEED)
    if arch != "original":
        result = engine.set_world_architecture(PROMPTS.get(arch, arch), seed=SEED)
    assert result["active_arch"] == PROMPTS.get(arch, arch)
    return result["frame"]


def warmup(engine):
    engine.warmup()
    assert engine._dec_graph is not None
    reset(engine, "original")
    engine.editor._ensure_clipseg_cpu()
    warm = engine.edit_region("fountain", GRASS, seed=SEED)
    assert engine.editor._lora_attached and engine.editor._sam_model is not None
    assert warm["inv_loss"] is not None
    # The default single-candidate edit bypasses the CLIPSeg CLIP ranking branch.
    image = warm["frame"]
    engine.editor._select_best_candidate([image, image], np.ones(image.shape[:2]), "fountain")
    opts = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **opts).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)
    with torch.no_grad():
        clip(**processor(text=["fountain"], images=Image.fromarray(image), return_tensors="pt"))
    for arch in ("chinese_imperial", "winter_alpine", "edo_sakura"):
        reset(engine, arch)
        engine.step(3)
    reset(engine, "original")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def edit(engine, case, steps):
    _, arch, prompt, box, _ = case
    before = reset(engine, arch)
    captured = {}
    footprint = region_edit._footprint
    commit = region_edit._commit_surface_edit

    def capture_footprint(*args):
        res = footprint(*args)
        captured["core"] = res[0]
        return res

    def capture_commit(engine, translated, z, mask, *args):
        res = commit(engine, translated, z, mask, *args)
        captured.update(latent=z, mask=mask)
        return res

    with patch.object(region_edit, "_footprint", capture_footprint), \
            patch.object(region_edit, "_commit_surface_edit", capture_commit):
        torch.cuda.synchronize()
        start = perf_counter()
        result = engine.edit_region(prompt, box, seed=SEED, mode="auto", invert_steps=steps)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    return before, result, captured, elapsed


def visible(engine):
    _, mask = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
    return int(mask.count_nonzero().item())


def walk(engine, half):
    assert len(half) == 28
    actions = half + [OPPOSITE[a] for a in reversed(half)]
    origin = engine.memory.cam_x, engine.memory.cam_y
    player_origin = engine.memory.player_vx, engine.memory.player_vy
    start_cells = visible(engine)
    path, cells, collisions = [], [], []
    elapsed = 0.0
    for t, action in enumerate(actions, 1):
        start = perf_counter()
        result = engine.step(action)  # step copies the decoded GPU frame to CPU
        elapsed += perf_counter() - start
        path.append(result["cam_pos"])
        cells.append(visible(engine))
        if not result["moved"]:
            collisions.append(t)
        if t == 28:
            midpoint = result["frame"]
    off = [t for t, n in enumerate(cells, 1) if n == 0]
    return dict(actions=actions, origin=origin, path=path, returned_to_origin=path[-1] == origin,
                player_returned=result["player_vpos"] == player_origin, collision_steps=collisions,
                visible_cells=cells, offscreen_steps=off, offscreen_20_to_28=all(n == 0 for n in cells[19:28]),
                pinned_cells_initial=start_cells, pinned_cells_revisit=cells[-1], walk_fps=len(actions) / elapsed
                ), midpoint, result["frame"]


def psnr(diff):
    mse = np.square(diff.astype(np.float64)).mean()
    return float(10 * np.log10(255**2 / mse)) if mse else float("inf")


def inversion_scores(case_id, steps, result, cap, elapsed, engine):
    # Read the exact latent supplied to memory.write[_arch]_edit on both surfaces.
    decoded = engine._decode_canonical(cap["latent"])
    target = result.get("edited_arch_rgb", result["canon_frame"])
    mask = cap["mask"].cpu().numpy().repeat(8, axis=0).repeat(8, axis=1)
    edges = (cv2.Canny(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), 50, 100) > 0) & mask
    assert mask.any() and edges.any()
    diff = decoded.astype(np.float32) - target
    return dict(case_id=case_id, invert_steps=steps, total_sec=elapsed, inv_loss=result["inv_loss"],
                fidelity_psnr_db=psnr(diff[mask]), edge_psnr_db=psnr(diff[edges]),
                edge_mae=float(np.abs(diff[edges]).mean()), touched_pixels=int(mask.sum()),
                edge_pixels=int(edges.sum()), target_sha256=sha256(target.tobytes()).hexdigest(),
                mask_sha256=sha256(mask.tobytes()).hexdigest())


def zoom(image, box):
    w, h = image.size
    x0, y0, x1, y1 = box
    x = min(w // 2, max(0, (x0 + x1) // 2 - w // 4))
    y = min(h // 2, max(0, (y0 + y1) // 2 - h // 4))
    return image.crop((x, y, x + w // 2, y + h // 2)).resize(image.size, Image.Resampling.NEAREST)


def sheet(rows, images):
    w, h = images[0][0].shape[1::-1]
    gap, margin, header, label = 6, 16, 50, 39
    sheet = Image.new("RGB", (2 * margin + 5 * w + 4 * gap, header + len(rows) * (label + h + gap) + margin),
                      "#141a22")
    draw = ImageDraw.Draw(sheet)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    regular = ImageFont.truetype("DejaVuSans.ttf", 17)
    for i, title in enumerate(("Before", "Region Edit (t=0)", "2x Zoom on Edit", "Offscreen (t=28)", "Revisit (t=56)")):
        draw.text((margin + i * (w + gap), 15), title, font=bold, fill="white")
    for i, (r, frames) in enumerate(zip(rows, images)):
        y = header + i * (label + h + gap)
        draw.text((margin, y + 6), f"{i + 1}   {r['arch']}   /   {r['prompt']}", font=regular, fill="white")
        metrics = (f"{r['region_mode']}   |   {r['total_sec']:.2f} s   |   revisit {r['revisit_psnr']:.2f} dB   |   "
                   f"border MAE {r['border_harmony_mae']:.2f}   |   {r['walk_fps']:.1f} FPS")
        draw.text((sheet.width - margin, y + 6), metrics, anchor="ra", font=regular, fill="#a9d9ef")
        before, initial, off, revisit = map(Image.fromarray, frames)
        x0, y0, x1, y1 = r["input_box_px"]
        ImageDraw.Draw(before).rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffdc78", width=2)
        for j, image in enumerate((before, initial, zoom(initial, r["box_px"]), off, revisit)):
            sheet.paste(image, (margin + j * (w + gap), y + label))
    path = OUT / "qa_w7_region_edit.png"
    sheet.save(path, optimize=True)
    assert sheet.width >= 1800 and path.stat().st_size <= 4_000_000


def main():
    check = subprocess.run(["pgrep", "-af", "[u]i/server.py"], capture_output=True, text=True)
    if check.returncode != 1:
        raise RuntimeError(f"UI server check requires no matches: {check.stdout}{check.stderr}")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True, num_steps=3)
    assert engine.stage1_mode == "ncc_no_odom"
    warmup(engine)
    graph = engine._dec_graph
    print("Warmup complete. GPU peak counter reset.", flush=True)
    rows, images, ablation = [], [], []
    for case in CASES:
        case_id, arch, prompt, box, expected = case
        before, edited, cap, sec = edit(engine, case, 32)
        initial = edited["frame"]
        core = cap["core"]
        ring = (cv2.dilate(core, np.ones((2 * RING + 1,) * 2, np.uint8)) > 0) & (core == 0)
        assert ring.any()
        if case in (CASES[0], CASES[3]):
            ablation.append(inversion_scores(case_id, 32, edited, cap, sec, engine))
        del cap
        assert engine._dec_graph is graph
        metrics, off, revisit = walk(engine, HALF[case_id])
        x0, y0, x1, y1 = edited["box_px"]
        diff = initial.astype(np.float32) - revisit
        row = dict(case_id=case_id, arch=arch, active_arch=edited["active_arch"], prompt=prompt,
                   input_box_px=box, box_px=edited["box_px"], region_mode=edited["region_mode"],
                   expected_region_mode=expected, loc_method=edited["loc_method"], total_sec=sec,
                   gen_sec=edited["gen_sec"], inv_loss=edited["inv_loss"],
                   revisit_psnr=psnr(diff[y0:y1, x0:x1]), border_ring_px=RING,
                   border_ring_pixels=int(ring.sum()), border_harmony_mae=float(np.abs(
                       initial[ring].astype(np.float32) - before[ring]).mean()), **metrics)
        rows.append(row)
        images.append((before, initial, off, revisit))
        print(f"{case_id:16} {row['region_mode']:8} {sec:6.2f} s  {row['walk_fps']:5.1f} FPS  "
              f"off20-28={row['offscreen_20_to_28']}  origin={row['returned_to_origin']}  "
              f"blocked={row['collision_steps']}  pins={row['pinned_cells_revisit']}", flush=True)

    for case in (CASES[0], CASES[3]):
        _, edited, cap, sec = edit(engine, case, 0)
        ablation.append(inversion_scores(case[0], 0, edited, cap, sec, engine))
        del cap
    ablation.sort(key=lambda r: (r["case_id"], r["invert_steps"]))
    peak = torch.cuda.max_memory_allocated() / 1e9
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(seed=SEED, stage1_mode=engine.stage1_mode, num_steps=engine.num_steps,
                  gpu=torch.cuda.get_device_name(), peak_vram_gb=peak, cases=rows, invert_ablation=ablation,
                  border_region="16 px square dilation of the actual core mask, excluding the core, clipped to viewport. RGB MAE on 0..255.",
                  revisit_region="Display RGB inside box_px, exclusive upper bounds.",
                  inversion_region="Committed latent cells expanded to native RGB pixels. Edge subset is Canny(50,100) on target luminance.",
                  timing="Synchronized edit wall time. Walk FPS times engine.step through the host frame copy, excluding pin queries.")
    (OUT / "region_edit_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    sheet(rows, images)
    print("Case              Mode       Edit s   PSNR dB   Border MAE   Walk FPS")
    for r in rows:
        print(f"{r['case_id']:16}  {r['region_mode']:8} {r['total_sec']:7.2f} {r['revisit_psnr']:9.2f}"
              f" {r['border_harmony_mae']:12.2f} {r['walk_fps']:10.1f}")
    print("Ablation          Steps    Edit s   Fidelity dB   Edge dB   Edge MAE")
    for a in ablation:
        print(f"{a['case_id']:16} {a['invert_steps']:6} {a['total_sec']:9.2f} {a['fidelity_psnr_db']:13.2f}"
              f" {a['edge_psnr_db']:9.2f} {a['edge_mae']:10.2f}")
    print(f"Peak allocated VRAM {peak:.3f} GB")
    assert len(rows) == 6
    for r in rows:
        assert r["inv_loss"] is not None and np.isfinite(r["inv_loss"]), r["case_id"]
        assert r["region_mode"] == r["expected_region_mode"], (r["case_id"], r["region_mode"])
        if r["region_mode"] in ("place", "overlap"):
            assert r["total_sec"] < 6.5, (r["case_id"], r["total_sec"])
        assert r["offscreen_20_to_28"] and r["returned_to_origin"] and r["player_returned"], r["case_id"]
        assert not r["collision_steps"] and r["pinned_cells_initial"] == r["pinned_cells_revisit"] > 0, r["case_id"]
        assert r["walk_fps"] >= (18 if r["arch"] == "original" else 13), r["case_id"]
    for zero, refined in (ablation[:2], ablation[2:]):
        assert zero["case_id"] == refined["case_id"] and (zero["invert_steps"], refined["invert_steps"]) == (0, 32)
        assert zero["target_sha256"] == refined["target_sha256"] and zero["mask_sha256"] == refined["mask_sha256"]
    assert peak <= 17.0, peak
    print("All checks passed.")


if __name__ == "__main__":
    main()
