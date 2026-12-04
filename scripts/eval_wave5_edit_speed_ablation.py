"""Seed-matched speed and displayed-crop quality for four Phase 2 edit budgets."""
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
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
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV
from scripts.eval_wave4_arch_edit_harmony import ACTIONS, SEED, SHOP, border_mae, psnr, switch, walk
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/wave5"
PUMPKIN = "replace this building with a giant pumpkin house"
FORTRESS = "replace this building with a dark stone fortress"
CASES = [
    ("chinese_imperial", PUMPKIN),
    ("chinese_imperial", FORTRESS),
    ("winter_alpine", PUMPKIN),
    ("edo_sakura", PUMPKIN),
]
CONFIGS = {
    "A_baseline": (20, 2),
    "B_14step_k2": (14, 2),
    "C_16step_k1": (16, 1),
    "D_14step_k1": (14, 1),
}


def timed_edit(engine, prompt, steps, candidates):
    run = engine.editor.edit_object
    masks = []

    def capture(**kwargs):
        result = run(**kwargs)
        masks.append(result["mask_px"])
        return result

    with patch.object(engine.editor, "edit_object", capture):
        torch.cuda.synchronize()
        start = perf_counter()
        edited = engine.edit_object(prompt, seed=SEED, override_box_px=SHOP,
                                    num_steps=steps, num_candidates=candidates)
        torch.cuda.synchronize()
        seconds = perf_counter() - start

    mask, = masks
    mask = np.asarray(mask)
    if mask.max() <= 1:
        mask = mask.astype(np.uint8) * 255
    foreground = mask > 127
    assert "sam" in edited["loc_method"] and foreground.any(), edited["loc_method"]
    return edited, foreground, seconds


def ortho_hv_ratio(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    d1 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
    d2 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32)
    gd1 = np.abs(cv2.filter2D(gray, cv2.CV_32F, d1))
    gd2 = np.abs(cv2.filter2D(gray, cv2.CV_32F, d2))
    return float((gx.mean() + gy.mean()) / (gd1.mean() + gd2.mean() + 1e-4))


def score_crop(clip, processor, editor, edited, prompt):
    x0, y0, x1, y1 = edited["box_px"]
    crop = edited["frame"][y0:y1, x0:x1]
    image = Image.fromarray(crop)
    target = edited["target_desc"]
    inputs = processor(images=image, text=[target, prompt], padding=True, return_tensors="pt")
    output = clip(**inputs)
    target_sim, prompt_sim = (output.image_embeds @ output.text_embeds.T)[0].tolist()

    texts = [f"a clear recognizable pixel art {target}", f"a crisp 2d RPG game {target}",
             "blurry messy abstract glitch", "empty plain green grass and bare dirt"]
    inputs = editor._clipseg_proc(images=[image], text=texts, padding=True, return_tensors="pt")
    # The candidate scorer stages this backbone back on CPU after selection.
    output = editor._clipseg_model.clip(**inputs)
    sims = (output.image_embeds @ output.text_embeds.T)[0]
    clarity = float(sims[:2].mean() - 0.65 * sims[2:].mean())
    return dict(openclip_sim=target_sim, openclip_sim_full_prompt=prompt_sim,
                clip_clarity=clarity, ortho_hv_ratio=ortho_hv_ratio(crop))


def config_means(rows):
    means = {}
    for name in CONFIGS:
        group = [r for r in rows if r["config"] == name]
        assert len(group) == len(CASES)
        metrics = {f"mean_{k}": mean(r[k] for r in group) for k in
                   ("total_sec", "openclip_sim", "openclip_sim_full_prompt", "clip_clarity",
                    "ortho_hv_ratio", "revisit_psnr", "border_harmony_mae")}
        metrics["offscreen_pass_count"] = sum(r["offscreen_20_to_28"] for r in group)
        metrics["origin_pass_count"] = sum(r["returned_to_origin"] for r in group)
        means[name] = metrics
    base = means["A_baseline"]
    for m in means.values():
        m["speedup_pct_vs_A"] = 100 * (1 - m["mean_total_sec"] / base["mean_total_sec"])
        m["openclip_drop_vs_A"] = base["mean_openclip_sim"] - m["mean_openclip_sim"]
        m["revisit_psnr_drop_vs_A"] = base["mean_revisit_psnr"] - m["mean_revisit_psnr"]
    return means


def save_sheet(frames, rows):
    w, h, gap = 384, 256, 10
    top, row_h = 76, 338
    sheet = Image.new("RGB", (4 * (w + gap) + gap, top + 4 * row_h), "#18202a")
    draw = ImageDraw.Draw(sheet)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    label = ImageFont.truetype("DejaVuSans.ttf", 17)
    small = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    draw.text((gap, 6), "Phase 2 edit budgets   /   initial displayed frames   /   seed 42",
              font=heading, fill="white")
    for col, (name, (steps, candidates)) in enumerate(CONFIGS.items()):
        draw.text((gap + col * (w + gap), 46), f"{name}   ({steps}, {candidates})",
                  font=heading, fill="#b0d4ed")
    for i, (arch, prompt) in enumerate(CASES):
        y = top + i * row_h
        obj = "pumpkin house" if prompt == PUMPKIN else "stone fortress"
        draw.text((gap, y), f"{arch}  /  {obj}", font=label, fill="white")
        for col, name in enumerate(CONFIGS):
            key = (arch, prompt, name)
            x = gap + col * (w + gap)
            frame = frames[key]
            assert frame.shape == (h, w, 3)
            sheet.paste(Image.fromarray(frame), (x, y + 25))
            r = rows[key]
            draw.text((x, y + 285), f"{r['total_sec']:.2f} s   CLIP {r['openclip_sim']:.3f}   "
                      f"H/V {r['ortho_hv_ratio']:.3f}", font=small, fill="white")
            draw.text((x, y + 306), f"revPSNR {r['revisit_psnr']:.2f} dB   "
                      f"bMAE {r['border_harmony_mae']:.2f}", font=small, fill="#d2dae2")
    sheet.save(OUT / "qa_w5_edit_speed_ablation.png", optimize=True)


@torch.no_grad()
def main():
    server_check = subprocess.run(["pgrep", "-af", "[u]i/server.py"], capture_output=True, text=True)
    if server_check.returncode != 1:
        raise RuntimeError(f"UI server check requires no matches: {server_check.stdout}{server_check.stderr}")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    assert engine.stage1_mode == "ncc_no_odom" and engine.num_steps == 3
    engine.warmup()
    opts = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **opts).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)
    # Cover both UNet batch shapes and execute both crop evaluators before any timed case.
    for steps, candidates in (CONFIGS["A_baseline"], CONFIGS["D_14step_k1"]):
        engine.reset(seed=SEED)
        switch(engine, "chinese_imperial")
        torch.cuda.synchronize()
        warm = engine.edit_object(PUMPKIN, seed=SEED, override_box_px=SHOP,
                                  num_steps=steps, num_candidates=candidates)
        torch.cuda.synchronize()
        assert engine.editor._lora_attached and "sam" in warm["loc_method"]
        score_crop(clip, processor, engine.editor, warm, PUMPKIN)
    print("Warmup complete for both candidate counts and both crop evaluators.", flush=True)

    rows, frames = {}, {}
    for i, (arch, prompt) in enumerate(CASES):
        # Rotate the order so each configuration occupies every timing position once.
        order = list(CONFIGS)
        for name in order[i:] + order[:i]:
            steps, candidates = CONFIGS[name]
            engine.reset(seed=SEED)
            before = switch(engine, arch)
            edited, mask, seconds = timed_edit(engine, prompt, steps, candidates)
            box = tuple(map(int, edited["box_px"]))
            initial = edited["frame"]
            path, _, revisit = walk(engine)
            scores = score_crop(clip, processor, engine.editor, edited, prompt)
            row = dict(arch=arch, active_arch=edited["active_arch"], edit=prompt,
                       target_desc=edited["target_desc"], config=name, num_steps=steps,
                       num_candidates=candidates, box_px=box, localization=edited["loc_method"],
                       sam_foreground_pixels=int(mask.sum()), total_sec=seconds, **scores,
                       revisit_psnr=psnr(initial, revisit, box),
                       border_harmony_mae=border_mae(before, initial, box, mask),
                       offscreen_20_to_28=path["offscreen_20_to_28"],
                       returned_to_origin=path["returned_to_origin"],
                       pinned_cells_revisit=path["pinned_cells_revisit"],
                       offscreen_steps=path["offscreen_steps"])
            key = arch, prompt, name
            rows[key], frames[key] = row, initial
            print(f"{arch} / {prompt} / {name}: {seconds:.2f} s, CLIP {scores['openclip_sim']:.4f}, "
                  f"revisit {row['revisit_psnr']:.2f} dB", flush=True)

    means = config_means(rows.values())
    report = dict(track="w5_track3_edit_speed", seed=SEED, shop=SHOP, actions=ACTIONS,
                  stage1_mode=engine.stage1_mode, world_num_steps=engine.num_steps,
                  compile_fast_path=True, gpu=torch.cuda.get_device_name(engine.device),
                  timing="CUDA-synchronized wall time around engine.edit_object only. Both batch sizes prewarmed.",
                  speedup_pct_vs_A="Percent reduction in mean wall time relative to A.",
                  crop="Initial displayed edited frame cropped to the edit result box_px, right/bottom exclusive.",
                  openclip_model=CLIP_ID, openclip_revision=CLIP_REV,
                  openclip_sim="ViT-B/32 (OpenAI weights, Transformers CLIPModel), cosine against parsed target_desc.",
                  openclip_sim_full_prompt="Same crop and encoder, cosine against the full edit command.",
                  clip_clarity="CLIPSeg CLIP scorer on displayed crop, mean positive minus 0.65 times mean negative cosine.",
                  border_harmony_mae="RGB MAE vs pre-edit arch frame on non-SAM pixels inside box_px, 0-255 scale.",
                  cases=list(rows.values()), config_means=means)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "edit_speed_ablation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_sheet(frames, rows)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
