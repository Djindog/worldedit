"""Live Gaussian-start robustness audit and shared Wave 3 live scoring."""
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from scripts.eval_phase_a_live_rollout import ACTIONS, aligned_mae
from scripts.eval_strategy_c_town_center import grid
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV, edge_cos
from scripts.train_strategy_c_translator import UNSEEN
from src.world_engine import STRATEGY_C_PROMPTS, WorldEditEngine

OUT = ROOT / "outputs/wave3"
SEEDS = (0, 7, 42, 99, 123)
THEMES = ("original", "edo_sakura", "winter_alpine", "medieval_lava")
CLIP_TIMES = (15, 30, 45, 60)
PROTOCOL = ("Warm synchronized display-step FPS excludes scoring. Edge cosine compares display "
            "and canonical Sobel magnitudes at t=1..60. CLIP ViT-B/32 averages prompt cosine "
            "at t=15,30,45,60. Revisit MAE uses RGB [0,1] against first view upon re-entry. "
            "Switch ms includes uncached prompt encoding and display after original reset.")


def prompt_for(theme):
    if theme in STRATEGY_C_PROMPTS:
        return STRATEGY_C_PROMPTS[theme]
    if theme == "medieval_lava":
        return UNSEEN["unseen_comp_medieval_lava"]
    return UNSEEN[theme if theme.startswith("unseen_") else "unseen_" + theme]


def clip_scorer():
    opts = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **opts).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)

    @torch.no_grad()
    def score(prompt, frames):
        batch = processor(text=[prompt], images=[frames[t] for t in CLIP_TIMES],
                          return_tensors="pt", padding=True)
        return (clip(**batch).logits_per_image / clip.logit_scale.exp()).mean().item()
    return score


@torch.no_grad()
def walk(engine, seed, theme, score, times):
    start = engine.reset(seed=seed)
    assert start["stage1_mode"] == "ncc_no_odom" and not hasattr(engine, "odometry")
    prompt = prompt_for(theme)
    key = theme if theme in STRATEGY_C_PROMPTS else prompt
    engine._seq_cache.pop(prompt, None)
    torch.cuda.synchronize()
    before = perf_counter()
    first = engine.set_world_architecture(key, seed=seed)
    torch.cuda.synchronize()
    switch_ms = 1000 * (perf_counter() - before)
    assert first["active_arch"] == key
    frames = {0: first["frame"]}
    poses = [start["cam_pos"]]
    first_at = {poses[0]: frames[0]}
    revisit, edges = [], []
    seconds, stopped = 0., 0
    for t, action in enumerate(ACTIONS, 1):
        before = perf_counter()
        step = engine.step(action)
        torch.cuda.synchronize()
        seconds += perf_counter() - before
        frame, pose = step["frame"], step["cam_pos"]
        canon = frame if theme == "original" else engine._decode_canonical(engine.hist[0])
        edges.append(edge_cos(frame, canon))
        if pose != poses[-1] and pose in first_at:
            revisit.append(aligned_mae(first_at[pose], frame, 0, 0) / 255)
        first_at.setdefault(pose, frame)
        poses.append(pose)
        stopped += int(not step["moved"])
        if t in times or t in CLIP_TIMES:
            frames[t] = frame
    row = dict(fps=len(ACTIONS)/seconds, switch_ms=switch_ms, camera_xy=poses,
               unique_poses=len(first_at), stationary_steps=stopped,
               t0_rgb_std=float(frames[0].std()), edge_cos=float(np.mean(edges)),
               clip_cos=score(prompt, frames), revisits=len(revisit),
               revisit_mae=float(np.mean(revisit)) if revisit else None)
    print(seed, theme, row["unique_poses"], row["fps"], flush=True)
    return row, frames


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    engine = WorldEditEngine(use_strategy_c=True)
    engine.warmup()
    score = clip_scorer()
    runs, rows, start_rows = {}, [], []
    times = (0, 20, 40, 60)
    for seed in SEEDS:
        runs[seed] = {}
        starts = []
        for theme in THEMES:
            row, frames = walk(engine, seed, theme, score, times)
            runs[seed][theme] = row
            if theme != "edo_sakura":
                rows.append((f"Seed {seed} / {theme}", [frames[t] for t in times]))
            # Include every start in the visual inspection, including Edo.
            starts.append(frames[0])
        start_rows.append((f"Seed {seed}", starts))
    grid(OUT/"qa_w3_multiseed.png", rows, [f"t = {t}" for t in times])
    grid(OUT/"qa_w3_starts.png", start_rows, THEMES)
    all_walk = all(row["unique_poses"] >= 10 for themes in runs.values() for row in themes.values())
    report = dict(seeds=SEEDS, actions=ACTIONS, prompts={k: prompt_for(k) for k in THEMES},
                  protocol=PROTOCOL, clip_model=CLIP_ID, clip_revision=CLIP_REV,
                  stage1_mode=engine.stage1_mode, has_odometry=hasattr(engine, "odometry"),
                  runs=runs, all_unique_poses_at_least_10=all_walk)
    (OUT/"multiseed_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
