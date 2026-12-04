"""Measure 120-step live Strategy C trajectories from seed-42 Gaussian starts."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_strategy_c_town_center import grid
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV, edge_cos
from scripts.train_strategy_c_translator import UNSEEN
from src.world_engine import STRATEGY_C_PROMPTS, WorldEditEngine

OUT = ROOT / "outputs/wave2"
ACTIONS = [4]*24 + [1]*20 + [3]*26 + [2]*20 + [4]*16 + [1]*8 + [2]*6
TIMES = (0, 30, 60, 90, 120)
THEMES = ("original", "edo_sakura", "winter_alpine", "egypt_pyramid",
          "unseen_comp_cyber_sakura", "unseen_comp_medieval_lava", "unseen_comp_snowy_edo")


def rollout(engine, theme, prompt):
    start = engine.reset(seed=42)
    assert start["stage1_mode"] == "ncc_no_odom" and not hasattr(engine, "odometry")
    engine._seq_cache.pop(prompt, None)
    torch.cuda.synchronize()
    before = perf_counter()
    key = theme if theme in STRATEGY_C_PROMPTS else prompt
    first = engine.set_world_architecture(key, seed=42)
    torch.cuda.synchronize()
    switch_ms = 1000*(perf_counter() - before)
    assert first["active_arch"] == key
    previous = first["frame"]
    frames = [previous]
    poses = [start["cam_pos"]]
    edges, errors = [], []
    seconds = 0.0
    stopped = 0
    for t, action in enumerate(ACTIONS, 1):
        before = perf_counter()
        step = engine.step(action, return_canon=False)
        torch.cuda.synchronize()
        seconds += perf_counter() - before
        frame = step["frame"]
        assert frame.shape == (256, 384, 3) and frame.dtype == np.uint8 and frame.std() > 1
        errors.append(np.abs(np.subtract(frame, previous, dtype=np.float32)).mean())
        canonical = frame if theme == "original" else engine._decode_canonical(engine.hist[0])
        edges.append(edge_cos(frame, canonical))
        poses.append(step["cam_pos"])
        stopped += int(not step["moved"])
        previous = frame
        if t in TIMES:
            frames.append(frame)
    return dict(fps=len(ACTIONS)/seconds, switch_ms=switch_ms, camera_xy=poses,
                unique_camera_positions=len(set(poses)), stopped_steps=stopped,
                adjacent_frame_mae=float(np.mean(errors)), edge_cos=float(np.mean(edges))), frames


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    engine = WorldEditEngine(use_strategy_c=True)
    if args.tag in ("w3", "w4"):
        assert engine._unseen_walk == (True, 2, 1.8)
    engine.warmup()
    rows, runs, prompts = [], {}, {}
    for theme in THEMES:
        prompt = (STRATEGY_C_PROMPTS[theme] if theme in STRATEGY_C_PROMPTS else
                  UNSEEN[theme if theme.startswith("unseen_") else "unseen_" + theme])
        prompts[theme] = prompt
        runs[theme], frames = rollout(engine, theme, prompt)
        rows.append((theme, frames))
        print(theme, runs[theme]["fps"], flush=True)
    options = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **options).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **options)
    for theme, frames in rows:
        batch = processor(text=[prompts[theme]], images=frames[1:], return_tensors="pt", padding=True)
        runs[theme]["clip_cos"] = (clip(**batch).logits_per_image / clip.logit_scale.exp()).mean().item()
    data = dict(seed=42, stage1_mode=engine.stage1_mode, has_odometry=hasattr(engine, "odometry"),
                actions=ACTIONS, prompts=prompts, clip_model=CLIP_ID, clip_revision=CLIP_REV,
                protocol="Host-visible step FPS excludes QA. Poses include t=0. Stops count NCC player "
                         "stationarity. Unwarped adjacent RGB MAE (0-255) and canonical Sobel cosine "
                         "average all 120 steps. CLIP prompt cosine averages t=30,60,90,120.",
                runs=runs)
    grid(out/f"qa_{args.tag or 'w2'}_120step_stress.png", rows, [f"t = {t}" for t in TIMES])
    suffix = f"_{args.tag}" if args.tag else ""
    metrics_path = out / f"stress_120step{suffix}_metrics.json"
    metrics_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
