"""Measure v3.1 live walks starting from Gaussian noise with canonical memory."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_phase_a_live_rollout import ACTIONS, TIMES, aligned_mae
from scripts.eval_strategy_c_town_center import grid
from scripts.eval_v3_1_switch_cfg import CLIP_ID, CLIP_REV, edge_cos
from scripts.train_strategy_c_translator import UNSEEN
from src.world_engine import STRATEGY_C_PROMPTS, WorldEditEngine

OUT = ROOT / "outputs/strategy_c_v3_1"
THEMES = ("original", "edo_sakura", "winter_alpine", "atlantis_coral",
          "unseen_comp_snowy_edo", "unseen_comp_underwater_roman", "unseen_comp_medieval_lava")


def rollout(engine, theme, prompt):
    start = engine.reset(seed=42)
    assert start["stage1_mode"] == "canon_mem"
    # Measure each translated architecture with a cold text embedding cache.
    engine._seq_cache.pop(prompt, None)
    torch.cuda.synchronize()
    before = perf_counter()
    first = engine.set_world_architecture(theme if theme in STRATEGY_C_PROMPTS else prompt, seed=42)
    torch.cuda.synchronize()
    switch_ms = (perf_counter() - before) * 1000
    assert first["active_arch"] == (theme if theme in STRATEGY_C_PROMPTS else prompt)
    frames = [first["frame"]]
    poses = [(engine.memory.cam_x, engine.memory.cam_y)]
    first_at = {poses[0]: frames[0]}
    revisit, edges = [], []
    stopped = 0
    seconds = 0
    for t, action in enumerate(ACTIONS, 1):
        before = perf_counter()
        step = engine.step(action, return_canon=False)
        torch.cuda.synchronize()
        seconds += perf_counter() - before
        frame = step["frame"]
        assert frame.shape == (256, 384, 3) and frame.std() > 1
        pose = step["cam_pos"]
        if pose != poses[-1] and pose in first_at:
            revisit.append(aligned_mae(first_at[pose], frame, 0, 0) / 255)
        poses.append(pose)
        first_at.setdefault(pose, frame)
        canon = frame if theme == "original" else engine._decode_canonical(engine.hist[0])
        edges.append(edge_cos(frame, canon))
        stopped += int(not step["moved"])
        if t in TIMES:
            frames.append(frame)
    return dict(fps=len(ACTIONS)/seconds, switch_ms=switch_ms, camera_xy=poses, stopped_steps=stopped,
                edge_cos=float(np.mean(edges)), revisits=len(revisit),
                revisit_mae=float(np.mean(revisit)) if revisit else None), frames


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="canon_mem")
    engine.warmup()
    runs, rows, prompts = {}, [], {}
    for theme in THEMES:
        prompt = (STRATEGY_C_PROMPTS[theme] if theme in STRATEGY_C_PROMPTS
                  else UNSEEN[theme if theme.startswith("unseen_") else "unseen_" + theme])
        prompts[theme] = prompt
        runs[theme], frames = rollout(engine, theme, prompt)
        rows.append((theme, frames))
        print(theme, runs[theme]["fps"], flush=True)
    grid(OUT / "qa_final_live_60step.png", rows, [f"t = {t}" for t in TIMES])
    options = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **options).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **options)
    for theme, frames in rows:
        batch = processor(text=[prompts[theme]], images=frames[1:], return_tensors="pt", padding=True)
        runs[theme]["clip_cos"] = (clip(**batch).logits_per_image / clip.logit_scale.exp()).mean().item()
    data = dict(seed=42, stage1_mode=engine.stage1_mode, actions=ACTIONS, prompts=prompts,
                protocol="Host-visible step FPS excludes QA. Revisit MAE compares normalized RGB with the first "
                         "view at each re-entered pose. Edge cosine compares Sobel magnitudes with canonical RGB. "
                         "CLIP ViT-B/32 prompt cosine averages t=15,30,45,60.", runs=runs)
    (OUT / "live_60step_metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
