"""Paired live-noise switch-CFG sweep for the v3.1 Strategy C translator."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import project_path
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/strategy_c_v3_1"
TRANSLATOR = "checkpoints/pixel_translator_v3_1/translator_best.pt"
DECODER = "checkpoints/vae_decoder_pixelart/decoder_strategy_c_fp16.pt"
CFGS = (1.6, 1.8, 2.0, 2.2, 2.5)
ACTIONS = [4] * 6 + [1] * 4
PROMPTS = {
    "winter_alpine": "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, warm glowing lantern windows, and icy cobblestone paths, 16-bit SNES RPG top-down pixel art",
    "egypt_pyramid": "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, sandy plazas, and sunlit turquoise oasis, 16-bit SNES RPG top-down pixel art",
    "atlantis_coral": "underwater Atlantis coral palace city with pearlescent sea-shell domes, glowing bioluminescent kelp gardens, and sunken marble walkways, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_medieval_lava": "medieval European stone castle fortress surrounded by glowing orange volcanic lava rivers, dark basalt bridges, and ember-lit watchtowers, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_steampunk_crystal": "steampunk copper and brass clockwork library town with glowing amethyst crystal domes, riveted iron walkways, and cobblestone plazas, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_snowy_edo": "snowy winter Edo Japanese town with dark curved tile roofs frosted in white snow, pale icy garden paths, green pine lawns, and pink cherry blossom trees, 16-bit SNES RPG top-down pixel art",
}
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def edge_cos(frame, canon):
    def edges(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        return cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))
    a, b = edges(frame), edges(canon)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def rollout(engine, prompt, cfg):
    engine.reset(seed=42)
    sample_step = engine.translator.sample_step

    def switch(*args, **kwargs):
        assert kwargs["has_prev"] == 0 and kwargs["num_steps"] == 4
        kwargs["cfg_scale"] = cfg
        return sample_step(*args, **kwargs)

    with patch.object(engine.translator, "sample_step", switch):
        first = engine.set_world_architecture(prompt, seed=42)
    assert first["active_arch"] == prompt
    a = first["frame"]
    for t, action in enumerate(ACTIONS, 1):
        result = engine.step(action, return_canon=t == len(ACTIONS))
        if t == 1:
            jump = float(np.abs(a.astype(np.float32) - result["frame"]).mean() / 255)
    b = result["frame"]
    metrics = dict(jump_mae_0_1=jump,
                   saturation_t0=float(cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[:, :, 1].mean() / 255),
                   extreme_pixel_fraction_t0=float(((a <= 5) | (a >= 250)).any(axis=2).mean()),
                   edge_cos_t0=edge_cos(a, first["canon_frame"]),
                   edge_cos_t10=edge_cos(b, result["canon_frame"]))
    return metrics, (a, b)


def save_grid(frames):
    h, w = frames[next(iter(frames))][0].shape[:2]
    left, top, group_gap, row_gap = 242, 82, 14, 8
    pair_width = 2 * w + 4
    canvas = Image.new("RGB", (left + len(CFGS) * (pair_width + group_gap),
                               top + len(PROMPTS) * (h + row_gap)), "#171a20")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 24)
    draw.text((14, 20), "v3.1  /  seed 42", font=font)
    for col, cfg in enumerate(CFGS):
        x = left + col * (pair_width + group_gap)
        draw.text((x + pair_width // 2, 20), f"Switch CFG {cfg:.1f}", anchor="mm", font=font)
        for j, t in enumerate((0, 10)):
            xx = x + j * (w + 4)
            draw.text((xx + w // 2, 58), f"t = {t}", anchor="mm", font=font)
            for row, name in enumerate(PROMPTS):
                y = top + row * (h + row_gap)
                if col == j == 0:
                    label = name.replace("unseen_comp_", "Unseen comp.\n").replace("_", " ")
                    draw.multiline_text((14, y + h // 2 - 20), label, font=font)
                canvas.paste(Image.fromarray(frames[name, cfg][j]), (xx, y))
    canvas.save(OUT / "qa_switch_cfg_sweep.png")


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    for path in (TRANSLATOR, DECODER):
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)

    def eval_path(path):
        if path == "checkpoints/pixel_translator_v3/translator_best.pt":
            return project_path(TRANSLATOR)
        return project_path(path)

    with patch("src.world_engine.project_path", eval_path):
        engine = WorldEditEngine(use_strategy_c=True, stage1_mode="canon_mem")
    engine._unseen_walk = (True, 3, 1.8)
    engine.warmup()
    frames, runs = {}, []
    for cfg in CFGS:
        for name, prompt in PROMPTS.items():
            metrics, frames[name, cfg] = rollout(engine, prompt, cfg)
            runs.append(dict(prompt_id=name, switch_cfg=cfg, **metrics))
            print(f"CFG {cfg:.1f}  {name}  jump={metrics['jump_mae_0_1']:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    save_grid(frames)
    opts = dict(revision=CLIP_REV, local_files_only=True)
    clip = CLIPModel.from_pretrained(CLIP_ID, **opts).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)
    for row in runs:
        name = row["prompt_id"]
        batch = processor(text=[PROMPTS[name]], images=list(frames[name, row["switch_cfg"]]),
                          return_tensors="pt", padding=True)
        scores = clip(**batch).logits_per_image[:, 0] / clip.logit_scale.exp()
        row["clip_cos_t0"], row["clip_cos_t10"] = scores.tolist()
    report = dict(translator=TRANSLATOR, decoder=DECODER, stage1_mode="canon_mem",
                  start="WorldEditEngine.reset(seed=42)", seed=42, switch_steps=4,
                  switch_cfg=CFGS, walk_steps=3, walk_cfg=1.8, actions=ACTIONS, prompts=PROMPTS,
                  clip_model=CLIP_ID, clip_revision=CLIP_REV,
                  definitions=dict(jump_mae_0_1="Unaligned RGB MAE divided by 255",
                                   extreme_pixel_fraction_t0="Fraction with any RGB channel <=5 or >=250",
                                   saturation_t0="Mean HSV saturation divided by 255",
                                   edge_cos="Cosine of grayscale Sobel magnitudes against same-time canonical frame",
                                   clip_cos="Cosine between frame and full prompt embeddings"),
                  runs=runs)
    (OUT / "switch_cfg_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
