"""Room generation sweep for src/interiors.py: sketch with / without furniture blocks x img2img strength, per kind.

  python scripts/room_sweep.py --out outputs/interiors/sweep
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline
from peft import PeftModel
from PIL import Image

from src.interiors import KINDS, NEGATIVE, PREFIX, SUFFIX, layout_sketch
from src.object_editor import _set_peft_lora_scale
from src.paths import pretrained_snapshot, project_path

CONFIGS = [("blocks", 0.88), ("blocks", 0.94), ("plain", 0.94), ("plain", 1.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=project_path("outputs/interiors/sweep"))
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(pretrained_snapshot("sdxl"), torch_dtype=torch.float16,
                                                            variant="fp16").to("cuda")
    pipe.vae.to(torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, project_path("checkpoints/sdxl_ortho_lora"), adapter_name="txm_ortho")
    pipe.unet.to(device="cuda", dtype=torch.float16)
    _set_peft_lora_scale(pipe.unet, 0.58)
    rows = []
    for kind in KINDS:
        row = []
        for sk, strength in CONFIGS:
            rng = np.random.default_rng(a.seed)
            sketch = layout_sketch(kind, rng)
            if sk == "plain":
                floor = np.array(KINDS[kind][1], np.uint8)
                wall_h, side = int(768 * 0.19), int(1152 * 0.035)
                body = sketch[wall_h:-side, side:-side]
                body[:] = floor
                for y in range(0, body.shape[0], 24):
                    body[y:y + 2] = np.clip(floor.astype(int) - 26, 0, 255)
            out = pipe(prompt=PREFIX + KINDS[kind][0] + SUFFIX, negative_prompt=NEGATIVE, image=Image.fromarray(sketch),
                       strength=strength, num_inference_steps=24, guidance_scale=7.5,
                       generator=torch.Generator(device="cuda").manual_seed(a.seed)).images[0]
            img = cv2.resize(np.asarray(out), (384, 256), interpolation=cv2.INTER_AREA)
            img = cv2.resize(img, (768, 512), interpolation=cv2.INTER_NEAREST)
            cv2.putText(img, f"{kind} {sk} {strength}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            row.append(img)
            print(kind, sk, strength, flush=True)
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, "room_sweep.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("done", flush=True)


if __name__ == "__main__":
    main()
