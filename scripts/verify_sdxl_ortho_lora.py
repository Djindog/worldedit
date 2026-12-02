"""Visual A/B verification of our team-trained SDXL Orthogonal Pixel-Art LoRA.

Compares Base SDXL vs step_300 (scale=0.75) vs step_600 (scale=0.65 & 0.85) on 4 canonical
Phase 2 edit concepts (futuristic laboratory, medieval stone fortress, red sports car, orange pumpkin)
to verify strict 0-degree flat orthogonal Tuxemon perspective and crystal-clear object identity.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from PIL import Image, ImageDraw

from src.paths import project_path, pretrained_snapshot


def set_lora_scale(unet: torch.nn.Module, scale: float) -> None:
    for m in unet.modules():
        if isinstance(m, LoraLayer):
            for adapter_name in m.active_adapters:
                m.scaling[adapter_name] = (m.lora_alpha[adapter_name] / m.r[adapter_name]) * scale


def main() -> None:
    os.makedirs(project_path('outputs/verify_lora'), exist_ok=True)
    snapshot = pretrained_snapshot("sdxl")
    snap = snapshot

    pipe = StableDiffusionXLPipeline.from_pretrained(snap, torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.vae.to(torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    lora_600 = project_path('checkpoints/sdxl_ortho_lora')
    lora_300 = project_path('checkpoints/sdxl_ortho_lora/step_300')

    prompts = [
        ("lab", "txm_ortho_rpg, strictly flat front-facing orthogonal 2d GBA RPG pixel art of a single futuristic white and cyan science laboratory building with glass dome and sliding door on green village grass, straight horizontal roof, straight vertical front wall, zero isometric tilt, crisp dark pixel outlines"),
        ("fortress", "txm_ortho_rpg, strictly flat front-facing orthogonal 2d GBA RPG pixel art of a single medieval gray stone fortress with battlements, red banners, and wooden gate on green village grass, straight horizontal wall, straight vertical towers, zero isometric tilt, crisp dark pixel outlines"),
        ("car", "txm_ortho_rpg, strictly flat front-facing orthogonal 2d GBA RPG pixel art of a single bright red sports car parked horizontally on a village dirt road next to green grass, bold unmistakable silhouette, zero isometric tilt, crisp dark pixel outlines"),
        ("pumpkin", "txm_ortho_rpg, strictly flat front-facing orthogonal 2d GBA RPG pixel art of a single bright orange pumpkin with a green stem sitting on green village grass, bold unmistakable silhouette, zero isometric tilt, crisp dark pixel outlines"),
    ]
    neg = (
        "isometric, diagonal angle, 3/4 tilted building, rotated perspective, vanishing point, "
        "3d render, photorealistic, blurry, muddy, sprite sheet, tileset, grid, multiple copies, text, watermark"
    )

    # Load step_600 & step_300 adapters onto the same UNet cleanly
    pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_600, adapter_name="step600")
    if os.path.exists(lora_300):
        pipe.unet.load_adapter(lora_300, adapter_name="step300")
    pipe.unet.to(device="cuda", dtype=torch.float16)

    def gen_img(prompt: str, seed: int) -> Image.Image:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        lat = pipe(
            prompt=prompt,
            negative_prompt=neg,
            num_inference_steps=28,
            guidance_scale=9.5,
            generator=gen,
            output_type="latent",
        ).images
        with torch.no_grad():
            rec = pipe.vae.decode((lat / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
        arr = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    configs = [
        ("Base SDXL (No LoRA)", None, 0.0),
        ("Ortho LoRA s300 (0.75)", "step300", 0.75),
        ("Ortho LoRA s600 (0.65)", "step600", 0.65),
        ("Ortho LoRA s600 (0.85)", "step600", 0.85),
    ]

    cell = 256
    pad = 8
    header_h = 28
    W_grid = len(configs) * (cell + pad) + pad
    H_grid = header_h + len(prompts) * (cell + pad) + pad
    canvas = Image.new("RGB", (W_grid, H_grid), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)

    for ci, (label, adapter, scale) in enumerate(configs):
        x = pad + ci * (cell + pad)
        draw.text((x + 6, 7), label, fill=(240, 240, 245))
        for ri, (tag, prompt) in enumerate(prompts):
            if adapter is None:
                with pipe.unet.disable_adapter():
                    im = gen_img(prompt, 42 + ri)
            else:
                pipe.unet.set_adapter(adapter)
                set_lora_scale(pipe.unet, scale)
                im = gen_img(prompt, 42 + ri)

            im_small = im.resize((cell, cell), Image.Resampling.LANCZOS)
            y = header_h + pad + ri * (cell + pad)
            canvas.paste(im_small, (x, y))
            print(f"Generated {label} | {tag}", flush=True)

    out_path = project_path('outputs/verify_lora/lora_comparison_grid.png')
    canvas.save(out_path)
    print(f"Saved visual LoRA comparison grid to {out_path}")


if __name__ == "__main__":
    main()
