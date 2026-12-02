"""Train our own SD2 Pixel-Art Style LoRA for Phase 2 Natural Language Object Editing.

Strict CreativeGen Rule Compliance:
- Base model: ONLY `Manojb/stable-diffusion-2-base`.
- Training data: ONLY free, properly licensed Tuxemon CC BY-SA 4.0 overworld graphics
  (Paper Town scenes + official Tuxemon tileset crops with descriptive captions).
- Trained from scratch by our team using PEFT LoRA (rank 16, ~25 MB checkpoint).
- Trains in ~6-8 minutes on A100-20C.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from src.paths import project_path, pretrained_snapshot


def build_pixelart_training_pairs(assets_dir: str, papertown_frames_path: str) -> List[Tuple[np.ndarray, str]]:
    """Build ~300 diverse 512x512 nearest-neighbor pixel-art (image, caption) pairs from Tuxemon assets."""
    pairs: List[Tuple[np.ndarray, str]] = []
    trigger = "txm_pixelart"

    # 1) Paper Town clean gameplay crops (upscaled to 512x512 with nearest-neighbor -> exact 2x/4x crisp pixels!)
    if os.path.exists(papertown_frames_path):
        frames = np.load(papertown_frames_path)["frames"]
        # First 96*15 = 1440 frames are clean Paper Town
        clean_frames = frames[:1440]
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(clean_frames), size=min(120, len(clean_frames)), replace=False)
        for idx in chosen:
            fr = clean_frames[idx]  # (256, 384, 3)
            # Random 256x256 square crop -> nearest-neighbor upscale to 512x512
            x0 = int(rng.integers(0, fr.shape[1] - 256 + 1))
            crop = fr[:, x0 : x0 + 256]
            img512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
            pairs.append(
                (
                    img512,
                    f"{trigger}, top-down 2d rpg pixel art village scene with houses, roads, grass, trees, and fences, crisp pixels, dark outlines",
                )
            )

    # 2) Diverse tileset regions (buildings, nature, water, city/country, set pieces) for strong object diversity
    ts_captions = {
        "core_buildings.png": "buildings, medieval houses, roofs, brick walls, windows, and doors",
        "core_outdoor.png": "outdoor village ground, paths, wooden fences, stones, and structures",
        "core_outdoor_nature.png": "trees, forest plants, rocks, flowers, and natural foliage",
        "core_outdoor_water.png": "water pond, shoreline, waves, and lakeside rocks",
        "core_city_and_country.png": "town roads, bridges, stone structures, and architectural tiles",
        "core_set pieces.png": "village props, signs, statues, stalls, and decorative objects",
    }
    ts_dir = os.path.join(assets_dir, "tilesets")
    for fn, desc in ts_captions.items():
        path = os.path.join(ts_dir, fn)
        if not os.path.exists(path):
            continue
        rgba = np.array(Image.open(path).convert("RGBA"))
        # Composite over Tuxemon grass green background so transparent tile backgrounds look natural
        bg = np.zeros_like(rgba[..., :3])
        bg[..., 0], bg[..., 1], bg[..., 2] = 74, 168, 118
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = (rgba[..., :3].astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
        H, W, _ = rgb.shape
        for sz in (96, 128):
            step = sz // 2
            for y in range(0, H - sz + 1, step):
                for x in range(0, W - sz + 1, step):
                    if (rgba[y : y + sz, x : x + sz, 3] > 127).mean() < 0.30:
                        continue
                    crop = rgb[y : y + sz, x : x + sz]
                    img512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
                    pairs.append(
                        (
                            img512,
                            f"{trigger}, top-down 2d rpg pixel art {desc}, retro 16-bit game tile sprite, crisp pixel grid, dark pixel outlines",
                        )
                    )

    print(f"Prepared {len(pairs)} pixel-art training pairs for SD2 LoRA.")
    return pairs


def main() -> None:
    t0 = time.perf_counter()
    assets_dir = project_path('data/tuxemon_assets')
    frames_path = project_path('data/papertown_dataset/vae_finetune_frames.npz')
    out_dir = project_path('checkpoints/pixelart_lora')
    os.makedirs(out_dir, exist_ok=True)

    pairs = build_pixelart_training_pairs(assets_dir, frames_path)
    snap = pretrained_snapshot("sd2")
    device = torch.device("cuda")

    tokenizer = CLIPTokenizer.from_pretrained(snap, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(snap, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(snap, subfolder="unet", torch_dtype=torch.bfloat16).to(device)
    scheduler = DDPMScheduler.from_pretrained(snap, subfolder="scheduler")
    sf = float(vae.config.scaling_factor)

    # Pre-encode latents and unique text embeddings to maximize GPU throughput
    print("Pre-encoding pixel-art LoRA dataset latents & captions...")
    unique_caps = sorted({c for _, c in pairs})
    cap_to_idx = {c: i for i, c in enumerate(unique_caps)}
    with torch.no_grad():
        toks = tokenizer(unique_caps, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").to(device)
        text_embs = text_encoder(toks.input_ids)[0].to(dtype=torch.bfloat16).cpu()  # (U, 77, 1024)

        lat_list = []
        cap_idx_list = []
        bs_enc = 16
        for i in range(0, len(pairs), bs_enc):
            batch_imgs = np.stack([p[0] for p in pairs[i : i + bs_enc]], axis=0)
            x = torch.from_numpy(batch_imgs).permute(0, 3, 1, 2).to(device, dtype=torch.bfloat16) / 127.5 - 1.0
            lat = vae.encode(x).latent_dist.mode() * sf
            lat_list.append(lat.cpu())
            cap_idx_list.extend([cap_to_idx[p[1]] for p in pairs[i : i + bs_enc]])
        all_lats = torch.cat(lat_list, dim=0)  # (N, 4, 64, 64)
        all_cap_idx = np.array(cap_idx_list, dtype=np.int64)

    del vae, text_encoder
    torch.cuda.empty_cache()

    # Attach PEFT LoRA (rank 16 on attention projections)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.print_trainable_parameters()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=1.5e-4, weight_decay=1e-2)
    total_steps = int(os.environ.get("LORA_STEPS", "800"))
    batch_size = 8
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    rng = np.random.default_rng(42)
    unet.train()
    running_loss = 0.0

    for step in range(1, total_steps + 1):
        idx = rng.integers(0, len(all_lats), size=batch_size)
        z0 = all_lats[idx].to(device, dtype=torch.bfloat16)
        # Random horizontal flip for extra diversity
        if rng.random() < 0.5:
            z0 = torch.flip(z0, dims=[-1])
        emb = text_embs[all_cap_idx[idx]].to(device, dtype=torch.bfloat16)

        noise = torch.randn_like(z0)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
        noisy_z = scheduler.add_noise(z0, noise, timesteps)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(noisy_z, timesteps, encoder_hidden_states=emb).sample
            target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(z0, noise, timesteps)
            loss = F.mse_loss(pred.float(), target.float())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        lr_sched.step()
        running_loss += loss.item()

        if step % 100 == 0 or step == total_steps:
            avg = running_loss / 100.0
            running_loss = 0.0
            print(f"LoRA Step {step:4d}/{total_steps} | loss={avg:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    unet.save_pretrained(out_dir)
    info = {
        "base_model": "Manojb/stable-diffusion-2-base",
        "rank": 16,
        "steps": total_steps,
        "num_pairs": len(pairs),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("PIXEL-ART LORA TRAINING COMPLETE:", json.dumps(info))


if __name__ == "__main__":
    main()
