"""Train our team's SDXL Orthogonal Top-Down RPG Pixel-Art Style LoRA (Rank-16, 1024x1024 native).

Strict CreativeGen Rule Compliance:
- Base checkpoint: ONLY `stabilityai/stable-diffusion-xl-base-1.0`.
- Training data: ONLY curated rendered overworld town scenes from 9 official Tuxemon CC BY-SA 4.0 maps
  (ZERO raw sprite-sheet grids, ZERO external generated data!).
- Trained from scratch by our team with PEFT LoRA (rank 16, ~45 MB checkpoint).
- Pre-encodes all 1024x1024 latents (fp32 SDXL VAE) & dual CLIP text embeddings before loading UNet
  so training runs smoothly inside ~10 GB VRAM on A100-20C (~8-10 min for 600 steps).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from src.paths import project_path, pretrained_snapshot


def compute_snr_weights(scheduler: DDPMScheduler, timesteps: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    alphas_cumprod = scheduler.alphas_cumprod.to(timesteps.device)
    sqrt_alphas = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alphas / sqrt_one_minus.clamp(min=1e-6)) ** 2
    return torch.minimum(snr, torch.full_like(snr, gamma)) / snr.clamp(min=1e-6)


def main() -> None:
    t0 = time.perf_counter()
    data_dir = project_path('data/sdxl_ortho_lora_dataset')
    out_dir = project_path('checkpoints/sdxl_ortho_lora')
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(data_dir, "manifest.json")) as f:
        records = json.load(f)
    print(f"Loaded {len(records)} curated multi-town Tuxemon orthogonal RPG scenes.")

    snapshot = pretrained_snapshot("sdxl")
    snap = snapshot
    device = torch.device("cuda")

    # 1) Pre-encode all unique captions with SDXL dual CLIP text encoders
    print("Pre-encoding dual CLIP text embeddings...")
    tok1 = CLIPTokenizer.from_pretrained(snap, subfolder="tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(snap, subfolder="tokenizer_2")
    te1 = CLIPTextModel.from_pretrained(snap, subfolder="text_encoder", torch_dtype=torch.float16, variant="fp16").to(device).eval()
    te2 = CLIPTextModelWithProjection.from_pretrained(snap, subfolder="text_encoder_2", torch_dtype=torch.float16, variant="fp16").to(device).eval()

    unique_caps = [""] + sorted({r["caption"] for r in records})
    cap_to_idx = {c: i for i, c in enumerate(unique_caps)}

    prompt_embs_list = []
    pooled_embs_list = []
    with torch.no_grad():
        for i in range(0, len(unique_caps), 16):
            batch_c = unique_caps[i : i + 16]
            in1 = tok1(batch_c, padding="max_length", max_length=tok1.model_max_length, truncation=True, return_tensors="pt").to(device)
            in2 = tok2(batch_c, padding="max_length", max_length=tok2.model_max_length, truncation=True, return_tensors="pt").to(device)
            out1 = te1(in1.input_ids, output_hidden_states=True)
            out2 = te2(in2.input_ids, output_hidden_states=True)
            # SDXL concatenates penultimate hidden states along last dim (768 + 1280 = 2048)
            h1 = out1.hidden_states[-2]
            h2 = out2.hidden_states[-2]
            pe = torch.cat([h1, h2], dim=-1).to(dtype=torch.bfloat16).cpu()
            pool = out2.text_embeds.to(dtype=torch.bfloat16).cpu()
            prompt_embs_list.append(pe)
            pooled_embs_list.append(pool)

    all_prompt_embs = torch.cat(prompt_embs_list, dim=0)  # (U, 77, 2048)
    all_pooled_embs = torch.cat(pooled_embs_list, dim=0)  # (U, 1280)
    del te1, te2, tok1, tok2
    torch.cuda.empty_cache()

    # 2) Pre-encode all images at SDXL native 1024x1024 (fp32 SDXL VAE -> zero NaNs!)
    print("Pre-encoding 1024x1024 latents with fp32 SDXL VAE...")
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.float16, variant="fp16").to(device, dtype=torch.float32).eval()
    sf = float(vae.config.scaling_factor)

    lat_list = []
    cap_indices = []
    bs_enc = 4
    with torch.no_grad():
        for i in range(0, len(records), bs_enc):
            batch_r = records[i : i + bs_enc]
            imgs = []
            for r in batch_r:
                im = np.array(Image.open(os.path.join(data_dir, r["file"])).convert("RGB"))
                # Exact 2x nearest upscale 512 -> 1024 preserves crisp orthogonal pixel edges!
                im1024 = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_NEAREST)
                imgs.append(im1024)
                cap_indices.append(cap_to_idx[r["caption"]])
            x = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 127.5 - 1.0
            lat = vae.encode(x).latent_dist.mode() * sf
            lat_list.append(lat.to(dtype=torch.bfloat16).cpu())
            if (i + bs_enc) % 100 < bs_enc:
                print(f"  Encoded {min(len(records), i + bs_enc)}/{len(records)} images...", flush=True)

    all_lats = torch.cat(lat_list, dim=0)  # (N, 4, 128, 128) bf16
    all_cap_idx = np.array(cap_indices, dtype=np.int64)
    del vae
    torch.cuda.empty_cache()
    print(f"Pre-encoded {len(all_lats)} latents {tuple(all_lats.shape)} in {time.perf_counter()-t0:.1f}s.")

    # 3) Load SDXL UNet in bf16 + Gradient Checkpointing + Rank-16 PEFT LoRA
    unet = UNet2DConditionModel.from_pretrained(snap, subfolder="unet", torch_dtype=torch.bfloat16, variant="fp16").to(device)
    unet.enable_gradient_checkpointing()
    scheduler = DDPMScheduler.from_pretrained(snap, subfolder="scheduler")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.print_trainable_parameters()

    total_steps = int(os.environ.get("SDXL_LORA_STEPS", "600"))
    batch_size = int(os.environ.get("SDXL_LORA_BS", "4"))
    lr = float(os.environ.get("SDXL_LORA_LR", "1e-4"))

    optimizer = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    warmup = 40
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    add_time_ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=device, dtype=torch.bfloat16).repeat(batch_size, 1)
    rng = np.random.default_rng(42)

    unet.train()
    running_loss = 0.0
    t_train = time.perf_counter()

    for step in range(1, total_steps + 1):
        idx = rng.integers(0, len(all_lats), size=batch_size)
        z0 = all_lats[idx].to(device, dtype=torch.bfloat16)
        if rng.random() < 0.5:
            z0 = torch.flip(z0, dims=[-1])

        c_idx = all_cap_idx[idx].copy()
        # 10% unconditional caption dropout to keep strong CFG adherence
        drop = rng.random(batch_size) < 0.10
        c_idx[drop] = 0

        p_emb = all_prompt_embs[c_idx].to(device, dtype=torch.bfloat16)
        pool_emb = all_pooled_embs[c_idx].to(device, dtype=torch.bfloat16)

        noise = torch.randn_like(z0)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
        noisy_z = scheduler.add_noise(z0, noise, timesteps)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(
                noisy_z,
                timesteps,
                encoder_hidden_states=p_emb,
                added_cond_kwargs={"text_embeds": pool_emb, "time_ids": add_time_ids},
            ).sample
            target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(z0, noise, timesteps)
            mse_per = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3))
            snr_w = compute_snr_weights(scheduler, timesteps, gamma=5.0)
            loss = (mse_per * snr_w).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        lr_sched.step()
        running_loss += loss.item()

        if step % 50 == 0 or step == 1:
            avg = running_loss / (50.0 if step > 1 else 1.0)
            running_loss = 0.0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"SDXL Ortho LoRA Step {step:4d}/{total_steps} | loss={avg:.4f} | lr={lr_sched.get_last_lr()[0]:.2e} | "
                f"peak_vram={vram:.2f}GB | elapsed={time.perf_counter()-t_train:.1f}s",
                flush=True,
            )

        # Save intermediate step-300 checkpoint too so we can compare step 300 vs step 600 visually!
        if step == 300:
            s300_dir = os.path.join(out_dir, "step_300")
            os.makedirs(s300_dir, exist_ok=True)
            unet.save_pretrained(s300_dir)

    unet.save_pretrained(out_dir)
    info = {
        "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "rank": 16,
        "resolution": 1024,
        "steps": total_steps,
        "num_scenes": len(records),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(out_dir, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("SDXL ORTHO PIXEL-ART LORA COMPLETE:", json.dumps(info))


if __name__ == "__main__":
    main()
