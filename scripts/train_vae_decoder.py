"""GameNGen-style SD2 VAE Decoder fine-tuning for crisp 2D pixel-art reconstruction.

Keeps SD2 VAE encoder 100% FROZEN so the latent space remains identical to Manojb/stable-diffusion-2-base
(preserving full compatibility with Phase 2/3 pretrained SD2 priors).
Fine-tunes ONLY the VAE decoder on Paper Town + augmented pixel-art frames (~2-3 min on A100-20C).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image

from src.paths import project_path, pretrained_snapshot


def main() -> None:
    t0 = time.perf_counter()
    data_dir = project_path('data/papertown_dataset')
    ckpt_dir = project_path('checkpoints/vae_decoder_pixelart')
    out_dir = project_path('outputs/vae_finetune')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    frames = np.load(os.path.join(data_dir, "vae_finetune_frames.npz"))["frames"]  # (N, 256, 384, 3)
    print(f"Loaded {len(frames)} RGB frames for VAE decoder fine-tuning: {frames.shape}")

    # Hold out last 100 frames for validation
    train_frames = frames[:-100]
    val_frames = frames[-100:]

    snap = pretrained_snapshot("sd2")
    device = torch.device("cuda")
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae").to(device)

    # Freeze encoder & quant_conv; train ONLY post_quant_conv + decoder
    for p in vae.parameters():
        p.requires_grad = False
    for p in vae.post_quant_conv.parameters():
        p.requires_grad = True
    for p in vae.decoder.parameters():
        p.requires_grad = True

    # Pre-encode all frames once with frozen encoder in fp16 (fast + saves compute during training!)
    print("Pre-encoding train & val frames with frozen SD2 VAE encoder...")
    vae.eval()
    def encode_all(arr: np.ndarray, bs: int = 32) -> torch.Tensor:
        lats = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(arr), bs):
                x = torch.from_numpy(arr[i : i + bs]).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1.0
                lat = vae.encode(x).latent_dist.mode()
                lats.append(lat.half().cpu())
        return torch.cat(lats, dim=0)

    train_lats = encode_all(train_frames)
    val_lats = encode_all(val_frames)
    # Free encoder VRAM during decoder fine-tuning
    vae.encoder.to("cpu")
    vae.quant_conv.to("cpu")
    torch.cuda.empty_cache()

    def eval_psnr() -> Tuple[float, np.ndarray]:
        vae.eval()
        mses = []
        vis_pairs = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(val_frames), 16):
                z = val_lats[i : i + 16].to(device, dtype=torch.bfloat16)
                rec = vae.decode(z).sample.float().clamp(-1, 1)
                gt = torch.from_numpy(val_frames[i : i + 16]).permute(0, 3, 1, 2).to(device).float() / 127.5 - 1.0
                # PSNR in [0, 255]
                rec_255 = (rec + 1.0) * 127.5
                gt_255 = (gt + 1.0) * 127.5
                mse = ((rec_255 - gt_255) ** 2).mean(dim=(1, 2, 3))
                mses.append(mse.cpu().numpy())
                if i == 0:
                    for k in range(min(4, len(rec))):
                        g_np = gt_255[k].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                        r_np = rec_255[k].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                        vis_pairs.append(np.concatenate([g_np, r_np], axis=1))
        mean_mse = float(np.concatenate(mses).mean())
        psnr = float(10.0 * np.log10(255.0 ** 2 / max(mean_mse, 1e-8)))
        grid = np.concatenate(vis_pairs, axis=0)
        return psnr, grid

    from typing import Tuple
    init_psnr, init_grid = eval_psnr()
    print(f"Baseline frozen SD2 VAE Val PSNR: {init_psnr:.2f} dB")
    Image.fromarray(init_grid).save(os.path.join(out_dir, "val_before.png"))

    params = [p for p in vae.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    total_steps = 1200
    batch_size = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    # Edge-preserving pixel-art loss: L1 + L2 + gradient/Sobel sharpness loss
    rng = np.random.default_rng(42)
    vae.decoder.train()
    vae.post_quant_conv.train()

    for step in range(1, total_steps + 1):
        idx = rng.integers(0, len(train_frames), size=batch_size)
        z = train_lats[idx].to(device, dtype=torch.bfloat16)
        # Small latent noise augmentation so decoder handles slight diffusion prediction errors cleanly
        if rng.random() < 0.5:
            z = z + torch.randn_like(z) * 0.03
        gt = torch.from_numpy(train_frames[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.bfloat16) / 127.5 - 1.0

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = vae.decode(z).sample
            loss_l1 = F.l1_loss(rec, gt)
            loss_l2 = F.mse_loss(rec, gt)
            # Crisp pixel-art edge loss (finite differences)
            dx_rec = rec[:, :, :, 1:] - rec[:, :, :, :-1]
            dx_gt = gt[:, :, :, 1:] - gt[:, :, :, :-1]
            dy_rec = rec[:, :, 1:, :] - rec[:, :, :-1, :]
            dy_gt = gt[:, :, 1:, :] - gt[:, :, :-1, :]
            loss_edge = F.l1_loss(dx_rec, dx_gt) + F.l1_loss(dy_rec, dy_gt)
            loss = loss_l1 + 0.5 * loss_l2 + 0.5 * loss_edge

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        if step % 200 == 0 or step == total_steps:
            val_psnr, val_grid = eval_psnr()
            vae.decoder.train()
            vae.post_quant_conv.train()
            elapsed = time.perf_counter() - t0
            print(
                f"Step {step:4d}/{total_steps} | loss={loss.item():.4f} | "
                f"val_PSNR={val_psnr:.2f} dB (delta +{val_psnr-init_psnr:.2f} dB) | {elapsed:.1f}s",
                flush=True,
            )
            if step == total_steps:
                Image.fromarray(val_grid).save(os.path.join(out_dir, "val_after.png"))

    # Save ONLY decoder + post_quant_conv weights (~100 MB in fp16!)
    save_state = {
        "decoder": {k: v.half().cpu() for k, v in vae.decoder.state_dict().items()},
        "post_quant_conv": {k: v.half().cpu() for k, v in vae.post_quant_conv.state_dict().items()},
    }
    torch.save(save_state, os.path.join(ckpt_dir, "decoder_fp16.pt"))
    metrics = {
        "init_val_psnr_db": round(init_psnr, 2),
        "final_val_psnr_db": round(val_psnr, 2),
        "steps": total_steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(ckpt_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("VAE DECODER FINE-TUNING COMPLETE:", json.dumps(metrics))


if __name__ == "__main__":
    main()
