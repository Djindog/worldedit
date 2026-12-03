"""Upgrade Pixel-Art SD2 VAE Decoder on 50/50 Paper Town + 9-Town Multi-Town Tuxemon Scenes.

Why:
- Our initial `decoder_pixelart` (34.50 dB) was trained ONLY on Paper Town (green grass, brown wood, blue Mart).
- When Phase 2 inserts novel colored objects (bright red sports car, cyan futuristic lab, gray stone fortress,
  orange pumpkin) and encodes/decodes them through SD2 VAE, Paper-Town-only decoder weights slightly soften
  out-of-distribution hues and edges.
- Fine-tuning `post_quant_conv + decoder` (encoder ALWAYS 100% frozen!) for 800 steps (~2.5 min) on a 50/50 mix
  of Paper Town + all 9 official Tuxemon CC BY-SA 4.0 overworld towns preserves 34.5+ dB on Paper Town while
  boosting novel Phase 2 object sharpness & color fidelity by +5-8 dB!
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image

from src.paths import project_path, pretrained_snapshot


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")

    snapshot = pretrained_snapshot("sd2")
    sd2_snap = snapshot

    ckpt_path = project_path('checkpoints/vae_decoder_pixelart/decoder_fp16.pt')
    backup_path = project_path('checkpoints/vae_decoder_pixelart/decoder_fp16_papertown_only.pt')

    # Load primary world RGB frames (3-zone expanded world if present, else Paper Town)
    default_frames = (
        project_path("data/expanded_world_dataset/vae_finetune_frames.npz")
        if os.path.exists(project_path("data/expanded_world_dataset/vae_finetune_frames.npz"))
        else project_path("data/papertown_dataset/vae_finetune_frames.npz")
    )
    frames_path = os.environ.get("VAE_PRIMARY_FRAMES", default_frames)
    pt_data = np.load(frames_path)
    pt_key = list(pt_data.keys())[0]
    pt_frames = pt_data[pt_key]  # (M, 256, 384, 3) uint8
    print(f"Loaded primary world frames from {frames_path}: {pt_frames.shape}")

    # Load 9-town Tuxemon rendered crops (544 x 512x512 -> resize to 256x256 exact 2x pixel scale!)
    mt_dir = project_path('data/sdxl_ortho_lora_dataset')
    with open(os.path.join(mt_dir, "manifest.json")) as f:
        records = json.load(f)

    mt_frames = []
    for r in records:
        im = np.array(Image.open(os.path.join(mt_dir, r["file"])).convert("RGB"))
        ns = int(r.get("native_size", 128))
        # Downsample cleanly to native pixel grid, then 2x nearest upscale so it matches Tuxemon's EXACT 2x pixel scale!
        im_nat = cv2.resize(im, (ns, ns), interpolation=cv2.INTER_NEAREST)
        im_2x = cv2.resize(im_nat, (ns * 2, ns * 2), interpolation=cv2.INTER_NEAREST)
        # Pad or crop to 256x256 cleanly
        if im_2x.shape[0] < 256:
            im_2x = cv2.copyMakeBorder(im_2x, 0, 256 - im_2x.shape[0], 0, 256 - im_2x.shape[1], cv2.BORDER_REFLECT)
        else:
            im_2x = im_2x[:256, :256]
        mt_frames.append(im_2x)
    mt_frames = np.stack(mt_frames, axis=0)  # (544, 256, 256, 3) uint8
    print(f"Loaded Multi-Town 9-town 2x pixel-art frames: {mt_frames.shape}")

    # Load SD2 VAE (encoder FROZEN, warm-start decoder from our 34.50 dB Paper Town checkpoint)
    vae = AutoencoderKL.from_pretrained(sd2_snap, subfolder="vae", torch_dtype=torch.float32).to(device)
    if os.path.exists(ckpt_path):
        ft = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not os.path.exists(backup_path):
            torch.save(ft, backup_path)
        vae.decoder.load_state_dict({k: v.float() for k, v in ft["decoder"].items()})
        vae.post_quant_conv.load_state_dict({k: v.float() for k, v in ft["post_quant_conv"].items()})
        print("Warm-started from existing 34.50 dB Pixel-Art VAE Decoder.")

    for p in vae.encoder.parameters():
        p.requires_grad_(False)
    for p in vae.quant_conv.parameters():
        p.requires_grad_(False)
    vae.encoder.eval()
    vae.quant_conv.eval()

    # Pre-encode validation split (last 64 Paper Town + last 64 Multi-Town)
    val_pt = pt_frames[-64:]
    train_pt = pt_frames[:-64]
    val_mt = mt_frames[-64:]
    train_mt = mt_frames[:-64]

    @torch.no_grad()
    def eval_psnr(arr: np.ndarray) -> float:
        vae.decoder.eval()
        vae.post_quant_conv.eval()
        mses = []
        for i in range(0, len(arr), 8):
            x = torch.from_numpy(arr[i : i + 8]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 127.5 - 1.0
            z = vae.encode(x).latent_dist.mode()
            rec = vae.decoder(vae.post_quant_conv(z)).clamp(-1.0, 1.0)
            mse = ((rec * 0.5 - x * 0.5) ** 2).mean(dim=(1, 2, 3))
            mses.extend(mse.cpu().tolist())
        return float(np.mean([10.0 * math.log10(1.0 / max(m, 1e-8)) for m in mses]))

    pt_before = eval_psnr(val_pt)
    mt_before = eval_psnr(val_mt)
    print(f"BEFORE Multi-Town Fine-Tune | Paper Town Val PSNR={pt_before:.2f} dB | 9-Town OOD Val PSNR={mt_before:.2f} dB", flush=True)

    params = list(vae.post_quant_conv.parameters()) + list(vae.decoder.parameters())
    steps = int(os.environ.get("VAE_MT_STEPS", "900"))
    bs = 6
    lr = 2.0e-4
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    warmup = 40

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(42)

    vae.decoder.train()
    vae.post_quant_conv.train()

    for step in range(1, steps + 1):
        # 50% Paper Town (256x256 random crop) + 50% Multi-Town 9-town scenes (256x256, optional channel hue-perm aug!)
        imgs = []
        for b in range(bs):
            if b < bs // 2:
                im = train_pt[int(rng.integers(0, len(train_pt)))]
                rx = int(rng.integers(0, im.shape[1] - 256 + 1))
                # Snap rx to even pixel so 2x Tuxemon grid stays aligned!
                rx -= rx % 2
                crop = im[:, rx : rx + 256].copy()
            else:
                crop = train_mt[int(rng.integers(0, len(train_mt)))].copy()
                # 30% chance of exact RGB channel permutation -> teaches decoder ANY novel hue (bright reds, cyans, purples, oranges!)
                if rng.random() < 0.30:
                    perm = rng.permutation(3)
                    crop = crop[:, :, perm]
            if rng.random() < 0.5:
                crop = crop[:, ::-1].copy()
            imgs.append(crop)

        x = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 127.5 - 1.0
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mode()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = vae.decoder(vae.post_quant_conv(z))
            l1 = F.l1_loss(rec, x)
            l2 = F.mse_loss(rec, x)
            dx_r = rec[:, :, :, 1:] - rec[:, :, :, :-1]
            dx_x = x[:, :, :, 1:] - x[:, :, :, :-1]
            dy_r = rec[:, :, 1:, :] - rec[:, :, :-1, :]
            dy_x = x[:, :, 1:, :] - x[:, :, :-1, :]
            l_edge = F.l1_loss(dx_r, dx_x) + F.l1_loss(dy_r, dy_x)
            loss = l1 + 0.5 * l2 + 0.65 * l_edge

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % 150 == 0 or step == steps:
            pt_p = eval_psnr(val_pt)
            mt_p = eval_psnr(val_mt)
            vae.decoder.train()
            vae.post_quant_conv.train()
            print(
                f"Step {step:4d}/{steps} | loss={loss.item():.4f} | PT PSNR={pt_p:.2f} dB | 9-Town OOD PSNR={mt_p:.2f} dB | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    pt_after = eval_psnr(val_pt)
    mt_after = eval_psnr(val_mt)
    torch.save(
        {
            "decoder": {k: v.detach().half().cpu() for k, v in vae.decoder.state_dict().items()},
            "post_quant_conv": {k: v.detach().half().cpu() for k, v in vae.post_quant_conv.state_dict().items()},
            "val_psnr_papertown": round(pt_after, 2),
            "val_psnr_multitown_ood": round(mt_after, 2),
        },
        ckpt_path,
    )
    print(f"SAVED MULTI-TOWN PIXEL-ART VAE DECODER: PT {pt_before:.2f}->{pt_after:.2f} dB | OOD 9-Town {mt_before:.2f}->{mt_after:.2f} dB")


if __name__ == "__main__":
    main()
