"""Fine-tune the Strategy C pixel-art decoder on an exact 60/40 sample mix."""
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
    out = Path(ckpt_path).with_name("decoder_strategy_c_fp16.pt")
    if out.exists():
        raise FileExistsError(out)
    with np.load(project_path("data/strategy_c_dataset/vae_rgb_24themes.npz")) as archive:
        pt_frames = archive["frames"]
    assert pt_frames.shape == (1440, 256, 384, 3)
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
    ft = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for name in ("decoder", "post_quant_conv"):
        getattr(vae, name).load_state_dict(ft[name])
    del ft

    for p in vae.encoder.parameters():
        p.requires_grad_(False)
    for p in vae.quant_conv.parameters():
        p.requires_grad_(False)
    vae.encoder.eval()
    vae.quant_conv.eval()

    held_out = np.isin(np.arange(1440) % 60, [7, 22, 37, 52])
    val_pt = pt_frames[held_out]
    train_pt = pt_frames[~held_out]
    del pt_frames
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
    print(f"BEFORE Multi-Town Fine-Tune | 24-theme Val PSNR={pt_before:.2f} dB | 9-Town OOD Val PSNR={mt_before:.2f} dB", flush=True)

    params = list(vae.post_quant_conv.parameters()) + list(vae.decoder.parameters())
    steps = 800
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
        imgs = []
        n_themes = (step * bs * 3 // 5) - ((step - 1) * bs * 3 // 5)
        for b in range(bs):
            pool = train_pt if b < n_themes else train_mt
            im = pool[rng.integers(len(pool))]
            rx = 2 * rng.integers((im.shape[1] - 256) // 2 + 1)
            crop = im[:, rx:rx + 256]
            chance = rng.random()
            if chance < 0.25:
                perm = rng.permutation(3)
                while np.array_equal(perm, [0, 1, 2]):
                    perm = rng.permutation(3)
                crop = crop[:, :, perm]
            elif chance < 0.35:
                tint = np.array([(240, 248, 255), (160, 209, 250), (255, 204, 152)])[rng.integers(3)]
                alpha = rng.uniform(0.08, 0.25)
                crop = np.rint((1 - alpha) * crop + alpha * tint).astype(np.uint8)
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

        if step % 100 == 0:
            print(f"Step {step}/{steps}, loss {loss.item():.4f}", flush=True)

    compact = {name: {k: v.detach().half().cpu() for k, v in getattr(vae, name).state_dict().items()}
               for name in ("decoder", "post_quant_conv")}
    for name, weights in compact.items():
        getattr(vae, name).load_state_dict(weights)
    after = {"val_psnr_24themes": eval_psnr(val_pt), "val_psnr_9town_ood": eval_psnr(val_mt)}
    with out.open("xb") as f:
        torch.save({**compact, **after}, f)
    metrics = {"before": {"val_psnr_24themes": pt_before, "val_psnr_9town_ood": mt_before},
               "after": after, "steps": steps, "theme_val_indices_per_theme": [7, 22, 37, 52],
               "theme_train_samples": 2880, "town_train_samples": 1920, "town_val_count": 64}
    Path(project_path("outputs/strategy_c/vae_strategy_c_metrics.json")).write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
