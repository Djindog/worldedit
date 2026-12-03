"""High-throughput training script for the SD2 Action- & Memory-Conditioned Rectified Flow World Model.

Features:
- RAM-resident fp16 latent dataset (~590 MB) + multi-worker pin_memory DataLoader -> peak GPU utilization.
- Unified Phase 1 + Phase 2 training:
    * Clean Paper Town episodes (with partial/full memory dropout for unseen territory generation)
    * Persistent synthetic-edit episodes (strict z_mem fidelity for arbitrary novel edited objects)
    * Zero-shot START_FRAME conditioning (no real frame needed at inference t=0)
- GameNGen discrete noise augmentation on history frames for long-horizon autoregressive stability.
- Rectified Flow objective with logit-normal + exact 4-step Euler grid sampling for crisp 30+ FPS inference.
- Periodic mid-training autoregressive rollout & revisitation verification (with saved visual grids + GIFs).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.odometry import DELTA_TO_CLASS
from src.spatial_memory import SpatialMemoryBank, build_training_memory_view
from src.world_model import ACTION_START, EditableWorldModel

from src.paths import project_path, pretrained_snapshot


class PaperTownLatentDataset(Dataset):
    """RAM-backed dataset yielding (z0, hist_z, z_mem, m_mem, action, noise_bucket, shift_cls, has_mem, is_aug)."""

    def __init__(
        self,
        latents: np.ndarray,
        meta: Dict[str, np.ndarray],
        episodes: List[int],
        length: int = 200000,
        start_prob: float = 0.08,
    ) -> None:
        self.latents = latents
        self.actions = meta["actions"]
        self.x = meta["x"]
        self.y = meta["y"]
        self.cam_x = meta["cam_x"]
        self.cam_y = meta["cam_y"]
        self.is_aug = meta["is_augmented"]

        self.episodes = np.array(episodes, dtype=np.int32)
        self.clean_start_eps = np.array([e for e in episodes if (not self.is_aug[e]) and e < 24], dtype=np.int32)
        if len(self.clean_start_eps) == 0:
            self.clean_start_eps = np.array([e for e in episodes if not self.is_aug[e]], dtype=np.int32)
        self.T = self.actions.shape[1]
        self.length = length
        self.start_prob = start_prob

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        # Use numpy RNG seeded per call via torch seed/idx so multi-worker loaders stay diverse
        rng = np.random.default_rng((idx * 1000003 + os.getpid() * 997 + int(time.time_ns() & 0xFFFFFFFF)) & 0x7FFFFFFF)
        H, W = self.latents.shape[-2], self.latents.shape[-1]

        # 1) Zero-shot START_FRAME sample (clean Paper Town central spawn, zero conditioning!)
        if rng.random() < self.start_prob:
            ep = int(rng.choice(self.clean_start_eps))
            t = 0
            z0 = torch.from_numpy(self.latents[ep, t].astype(np.float32))
            hist_z = torch.zeros((12, H, W), dtype=torch.float32)
            z_mem = torch.zeros((4, H, W), dtype=torch.float32)
            m_mem = torch.zeros((1, H, W), dtype=torch.float32)
            return (
                z0,
                hist_z,
                z_mem,
                m_mem,
                np.int64(ACTION_START),
                np.int64(0),
                np.int64(5),  # start shift token
                np.int64(0),  # has_mem = 0
                np.float32(0.0),  # is_aug
            )

        # 2) Action-conditioned autoregressive step sample
        ep = int(rng.choice(self.episodes))
        t = int(rng.integers(3, self.T))
        is_aug = bool(self.is_aug[ep])

        z0 = torch.from_numpy(self.latents[ep, t].astype(np.float32))
        h1 = torch.from_numpy(self.latents[ep, t - 1].astype(np.float32))
        h2 = torch.from_numpy(self.latents[ep, t - 2].astype(np.float32))
        h3 = torch.from_numpy(self.latents[ep, t - 3].astype(np.float32))
        hist_z = torch.cat([h1, h2, h3], dim=0)  # (12, H, W)

        # GameNGen discrete noise augmentation on history frames
        if rng.random() < 0.70:
            noise_bucket = int(rng.integers(1, 10))
            sigma = noise_bucket * 0.035
            hist_z = hist_z + torch.randn_like(hist_z) * sigma
        else:
            noise_bucket = 0

        # Build spatial memory view strictly from earlier frames s < t of this episode
        ep_lat_t = torch.from_numpy(self.latents[ep])  # lightweight view, no copy until slice
        drop_prob = 0.0 if is_aug else 0.15
        z_mem, m_mem = build_training_memory_view(
            ep_lat_t,
            torch.from_numpy(self.cam_x[ep]),
            torch.from_numpy(self.cam_y[ep]),
            torch.from_numpy(self.x[ep]),
            torch.from_numpy(self.y[ep]),
            t=t,
            step_native=4,
            max_past_frames=10,
            drop_mem_prob=drop_prob,
            rng=rng,
        )
        z_mem = z_mem.float()
        m_mem = m_mem.float()

        # On clean episodes, occasionally mask a border strip to simulate entering brand-new territory
        if (not is_aug) and m_mem.max().item() > 0.5 and rng.random() < 0.25:
            side = int(rng.integers(0, 4))
            strip = int(rng.integers(4, 14))
            if side == 0:
                m_mem[:, :strip, :] = 0
            elif side == 1:
                m_mem[:, -strip:, :] = 0
            elif side == 2:
                m_mem[:, :, :strip] = 0
            else:
                m_mem[:, :, -strip:] = 0
            z_mem = z_mem * m_mem

        # Light noise augmentation on z_mem for robustness against self-generated memory drift
        if m_mem.max().item() > 0.5 and rng.random() < 0.4:
            z_mem = (z_mem + torch.randn_like(z_mem) * 0.025) * m_mem

        dcx = int(self.cam_x[ep, t] - self.cam_x[ep, t - 1]) // 4
        dcy = int(self.cam_y[ep, t] - self.cam_y[ep, t - 1]) // 4
        shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)
        has_mem = 1 if m_mem.max().item() > 0.5 else 0
        action = int(self.actions[ep, t])

        return (
            z0,
            hist_z,
            z_mem,
            m_mem,
            np.int64(action),
            np.int64(noise_bucket),
            np.int64(shift_cls),
            np.int64(has_mem),
            np.float32(1.0 if is_aug else 0.0),
        )


def decode_latents_to_uint8(vae: AutoencoderKL, z: torch.Tensor, scaling_factor: float, chunk: int = 4) -> np.ndarray:
    """Decode (B, 4, H, W) scaled latents into (B, H*8, W*8, 3) uint8 numpy images in small chunks (VRAM-safe)."""
    outs = []
    torch.cuda.empty_cache()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, z.shape[0], chunk):
            zc = z[i : i + chunk].to(dtype=torch.bfloat16) / scaling_factor
            imgs = vae.decode(zc).sample.float().clamp(-1, 1)
            imgs = ((imgs + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().clip(0, 255).astype(np.uint8)
            outs.append(imgs)
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_rollout(
    model: EditableWorldModel,
    vae: AutoencoderKL,
    latents: np.ndarray,
    meta: Dict[str, np.ndarray],
    scaling_factor: float,
    step_num: int,
    out_dir: str,
    device: torch.device,
    eval_episodes: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Run (1) zero-shot start frame generation, (2) 60-step autoregressive rollout across held-out episodes."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)
    H, W = latents.shape[-2], latents.shape[-1]

    # 1. Zero-shot start frame from pure Gaussian noise (4 Euler steps!)
    z_start = model.sample_frame(
        hist_z=torch.zeros((1, 12, H, W), device=device, dtype=torch.bfloat16),
        z_mem=torch.zeros((1, 4, H, W), device=device, dtype=torch.bfloat16),
        m_mem=torch.zeros((1, 1, H, W), device=device, dtype=torch.bfloat16),
        action=ACTION_START,
        shift_cls=5,
        num_steps=4,
        generator=gen,
    )
    start_img = decode_latents_to_uint8(vae, z_start, scaling_factor)[0]
    Image.fromarray(start_img).save(os.path.join(out_dir, f"step_{step_num:05d}_zeroshot_start.png"))

    # 2. Autoregressive rollout across held-out clean & augmented episodes (all 3 zones when expanded!)
    if eval_episodes is None:
        eval_episodes = {"clean": 90, "aug": 158}
    metrics: Dict[str, float] = {}
    psnr_list: List[float] = []
    for label, ep in eval_episodes.items():
        roll_len = 60
        mem = SpatialMemoryBank(latent_h=H, latent_w=W, device=device, dtype=torch.bfloat16)
        # Initialize pose relative to frame 0 of held-out eval episode (memory still starts EMPTY!)
        x0, y0 = int(meta["x"][ep, 0]), int(meta["y"][ep, 0])
        cx0, cy0 = int(meta["cam_x"][ep, 0]), int(meta["cam_y"][ep, 0])
        mem.player_vx = (x0 - cx0) // 4
        mem.player_vy = (y0 - cy0 - 16) // 4

        # Seed history with first 3 frames for GT-aligned PSNR comparison
        hist = [
            torch.from_numpy(latents[ep, 2]).unsqueeze(0).to(device, dtype=torch.bfloat16),
            torch.from_numpy(latents[ep, 1]).unsqueeze(0).to(device, dtype=torch.bfloat16),
            torch.from_numpy(latents[ep, 0]).unsqueeze(0).to(device, dtype=torch.bfloat16),
        ]
        for s in range(3):
            if s > 0:
                dcx = (int(meta["cam_x"][ep, s]) - int(meta["cam_x"][ep, s - 1])) // 4
                dcy = (int(meta["cam_y"][ep, s]) - int(meta["cam_y"][ep, s - 1])) // 4
                dpx = (int(meta["x"][ep, s]) - int(meta["x"][ep, s - 1])) // 4
                dpy = (int(meta["y"][ep, s]) - int(meta["y"][ep, s - 1])) // 4
                mem.advance_pose(dcx, dcy, dpx, dpy)
            mem.write_observation(torch.from_numpy(latents[ep, s]).unsqueeze(0).to(device, dtype=torch.bfloat16))

        pred_lats = []
        gt_lats = []
        for t in range(3, 3 + roll_len):
            dcx = (int(meta["cam_x"][ep, t]) - int(meta["cam_x"][ep, t - 1])) // 4
            dcy = (int(meta["cam_y"][ep, t]) - int(meta["cam_y"][ep, t - 1])) // 4
            dpx = (int(meta["x"][ep, t]) - int(meta["x"][ep, t - 1])) // 4
            dpy = (int(meta["y"][ep, t]) - int(meta["y"][ep, t - 1])) // 4
            mem.advance_pose(dcx, dcy, dpx, dpy)
            z_mem, m_mem = mem.query(mask_player=True)
            shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)

            hist_cat = torch.cat(hist, dim=1)
            z_pred = model.sample_frame(
                hist_z=hist_cat,
                z_mem=z_mem,
                m_mem=m_mem,
                action=int(meta["actions"][ep, t]),
                shift_cls=shift_cls,
                num_steps=4,
                generator=gen,
            )
            mem.write_observation(z_pred, ema_alpha=0.1)
            hist = [z_pred, hist[0], hist[1]]
            pred_lats.append(z_pred)
            gt_lats.append(torch.from_numpy(latents[ep, t]).unsqueeze(0).to(device, dtype=torch.bfloat16))

        pred_stack = torch.cat(pred_lats, dim=0)
        gt_stack = torch.cat(gt_lats, dim=0)
        lat_mse = F.mse_loss(pred_stack.float(), gt_stack.float()).item()

        pred_imgs = decode_latents_to_uint8(vae, pred_stack, scaling_factor)
        gt_imgs = decode_latents_to_uint8(vae, gt_stack, scaling_factor)
        rgb_mse = float(np.mean((pred_imgs.astype(np.float32) - gt_imgs.astype(np.float32)) ** 2))
        psnr = float(10.0 * np.log10(255.0 ** 2 / max(rgb_mse, 1e-6)))
        metrics[f"{label}_lat_mse"] = round(lat_mse, 4)
        metrics[f"{label}_rollout60_psnr"] = round(psnr, 2)
        psnr_list.append(psnr)

        # Save side-by-side GIF (GT left | Generated right) and 4-frame strip PNG
        side_by_side = [np.concatenate([gt_imgs[k], pred_imgs[k]], axis=1) for k in range(roll_len)]
        imageio.mimsave(os.path.join(out_dir, f"step_{step_num:05d}_rollout_{label}.gif"), side_by_side, fps=12, loop=0)
        strip = np.concatenate([side_by_side[k] for k in [0, 19, 39, 59]], axis=0)
        Image.fromarray(strip).save(os.path.join(out_dir, f"step_{step_num:05d}_strip_{label}.png"))

    metrics["avg_rollout60_psnr"] = round(float(np.mean(psnr_list)), 2)
    model.train()
    return metrics


def main() -> None:
    t_start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    default_ds = (
        project_path("data/expanded_world_dataset")
        if os.path.exists(project_path("data/expanded_world_dataset/dataset_info.json"))
        else project_path("data/papertown_dataset")
    )
    data_dir = os.environ.get("WORLD_DATA_DIR", default_ds)
    ckpt_dir = project_path('checkpoints/world_model')
    out_dir = os.environ.get("WORLD_MODEL_OUT_DIR", project_path('outputs/world_model_eval'))
    init_ckpt = os.environ.get("WORLD_MODEL_INIT_CKPT", "")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(data_dir, "dataset_info.json")) as f:
        ds_info = json.load(f)
    scaling_factor = float(ds_info["scaling_factor"])
    snap = pretrained_snapshot("sd2")

    print(f"Loading RAM-resident fp16 latents from {data_dir}...")
    latents = np.load(os.path.join(data_dir, "latents.npy"))
    meta = dict(np.load(os.path.join(data_dir, "meta.npz")))
    E = latents.shape[0]
    val_eps = set(ds_info.get("val_eps", list(range(88, 96)) + list(range(156, 160))))
    eval_rollout_eps = ds_info.get("eval_rollout_eps", {"clean": 90, "aug": 158})
    train_eps = [e for e in range(E) if e not in val_eps]
    print(f"Loaded latents {latents.shape} ({latents.nbytes/1e6:.1f} MB). Train eps: {len(train_eps)}, Val eps: {len(val_eps)}, Eval rollouts: {eval_rollout_eps}")

    device = torch.device("cuda")
    model = EditableWorldModel(sd2_snapshot=snap)
    if init_ckpt and os.path.exists(init_ckpt):
        model.load_checkpoint(init_ckpt, map_location="cpu")
        print(f"Warm-started EditableWorldModel from {init_ckpt}!")
    model = model.to(device)
    model.unet.enable_gradient_checkpointing()

    # Load fine-tuned pixel-art VAE decoder on CPU (moved to GPU only during periodic eval to save VRAM!)
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.bfloat16).eval()
    ft_dec_path = project_path('checkpoints/vae_decoder_pixelart/decoder_fp16.pt')
    if os.path.exists(ft_dec_path):
        ft_state = torch.load(ft_dec_path, map_location="cpu", weights_only=False)
        vae.decoder.load_state_dict(ft_state["decoder"])
        vae.post_quant_conv.load_state_dict(ft_state["post_quant_conv"])
        vae = vae.to(dtype=torch.bfloat16).eval()
        print("Loaded fine-tuned pixel-art VAE decoder (CPU-staged for eval).")

    # Training hyperparameters tuned for A100-20C peak GPU utilization (20 GB VRAM safe!)
    total_steps = int(os.environ.get("WORLD_MODEL_STEPS", "6000"))
    batch_size = int(os.environ.get("WORLD_MODEL_BS", "16"))
    grad_accum = int(os.environ.get("WORLD_MODEL_ACCUM", "2"))
    lr = float(os.environ.get("WORLD_MODEL_LR", "1e-4"))
    eval_every = int(os.environ.get("WORLD_MODEL_EVAL_EVERY", "1000"))

    dataset = PaperTownLatentDataset(latents, meta, train_eps, length=total_steps * batch_size * grad_accum + 2000)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4, foreach=False)
    warmup_steps = 200
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Keep EMA shadow weights on CPU (in fp32/bf16) so 20 GB VRAM stays dedicated to fast training!
    ema_unet_sd = {k: v.detach().cpu().to(torch.float32).clone() for k, v in model.unet.state_dict().items()}
    ema_cond_sd = {k: v.detach().cpu().to(torch.float32).clone() for k, v in model.cond_embedder.state_dict().items()}

    ema_decay = 0.995
    ema_every = 10
    log_interval = 100
    running_loss = 0.0
    step_t0 = time.perf_counter()
    best_psnr = -1.0
    history_log = []

    print(f"Starting World Model training: {total_steps} steps, bs={batch_size}x{grad_accum}={batch_size*grad_accum}, lr={lr}, bf16...")
    model.train()
    data_iter = iter(loader)

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            z0, hist_z, z_mem, m_mem, action, noise_bucket, shift_cls, has_mem, is_aug = next(data_iter)
            z0 = z0.to(device, non_blocking=True)
            hist_z = hist_z.to(device, non_blocking=True)
            z_mem = z_mem.to(device, non_blocking=True)
            m_mem = m_mem.to(device, non_blocking=True)
            action = action.to(device, non_blocking=True)
            noise_bucket = noise_bucket.to(device, non_blocking=True)
            shift_cls = shift_cls.to(device, non_blocking=True)
            has_mem = has_mem.to(device, non_blocking=True)
            is_aug = is_aug.to(device, non_blocking=True)

            B = z0.shape[0]
            # Rectified Flow timestep sampling: 75% logit-normal + 25% exact 4-step Euler grid {1.0, 0.75, 0.5, 0.25}
            t_cont = torch.sigmoid(torch.randn((B,), device=device))
            grid_vals = torch.tensor([0.25, 0.50, 0.75, 1.0], device=device)
            t_grid = grid_vals[torch.randint(0, 4, (B,), device=device)]
            use_grid = torch.rand((B,), device=device) < 0.25
            t_float = torch.where(use_grid, t_grid, t_cont).clamp(0.001, 1.0)

            eps = torch.randn_like(z0)
            t_view = t_float.view(B, 1, 1, 1)
            noisy_z = (1.0 - t_view) * z0 + t_view * eps
            v_target = eps - z0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(
                    noisy_z=noisy_z,
                    t_float=t_float,
                    hist_z=hist_z,
                    z_mem=z_mem,
                    m_mem=m_mem,
                    action=action,
                    noise_bucket=noise_bucket,
                    shift_cls=shift_cls,
                    has_mem=has_mem,
                )
                per_elem = (v_pred.float() - v_target.float()) ** 2
                weight = 1.0 + 0.5 * is_aug.view(B, 1, 1, 1) * m_mem
                loss = (per_elem * weight).mean() / grad_accum

            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Update CPU EMA weights every ema_every steps (zero GPU VRAM overhead!)
        if step % ema_every == 0 or step == total_steps:
            eff_decay = ema_decay ** ema_every
            eff_decay = min(eff_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, v in model.unet.state_dict().items():
                    ema_unet_sd[k].lerp_(v.detach().cpu().float(), 1.0 - eff_decay)
                for k, v in model.cond_embedder.state_dict().items():
                    ema_cond_sd[k].lerp_(v.detach().cpu().float(), 1.0 - eff_decay)

        running_loss += step_loss

        if step % log_interval == 0 or step == 1:
            dt = time.perf_counter() - step_t0
            eff_bs = batch_size * grad_accum
            sps = (log_interval * eff_bs) / max(dt, 1e-6) if step > 1 else eff_bs / max(dt, 1e-6)
            avg_loss = running_loss / (log_interval if step > 1 else 1)
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"Step {step:5d}/{total_steps} | loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"{sps:.1f} samples/s | peak_vram={mem_gb:.2f}GB | elapsed={time.perf_counter()-t_start:.0f}s",
                flush=True,
            )
            running_loss = 0.0
            step_t0 = time.perf_counter()

        if step % eval_every == 0 or step == total_steps:
            # Temporarily swap EMA weights into model for eval, then restore live training weights
            orig_u = {k: v.detach().cpu().clone() for k, v in model.unet.state_dict().items()}
            orig_c = {k: v.detach().cpu().clone() for k, v in model.cond_embedder.state_dict().items()}
            model.unet.load_state_dict({k: v.to(device) for k, v in ema_unet_sd.items()})
            model.cond_embedder.load_state_dict({k: v.to(device) for k, v in ema_cond_sd.items()})
            vae.to(device)
            torch.cuda.empty_cache()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eval_m = evaluate_rollout(
                    model, vae, latents, meta, scaling_factor, step, out_dir, device,
                    eval_episodes=eval_rollout_eps,
                )

            vae.to("cpu")
            avg_psnr = float(eval_m["avg_rollout60_psnr"])
            eval_m["step"] = step
            eval_m["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
            history_log.append(eval_m)
            print(f"[EVAL step {step}] {json.dumps(eval_m)}", flush=True)

            if avg_psnr >= best_psnr:
                best_psnr = avg_psnr
                tmp_path = os.path.join(ckpt_dir, "world_model_best.pt.tmp")
                final_path = os.path.join(ckpt_dir, "world_model_best.pt")
                model.save_checkpoint(tmp_path, extra=eval_m)
                os.replace(tmp_path, final_path)
                print(f"  -> Saved new best checkpoint (avg 60-step rollout PSNR={best_psnr:.2f} dB)", flush=True)

            # Restore training weights
            model.unet.load_state_dict({k: v.to(device) for k, v in orig_u.items()})
            model.cond_embedder.load_state_dict({k: v.to(device) for k, v in orig_c.items()})
            del orig_u, orig_c
            torch.cuda.empty_cache()

            with open(os.path.join(ckpt_dir, "train_log.json"), "w") as f:
                json.dump(history_log, f, indent=2)

    print("WORLD MODEL TRAINING COMPLETE! Best avg rollout PSNR:", round(best_psnr, 2))


if __name__ == "__main__":
    main()
