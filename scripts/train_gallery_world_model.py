"""Separate gallery world model (Stage 1 ncc_no_odom recipe) trained only on the cozy gallery room.

The outdoor world model is untouched: this script initialises a NEW EditableWorldModel from the outdoor checkpoint
(GALLERY_INIT) and writes checkpoints/gallery_world_model/world_model_gallery.pt.

Recipe = scripts/train_stage1_ncc_mem.py (rectified flow, legacy_timesteps, GameNGen history noise, shift class 5 =
unknown camera shift, memory view from earlier frames, START reset samples), plus one gallery-specific input:
frame-interior pins. The engine pins each artwork's own latent (art_latents) into its frame interior, so here those
latents are written into the memory input with mask 1 whenever the frame is in view (also when the rest of memory is
dropped), exactly like SpatialMemoryBank.query() returns pinned cells.

Eval: held-out episodes rolled out with latent_ncc.two_pass_step (no odometry) -> RGB PSNR + camera accuracy.
python -u scripts/train_gallery_world_model.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "256")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scripts.train_stage1_ncc_mem import legacy_timesteps, loss_for
from src.gallery_sim import FRAMES, frame_interior_latent
from src.latent_ncc import gt_delta, two_pass_step
from src.paths import pretrained_snapshot
from src.spatial_memory import SpatialMemoryBank, build_training_memory_view
from src.world_model import ACTION_START, EditableWorldModel

DATA = ROOT / os.environ.get("GALLERY_DATA", "data/gallery_dataset")
INIT = Path(os.environ.get("GALLERY_INIT", ROOT / "checkpoints/world_model/world_model_papertown_ncc_mem.pt"))
OUT_CKPT = Path(os.environ.get("GALLERY_OUT", ROOT / "checkpoints/gallery_world_model/world_model_gallery.pt"))
OUT = ROOT / "outputs/gallery_world"
STEPS = int(os.environ.get("GALLERY_STEPS", "3000"))
BATCH, ACCUM, LR, WARMUP = int(os.environ.get("GALLERY_BATCH", "8")), int(os.environ.get("GALLERY_ACCUM", "2")), float(os.environ.get("GALLERY_LR", "5e-5")), int(os.environ.get("GALLERY_WARMUP", "150"))
MEM_DROP, START_P, PIN_P = 0.35, 0.08, 0.9
# resume: GALLERY_INIT = checkpoint saved at step GALLERY_RESUME_STEP of the same GALLERY_STEPS-long run; continues the
# same LR schedule / EMA warm-up / sample stream from that step (optimizer moments are not saved, so they restart)
RESUME = int(os.environ.get("GALLERY_RESUME_STEP", "0"))
# scroll starts were the weak case of the first run (15/40 one-step camera accuracy) -> weight them up for fine-tuning
W_SCROLL_START, W_COLLIDE = int(os.environ.get("GALLERY_W_SCROLL_START", "20")), int(os.environ.get("GALLERY_W_COLLIDE", "3"))
VAL = 4                                                    # last episodes held out
DTYPE = torch.bfloat16


def pin_frames(mem, mask, art, cam_x, cam_y, px, py):
    """Write each visible frame interior's art latent into (mem, mask) like a memory pin (player box stays 0)."""
    H, W = mem.shape[-2:]
    cx, cy = cam_x // 4, cam_y // 4
    for i in range(len(FRAMES)):
        x0, y0, x1, y1 = frame_interior_latent(i)
        vx0, vy0, vx1, vy1 = x0 - cx, y0 - cy, x1 - cx, y1 - cy
        ax0, ay0, ax1, ay1 = max(0, vx0), max(0, vy0), min(W, vx1), min(H, vy1)
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        mem[:, ay0:ay1, ax0:ax1] = art[i][:, ay0 - vy0:ay1 - vy0, ax0 - vx0:ax1 - vx0]
        mask[:, ay0:ay1, ax0:ax1] = 1
    mem[:, max(0, py - 1):py + 9, max(0, px - 1):px + 5] = 0
    mask[:, max(0, py - 1):py + 9, max(0, px - 1):px + 5] = 0
    return mem, mask


class GallerySamples(Dataset):
    def __init__(self, latents, meta, art):
        self.frames, self.meta, self.art = torch.from_numpy(latents), meta, torch.from_numpy(art).float()
        n = len(latents)
        self.episodes = list(range(n - VAL))
        self.starts = [e for e in self.episodes if meta["entrance_start"][e]]
        self.coords = [torch.from_numpy(meta[k].astype(np.int64)) for k in ("cam_x", "cam_y", "x", "y")]
        pool = []                                          # w6-style transition weights: collisions & scroll starts
        for ep in self.episodes:
            for t in range(3, latents.shape[1]):
                d, dp = gt_delta(meta, ep, t), gt_delta(meta, ep, t - 1)
                if d[:2] != (0, 0) and dp[:2] == (0, 0):          # camera starts scrolling (clamped -> moving / from rest)
                    w = W_SCROLL_START
                else:
                    w = W_COLLIDE if meta["collided"][ep, t] else 4 if (d[:2] == (0, 0) and d[2:] != (0, 0)) else 2 if d[:2] != (0, 0) else 1
                pool.extend([(ep, t)] * w)
        self.pool = pool

    def __len__(self):
        return (STEPS - RESUME) * BATCH * ACCUM

    def __getitem__(self, index):
        index += RESUME * BATCH * ACCUM                    # fresh samples when resuming
        rng = np.random.default_rng([7, index])
        drop = rng.random() < MEM_DROP
        start = rng.random() < START_P
        if start:
            ep, t = int(rng.choice(self.starts)), 0
        else:
            ep, t = self.pool[rng.integers(len(self.pool))]
        frames = self.frames[ep]
        target = frames[t].float()
        cam_x, cam_y, x, y = (c[ep] for c in self.coords)
        mem, mask = build_training_memory_view(frames, cam_x, cam_y, x, y, t, drop_mem_prob=float(drop or start), rng=rng)
        mem, mask = mem.float(), mask.float()
        if rng.random() < PIN_P:
            px = (int(x[t]) - int(cam_x[t])) // 4
            py = (int(y[t]) - int(cam_y[t]) - 16) // 4
            mem, mask = pin_frames(mem, mask, self.art[ep], int(cam_x[t]), int(cam_y[t]), px, py)
        hist = torch.zeros(12, *target.shape[1:]) if start else frames[t - 3:t].flip((0,)).flatten(0, 1).float()
        bucket = int(rng.integers(1, 10)) if not start and rng.random() < 0.70 else 0
        if bucket:
            hist.add_(torch.from_numpy(rng.standard_normal(hist.shape, dtype=np.float32)), alpha=bucket * 0.035)
        has_mem = int(mask.max() > 0.5)
        action = ACTION_START if start else int(self.meta["actions"][ep, t])
        return target, hist, mem, mask, action, bucket, 5, has_mem


def load_vae(snap):
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=DTYPE)
    dec = ROOT / "checkpoints/vae_decoder_pixelart/decoder_fp16.pt"
    if not dec.exists():
        dec = Path("/root/creativegen/knob2/team/checkpoints/vae_decoder_pixelart/decoder_fp16.pt")
    vae.decoder.load_state_dict(torch.load(dec, map_location="cpu", weights_only=True)["decoder"])
    return vae.eval().requires_grad_(False)


def decode(vae, z, chunk=8):
    out = []
    for i in range(0, len(z), chunk):
        x = vae.decode((z[i:i + chunk] / 0.18215).to(DTYPE)).sample
        out.append(((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def rollout(model, vae, latents, meta, art, ep, T=63, pins=True):
    """Held-out rollout exactly like the engine: memory bank + frame pins + two_pass_step (no odometry)."""
    gt = torch.from_numpy(latents[ep, :T + 3]).cuda()
    seed = gt[:3].to(DTYPE)
    bank = SpatialMemoryBank(device=seed.device, dtype=DTYPE)
    cam0x, cam0y = bank.cam_x, bank.cam_y                  # canvas position of the episode's first camera
    bank.player_vx = int(meta["x"][ep, 0] - meta["cam_x"][ep, 0]) // 4
    bank.player_vy = int(meta["y"][ep, 0] - meta["cam_y"][ep, 0] - 16) // 4
    if pins:                                               # room latent (x, y) -> canvas (x - cam0, y - cam0) + origin
        ox, oy = cam0x - int(meta["cam_x"][ep, 0]) // 4, cam0y - int(meta["cam_y"][ep, 0]) // 4
        for i in range(len(FRAMES)):
            x0, y0, x1, y1 = frame_interior_latent(i)
            bank.canvas[:, oy + y0:oy + y1, ox + x0:ox + x1] = torch.from_numpy(art[ep, i]).to(bank.canvas)
            bank.pinned[:, oy + y0:oy + y1, ox + x0:ox + x1] = True
            bank.valid[:, oy + y0:oy + y1, ox + x0:ox + x1] = 1
    for s in range(3):
        if s:
            bank.advance_pose(*gt_delta(meta, ep, s))
        bank.write_observation(seed[s:s + 1])
    hist = list(seed.flip((0,)).split(1))
    gen = torch.Generator("cuda").manual_seed(42)
    preds, cam_ok = [], 0
    with torch.autocast("cuda", dtype=DTYPE):
        for t in range(3, T + 3):
            action = int(meta["actions"][ep, t])
            history = torch.cat(hist, dim=1)

            def sample(mem, mask, steps):
                return model.sample_frame(history, mem, mask, action, 5, num_steps=steps, generator=gen)

            frame, delta = two_pass_step(bank, hist[0], action, sample)
            cam_ok += int(tuple(delta[:2]) == tuple(gt_delta(meta, ep, t)[:2]))
            hist = [frame, *hist[:2]]
            preds.append(frame)
    rgb, truth = decode(vae, torch.cat(preds)), decode(vae, gt[3:])
    mse = np.square(rgb.astype(np.float32) - truth.astype(np.float32)).mean()
    return dict(psnr=10 * math.log10(255 ** 2 / max(mse, 1e-6)), camera_acc=cam_ok / T), rgb, truth


def evaluate(model, vae, latents, meta, art, tag):
    model.eval()
    rows, strip = {}, []
    for ep in range(len(latents) - VAL, len(latents)):
        rows[ep], rgb, truth = rollout(model, vae, latents, meta, art, ep)
        strip.append(np.concatenate([np.concatenate([truth[k], rgb[k]], 0) for k in (0, 20, 40, 62)], 1))
        print(tag, ep, rows[ep], flush=True)
    Image.fromarray(np.concatenate(strip, 0)).save(OUT / f"eval_{tag}.jpg", quality=88)
    mean = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("psnr", "camera_acc")}
    return dict(per_episode=rows, mean=mean)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(46)
    latents = np.load(DATA / "latents.npy", mmap_mode="r")
    with np.load(DATA / "meta.npz") as f:
        meta = dict(f)
    art = np.load(DATA / "art_latents.npy")
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(INIT))
    vae = load_vae(snap).cuda()
    model.cuda()
    report = dict(init=str(INIT), steps=STEPS, batch=BATCH, accum=ACCUM, lr=LR, mem_drop=MEM_DROP, start_p=START_P, pin_p=PIN_P,
                  episodes=len(latents), held_out=VAL, history=[])
    if os.environ.get("GALLERY_EVAL_INIT", "1") == "1":
        report["history"].append(dict(step=0, **evaluate(model, vae, latents, meta, art, "init")))
    vae.cpu(); torch.cuda.empty_cache()
    batches = iter(DataLoader(GallerySamples(np.ascontiguousarray(latents), meta, art), batch_size=BATCH,
                              num_workers=4, persistent_workers=True, pin_memory=True))
    model.train(); model.unet.enable_gradient_checkpointing()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + RESUME + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s + RESUME) / STEPS))))
    ema = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    SAVE_EVERY = int(os.environ.get("GALLERY_SAVE_EVERY", "1000"))
    MID_CKPT = OUT_CKPT.with_name(OUT_CKPT.stem + "_mid.pt")       # rolling (overwritten) EMA snapshot

    def save_ema(path, step):
        pl = {"use_worldmem_attn": model.use_worldmem_attn, "max_mem_k": model.max_mem_k}
        names = ["unet", "cond_embedder"] + (["theme_cond", "mem_tokenizer"] if model.use_worldmem_attn and
                                               getattr(model, "theme_cond", None) is not None and
                                               getattr(model, "mem_tokenizer", None) is not None else [])
        for name in names:
            pl[name] = {k[len(name) + 1:]: v.half() for k, v in ema.items() if k.startswith(name + ".")}
        pl["extra"] = dict(kind="gallery_world_model", recipe="stage1_ncc_no_odom+frame_pins", init=str(INIT),
                           steps=step, total_steps=STEPS, ema_snapshot=True)
        tmp = str(path) + ".tmp"
        torch.save(pl, tmp); os.replace(tmp, path)
        print("saved", path, "at step", step, flush=True)

    t0 = time.perf_counter()
    for step in range(RESUME + 1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(ACCUM):
            loss = loss_for(model, next(batches), legacy_timesteps)
            (loss / ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 10 == 0:
            decay = min(0.99, (1 + step / 10) / (10 + step / 10))
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().float().cpu(), 1 - decay)
        if step == RESUME + 1 or step % 50 == 0:
            el = time.perf_counter() - t0
            done = step - RESUME
            print(f"step {step} loss {loss.item():.4f} {el / done:.2f}s/it eta {(STEPS - step) * el / done / 60:.0f} min", flush=True)
        if SAVE_EVERY and step % SAVE_EVERY == 0 and step < STEPS:
            save_ema(MID_CKPT, step)
    model.load_state_dict({k: v.to(model.unet.dtype) if False else v for k, v in ema.items()}, strict=True)
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(str(OUT_CKPT), extra=dict(kind="gallery_world_model", recipe="stage1_ncc_no_odom+frame_pins",
                                                    init=str(INIT), steps=STEPS, resumed_from=RESUME))
    print("saved", OUT_CKPT, flush=True)
    del opt; torch.cuda.empty_cache()
    vae.cuda()
    report["history"].append(dict(step=STEPS, **evaluate(model, vae, latents, meta, art, "final")))
    json.dump(report, open(OUT / "train_report.json", "w"), indent=1, default=float)
    print("DONE", json.dumps(report["history"][-1]["mean"]), flush=True)


if __name__ == "__main__":
    main()
