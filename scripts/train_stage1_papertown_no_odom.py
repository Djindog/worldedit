"""Fine-tune the Paper Town world model with unknown shift and clean memory dropout."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Bound the cuDNN benchmark workspace on the 20 GB training GPU.
os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "256")

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader

from scripts.eval_stage1_no_odom import EPISODES, TIMES, STRIP_TIMES, DTYPE, decode, rollout, strip_frames
from src.paths import pretrained_snapshot
from src.spatial_memory import build_training_memory_view
from src.world_model import ACTION_START, EditableWorldModel

VAL_EPS = set(range(88, 96)) | set(range(156, 160))
SMOKE_CKPT = Path("/tmp/stage1_smoke_ckpt.pt")
SMOKE_DIR = Path("/tmp/stage1_smoke_out")


class Samples(Dataset):
    def __init__(self, latents, meta, count, seed):
        self.latents = torch.from_numpy(latents)
        self.meta = meta
        self.episodes = sorted(set(range(len(latents))) - VAL_EPS)
        self.starts = [e for e in self.episodes if e < 24 and not meta["is_augmented"][e]]
        self.count = count
        self.seed = seed

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        start = rng.random() < 0.08
        ep = int(rng.choice(self.starts if start else self.episodes))
        frames = self.latents[ep]
        t = 0 if start else int(rng.integers(3, len(frames)))
        target = frames[t].float()
        mem = torch.zeros_like(target)
        mask = torch.zeros_like(target[:1])
        if start:
            return target, target.new_zeros(12, *target.shape[1:]), mem, mask, ACTION_START, 0, 5, 0

        hist = frames[t-3:t].flip((0,)).flatten(0, 1).float()
        bucket = int(rng.integers(1, 10)) if rng.random() < 0.70 else 0
        if bucket:
            hist.add_(torch.from_numpy(rng.standard_normal(hist.shape, dtype=np.float32)),
                      alpha=bucket * 0.035)
        if self.meta["is_augmented"][ep]:
            coords = [torch.from_numpy(self.meta[key][ep]) for key in ("cam_x", "cam_y", "x", "y")]
            mem, mask = build_training_memory_view(frames, *coords, t=t, step_native=4,
                                                    max_past_frames=10, drop_mem_prob=0.15, rng=rng)
        return target, hist, mem.float(), mask.float(), int(self.meta["actions"][ep, t]), bucket, 5, int(mask.max() > 0.5)


def flow_loss(model, batch):
    target, hist, mem, mask, action, bucket, shift, has_mem = (x.cuda(non_blocking=True) for x in batch)
    size = (len(target),)
    continuous = torch.randn(size, device="cuda").sigmoid()
    grid = torch.randint(1, 5, size, device="cuda") * 0.25
    t = torch.where(torch.rand(size, device="cuda") < 0.25, grid, continuous).clamp_min(0.001)
    eps = torch.randn_like(target)
    fraction = t[:, None, None, None]
    noisy = (1 - fraction) * target + fraction * eps
    with torch.amp.autocast("cuda", dtype=DTYPE):
        prediction = model(noisy, t, hist, mem, mask, action, bucket, shift, has_mem)
        return torch.nn.functional.mse_loss(prediction.float(), eps - target)


def load_vae(snapshot):
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=DTYPE)
    weights = torch.load(ROOT / "checkpoints/vae_decoder_pixelart/decoder_fp16_papertown_only.pt",
                         map_location="cpu", weights_only=True)
    vae.decoder.load_state_dict(weights["decoder"])
    vae.post_quant_conv.load_state_dict(weights["post_quant_conv"])
    return vae.eval()


def make_strip(gt, pred):
    h, w = gt[0].shape[:2]
    image = Image.new("RGB", (54 + 2*w, 28 + 4*h))
    draw = ImageDraw.Draw(image)
    for i, label in enumerate(("GT", "Stage 1 No-Odom Finetuned")):
        draw.text((54 + i*w, 8), label, fill="white")
    for i, (left, right) in enumerate(zip(gt, pred)):
        y = 28 + i*h
        draw.text((5, y + h//2), f"t={STRIP_TIMES[i]}", fill="white")
        image.paste(Image.fromarray(left), (54, y))
        image.paste(Image.fromarray(right), (54+w, y))
    return image


@torch.no_grad()
def evaluate(model, vae, ema, optimizer, latents, meta, episodes, step, loss, ckpt, best_score):
    live = {k: v.cpu() for k, v in model.state_dict().items()}
    try:
        # Park Adam moments in RAM while the VAE needs its decode workspace.
        for state in optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].cpu()
        torch.cuda.empty_cache()
        model.load_state_dict(ema)
        model.eval()
        vae.cuda()
        rows = {}
        for ep in episodes:
            gt = torch.from_numpy(latents[ep, :TIMES.stop]).cuda()
            seed = gt[:3].to(DTYPE)
            with torch.amp.autocast("cuda", dtype=DTYPE):
                if ep == 92:
                    rollout(model, "unknown", None, seed, meta, ep, range(3, 4))
                pred, ms = rollout(model, "unknown", None, seed, meta, ep)
            target = gt[TIMES.start:]
            mse = (pred.float() - target.float()).square().mean().item()
            if not math.isfinite(mse):
                raise FloatingPointError(f"Nonfinite latent MSE on episode {ep}")
            with np.errstate(invalid="raise"):
                rgb, gt_rgb = decode(vae, pred), decode(vae, target)
            diff = np.subtract(rgb, gt_rgb, dtype=np.float32)
            rgb_mse = np.square(diff, out=diff).mean(dtype=np.float64)
            rows[ep] = dict(rgb_psnr_db=10 * math.log10(255**2 / max(rgb_mse, 1e-6)),
                            latent_mse=mse, ms_per_frame=ms)
            if ep == 92:
                strip = make_strip(strip_frames(gt_rgb), strip_frames(rgb))

        means = {k: float(np.mean([row[k] for row in rows.values()])) for k in rows[92]}
        if means["rgb_psnr_db"] > best_score:
            if ckpt == SMOKE_CKPT:
                model.save_checkpoint(str(ckpt))
            else:
                with tempfile.TemporaryDirectory(dir=ckpt.parent) as tmp:
                    staging = Path(tmp) / "ema.pt"
                    model.save_checkpoint(str(staging))
                    staging.replace(ckpt)
    finally:
        vae.cpu()
        model.load_state_dict(live)
        torch.cuda.empty_cache()
        for state in optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].cuda()
        model.train()
    return dict(step=step, loss=loss, per_episode=rows, mean=means,
                peak_vram_gb=torch.cuda.max_memory_reserved() / 1e9,
                peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9), strip


def train(args, out, ckpt):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    data = ROOT / "data/papertown_dataset"
    latents = np.load(data / "latents.npy")
    if latents.shape != (160, 300, 4, 32, 48) or latents.dtype != np.float16:
        raise ValueError(f"Unexpected latent array {latents.shape}, {latents.dtype}")
    with np.load(data / "meta.npz") as archive:
        meta = dict(archive)
    episodes = (92,) if args.dry_run else EPISODES
    if meta["is_augmented"][list(episodes)].any():
        raise ValueError("Expected clean rollout episodes")
    samples = Samples(latents, meta, args.steps * args.grad_accum * args.batch_size, args.seed)
    batches = iter(
        DataLoader(
            samples,
            batch_size=args.batch_size,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )
    )
    snapshot = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snapshot, use_worldmem_attn=False)
    model.load_checkpoint(str(ROOT / "checkpoints/world_model/world_model_papertown_v1.pt"))
    ema = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    vae = load_vae(snapshot)
    model.cuda().train()
    model.unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  weight_decay=1e-4, foreach=False)
    history = []
    best = None
    t_log = time.perf_counter()
    last_log_step = 0
    for step in range(1, args.steps + 1):
        factor = step / 150 if step <= 150 else 0.55 + 0.45 * math.cos(
            math.pi * (step - 150) / (args.steps - 150))
        optimizer.param_groups[0]["lr"] = args.lr * factor
        step_loss = 0.
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = next(batches)
            loss = flow_loss(model, batch) / args.grad_accum
            step_loss += loss.item()
            loss.backward()
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step == args.steps:
            eff_decay = min(0.995 ** 10, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].lerp_(v.detach().cpu().float(), 1.0 - eff_decay)
        if step == 20 or step % 100 == 0 or args.dry_run:
            dt = max(1e-6, time.perf_counter() - t_log)
            n_st = max(1, step - last_log_step)
            s_per_step = dt / n_st
            samp_per_s = (n_st * args.batch_size * args.grad_accum) / dt
            vram_gb = torch.cuda.max_memory_reserved() / 1e9
            print(
                f"step {step}  loss {step_loss:.6f}  {s_per_step:.2f}s/step  "
                f"{samp_per_s:.1f} samples/s  vram {vram_gb:.2f}GB",
                flush=True,
            )
            t_log = time.perf_counter()
            last_log_step = step
        if step % args.eval_every and step != args.steps:
            continue
        best_score = best["mean"]["rgb_psnr_db"] if best else -math.inf
        row, strip = evaluate(model, vae, ema, optimizer, latents, meta, episodes, step, step_loss, ckpt, best_score)
        history.append(row)
        if row["mean"]["rgb_psnr_db"] > best_score:
            best = row
            strip.save(out / "stage1_no_odom_finetuned_strip.png")
        report = dict(episodes=episodes, frames_per_episode=len(TIMES), seed_per_rollout=42,
                      sample_steps=4, history=history, final=row, best=best,
                      peak_vram_gb=row["peak_vram_gb"])
        (out / "stage1_no_odom_finetuned_eval.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("steps", 2500), ("eval-every", 1250), ("batch-size", 16),
                          ("grad-accum", 2), ("seed", 42)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--out-ckpt", default="checkpoints/world_model/world_model_papertown_no_odom.pt")
    parser.add_argument("--out-dir", default="outputs/strategy_c")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.batch_size, args.grad_accum) < 1 or args.seed < 0:
        parser.error("Counts must be positive and seed nonnegative")
    ckpt = SMOKE_CKPT if args.dry_run else (ROOT / args.out_ckpt).resolve()
    out = (ROOT / args.out_dir).resolve()
    if args.dry_run:
        out = SMOKE_DIR if args.out_dir == "outputs/strategy_c" else out
        if Path("/tmp") not in out.resolve().parents:
            parser.error("--dry-run requires an output directory under /tmp")
    protected = [ROOT / d for d in ("src", "data", "checkpoints")]
    if any(out.is_relative_to(p) for p in protected) or any(ckpt.is_relative_to(p) for p in protected[:2]):
        parser.error("Output path points into a protected directory")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new name. Even a failed warm-start must leave prior checkpoints intact.
    ckpt.touch(exist_ok=False)
    try:
        out.mkdir(parents=True, exist_ok=True)
        train(args, out, ckpt)
        if args.dry_run:
            payload = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
            if set(payload) != {"unet", "cond_embedder", "use_worldmem_attn", "max_mem_k"}:
                raise ValueError("Unexpected smoke checkpoint payload")
            for module in ("unet", "cond_embedder"):
                for key, tensor in payload[module].items():
                    if tensor.dtype != torch.float16 or not torch.isfinite(tensor).all():
                        raise ValueError(f"Invalid saved tensor {module}.{key}")
            print(f"Verified finite fp16 EMA checkpoint ({ckpt.stat().st_size:,} bytes)", flush=True)
    finally:
        if args.dry_run or ckpt.stat().st_size == 0:
            ckpt.unlink()


if __name__ == "__main__":
    main()
