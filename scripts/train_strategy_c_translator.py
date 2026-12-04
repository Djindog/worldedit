"""Train and evaluate the text-conditioned Strategy C pixel translator."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Bound the cuDNN benchmark workspace on the 20 GB training GPU.
os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "256")

import time
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKL

from src.paths import pretrained_snapshot
from src.pixel_translator import OpenVocabPixelTranslator

SEEN = ("original", "medieval_stone", "edo_sakura", "cyberpunk_neon")
UNSEEN = {
    "unseen_winter_alpine": "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, warm glowing lantern windows, and icy cobblestone paths, 16-bit SNES RPG top-down pixel art",
    "unseen_egypt_pyramid": "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, sandy plazas, and sunlit turquoise oasis, 16-bit SNES RPG top-down pixel art",
    "unseen_atlantis_coral": "underwater Atlantis coral palace city with pearlescent sea-shell domes, glowing bioluminescent kelp gardens, and sunken marble walkways, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_cyber_sakura": "futuristic cyberpunk neon megacity blended with pink cherry blossom trees, dark steel sci-fi towers, cyan holographic shrines, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_medieval_lava": "medieval European stone castle fortress surrounded by glowing orange volcanic lava rivers, dark basalt bridges, and ember-lit watchtowers, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_snowy_edo": "snowy winter Edo Japanese town with dark curved tile roofs frosted in white snow, pale icy garden paths, green pine lawns, and pink cherry blossom trees, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_underwater_roman": "underwater sunken Roman marble villas with ivory colonnades, turquoise sea-floor lanes, glowing kelp gardens, and coral arches, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_steampunk_crystal": "steampunk copper and brass clockwork library town with glowing amethyst crystal domes, riveted iron walkways, and cobblestone plazas, 16-bit SNES RPG top-down pixel art",
    "unseen_comp_desert_pagoda": "golden Arabian desert sandstone plaza town with crimson imperial pagoda roofs, sand-drifted flagstone alleys, palm trees, and red lanterns, 16-bit SNES RPG top-down pixel art",
}


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


class Sources:
    def __init__(self, directory):
        self.latents = np.load(directory / "traj_latents.npy")
        themes, episodes, frames, *shape = self.latents.shape
        self.meta = archive(directory / "traj_meta.npz")
        manifest = json.loads((directory / "maps_24/themes_meta.json").read_text())["themes"]
        self.keys = self.meta["theme_keys"].tolist()
        if (themes != 24 or shape != [4, 32, 48] or len(self.keys) != themes
                or set(self.keys) != set(manifest) or self.keys[0] != "original"):
            raise ValueError("Incompatible theme manifest or trajectory latents")
        self.variants = [tuple(manifest[key]["variants"].values()) for key in self.keys]
        if any(len(set(row)) != 5 for row in self.variants):
            raise ValueError("Expected five prompt variants per theme")
        meta = self.meta
        if meta["actions"].shape != (episodes, frames) or meta["player_box"].shape != (episodes, frames, 4):
            raise ValueError("Trajectory metadata is misaligned")
        self.train_eps = np.setdiff1d(meta.get("train_eps", np.arange(episodes)), meta["val_eps"])
        if not len(self.train_eps):
            raise ValueError("Empty training split")
        self.shards = []
        training = {p for row in self.variants for p in row}
        for path in sorted(directory.glob("open_vocab_pairs_shard*.npz")):
            shard = archive(path)
            n = len(shard["prompts"])
            if (not n or shard["z_canon"].shape != (n, *shape) or shard["z_trans"].shape != (n, *shape)
                    or shard["player_box"].shape != (n, 4)):
                raise ValueError(f"Misaligned pair arrays in {path}")
            self.shards.append(shard)
            training.update(shard["prompts"].tolist())
        if not self.shards or training.intersection(UNSEEN.values()):
            raise ValueError("Expected pair shards disjoint from the held-out prompts")
        self.ends = np.cumsum([len(s["prompts"]) for s in self.shards])
        self.prompts = sorted(training.union(UNSEEN.values(), [""]))


@torch.no_grad()
def prompt_cache(directory, prompts, snapshot):
    path = directory / "clip_77_cache.pt"
    cache = torch.load(path, weights_only=True, map_location="cpu") if path.exists() else {}
    missing = [p for p in prompts if p not in cache]
    if missing:
        from transformers import CLIPTextModel, CLIPTokenizer
        tokenizer = CLIPTokenizer.from_pretrained(snapshot, subfolder="tokenizer")
        encoder = CLIPTextModel.from_pretrained(snapshot, subfolder="text_encoder").eval().requires_grad_(False)
        for i in range(0, len(missing), 8):
            group = missing[i:i+8]
            tokens = tokenizer(group, truncation=True, padding="max_length", max_length=77,
                               return_tensors="pt")
            hidden = encoder(input_ids=tokens.input_ids).last_hidden_state.half()
            cache.update(zip(group, hidden.unbind()))
        del encoder, tokenizer
    if any(cache[p].shape != (77, 1024) or cache[p].dtype != torch.float16 for p in prompts):
        raise ValueError("Expected fp16 CLIP token sequences")
    if missing:
        with TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / path.name
            torch.save(cache, staged)
            staged.replace(path)
    return cache


class Samples(Dataset):
    def __init__(self, sources, cache, count, seed, pair_ratio, offset=0, *,
                 new_shard_weight=1., shard_weights="", theme_upweight="", prev_blur_prob=0., prev_noise_step=0.030):
        self.data, self.cache = sources, cache
        self.count, self.seed, self.pair_ratio, self.offset = count, seed, pair_ratio, offset

        self.prev_blur_prob, self.prev_noise_step = prev_blur_prob, prev_noise_step
        self.shard_probs = self.theme_probs = None
        if shard_weights or new_shard_weight != 1:
            sizes = np.array([len(s["prompts"]) for s in sources.shards], dtype=float)
            if shard_weights:
                weights = np.array([float(entry) for entry in shard_weights.split(",")])
                if (weights.shape != sizes.shape or not np.isfinite(weights).all()
                        or (weights < 0).any() or weights.max() <= 0):
                    raise ValueError("Expected one finite nonnegative weight per shard and a positive total")
                sizes *= weights / weights.max()
            else:
                sizes[1:] *= new_shard_weight
            self.shard_probs = sizes / sizes.sum()
        if theme_upweight:
            weights = np.ones(len(sources.keys))
            for entry in theme_upweight.split(","):
                name, value = entry.split(":")
                weight = float(value)
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError(f"Invalid theme weight {entry}")
                weights[sources.keys.index(name)] = weight
            self.theme_probs = weights / weights.sum()

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, self.offset + index])
        data = self.data
        has_prev, action, bucket = 0, 5, 0
        if rng.random() < self.pair_ratio:
            if self.shard_probs is None:
                number = rng.integers(data.ends[-1])
                shard_id = data.ends.searchsorted(number, side="right")
                j = number - (data.ends[shard_id-1] if shard_id else 0)
            else:
                shard_id = rng.choice(len(data.shards), p=self.shard_probs)
                j = rng.integers(len(data.shards[shard_id]["prompts"]))
            shard = data.shards[shard_id]
            canon, target, box, prompt = (shard[key][j] for key in ("z_canon", "z_trans", "player_box", "prompts"))
        else:
            k = rng.choice(len(data.keys), p=self.theme_probs)
            ep, t = rng.choice(data.train_eps), rng.integers(data.latents.shape[2])
            canon, target = data.latents[0, ep, t], data.latents[k, ep, t]
            box = data.meta["player_box"][ep, t]
            prompt = rng.choice(data.variants[k])
            if t and rng.random() < 0.7:
                has_prev, action, bucket = 1, int(data.meta["actions"][ep, t]), int(rng.integers(10))
                prev = data.latents[k, ep, t-1].astype(np.float32)
                if self.prev_blur_prob and rng.random() < self.prev_blur_prob:
                    x = torch.from_numpy(prev)
                    prev = (0.65 * x + 0.35 * F.avg_pool2d(x, 3, 1, 1)).numpy()
                if bucket:
                    prev += rng.standard_normal(prev.shape, dtype=np.float32) * (self.prev_noise_step * bucket)
        if not has_prev:
            prev = np.zeros_like(target, dtype=np.float32)
        clip = self.cache["" if rng.random() < 0.1 else prompt]
        return target.astype(np.float32), canon.astype(np.float32), prev, clip, action, has_prev, bucket, box.astype(np.int64)


def weighted_mse(pred, velocity, boxes, player_weight):
    err = (pred.float() - velocity.float()).square().mean(dim=1)
    x0, y0, x1, y1 = boxes.long()[:, :, None, None].unbind(dim=1)
    x = torch.arange(err.shape[2], device=err.device)[None, None, :]
    y = torch.arange(err.shape[1], device=err.device)[None, :, None]
    inside = (x >= x0-1) & (x < x1+1) & (y >= y0-1) & (y < y1+1)
    weights = 1 + inside * (player_weight - 1)
    return (err * weights).sum() / weights.sum()


def flow_loss(model, batch, player_weight):
    target, canon, prev, clip, action, has_prev, bucket, box = batch
    device, size = target.device, (len(target),)
    mix = torch.rand(size, device=device)
    t = torch.where(mix < 0.6, torch.randn(size, device=device).sigmoid(),
                    torch.where(mix < 0.8, torch.randint(1, 3, size, device=device) / 2,
                                torch.randint(1, 5, size, device=device) / 4)).clamp_min(0.001)
    eps = torch.randn_like(target)
    noisy = target.lerp(eps, t[:, None, None, None])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        prediction = model(noisy, t, canon, prev, clip, action, has_prev, bucket)
    return weighted_mse(prediction, eps - target, box, player_weight)


def load_vae(snapshot):
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.bfloat16)
    weights = torch.load(ROOT / "checkpoints/vae_decoder_pixelart/decoder_fp16.pt",
                         map_location="cpu", weights_only=True)
    for name in ("decoder", "post_quant_conv"):
        getattr(vae, name).load_state_dict(weights[name])
    return vae.eval().requires_grad_(False)


def decode(vae, z):
    frames = []
    for batch in z.split(2):
        rgb = vae.decode(batch.to(vae.dtype) / vae.config.scaling_factor).sample.float()
        if not rgb.isfinite().all():
            raise FloatingPointError("Nonfinite decoded rollout")
        frames.append(((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(frames)


def rollout(model, canon, actions, clip, empty, first_steps, first_cfg, later_cfg, seed):
    generator = torch.Generator(device=canon.device).manual_seed(seed)
    prev = torch.zeros_like(canon[:1])
    frames = []
    for t, current in enumerate(canon.split(1)):
        prev = model.sample_step(current, prev, clip, empty, int(actions[t]) if t else 5, int(t > 0),
                                 2 if t else first_steps, later_cfg if t else first_cfg, generator)
        frames.append(prev)
    return torch.cat(frames)


def structure_scores(frames, canon, meta, ep):
    # Compare local edge magnitudes independently of style brightness or edge polarity.
    def edges(rgb):
        gray = rgb.float().mean(-1)
        return (gray[:, 1:, 1:] - gray[:, :-1, 1:]).abs() + (gray[:, 1:, 1:] - gray[:, 1:, :-1]).abs()

    similarity = F.cosine_similarity(edges(frames).flatten(1), edges(canon).flatten(1)).mean().item()
    error, count = 0., 0
    h, w = frames.shape[1:3]
    # Rendering doubles native camera coordinates. Compare the overlapping world region.
    for i in range(1, len(frames)):
        dx, dy = (2 * (int(meta[k][ep, i]) - int(meta[k][ep, i-1])) for k in ("cam_x", "cam_y"))
        x, y = max(0, -dx), max(0, -dy)
        right, bottom = min(w, w-dx), min(h, h-dy)
        curr = frames[i, y:bottom, x:right].float()
        prior = frames[i-1, y+dy:bottom+dy, x+dx:right+dx].float()
        error += (curr-prior).abs().sum().item()
        count += curr.numel()
    return dict(canonical_edge_cosine=similarity, camera_warped_rgb_mae=error / (255 * count))


def save_grid(path, rows, times):
    width, height, label = 192, 128, 210
    image = Image.new("RGB", (label + width*len(times), 20 + height*len(rows)))
    draw = ImageDraw.Draw(image)
    for j, t in enumerate(times):
        draw.text((label+j*width, 3), f"t={t}")
    for i, (name, frames) in enumerate(rows):
        top = 20 + i*height
        draw.text((4, top+height//2), name)
        for j, t in enumerate(times):
            thumb = Image.fromarray(frames[t].numpy()).resize((width, height), Image.Resampling.NEAREST)
            image.paste(thumb, (label+j*width, top))
    image.save(path)


def link_replace(source, dest):
    if dest.exists() and os.path.samefile(source, dest):
        return
    link = dest.with_suffix(".link")
    link.unlink(missing_ok=True)
    try:
        os.link(source, link)
        link.replace(dest)
    finally:
        link.unlink(missing_ok=True)


def publish(model, directory, step, score, best_score, best_only=False, force_promote=False):
    last, best = (directory / f"translator_{key}.pt" for key in ("last", "best"))
    improved = not best.exists() or score > best_score or force_promote
    out_best = max(score, best_score) if improved else best_score
    extra = dict(step=step, score=score, best_score=out_best)
    if best_only:
        if not improved:
            return out_best, False
        # The compact state stores two bytes per element; allow for archive headers.
        estimate = sum(v.numel() * 2 for v in model.state_dict().values()) + 8 * 1024**2
        reserve = 512 * 1024**2
        if shutil.disk_usage(directory).free < estimate + reserve or shutil.disk_usage("/root").free < reserve:
            raise OSError("Insufficient disk headroom to stage the best checkpoint")
        with TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / best.name
            model.save_checkpoint(staged, extra)
            if shutil.disk_usage(directory).free < reserve:
                raise OSError("Insufficient disk headroom to replace the best checkpoint")
            staged.replace(best)
        return out_best, True
    if best.exists() and last.exists():
        link_replace(best, last)
    model.save_checkpoint(last, extra)
    if improved:
        link_replace(last, best)
    return out_best, improved


@torch.no_grad()
def evaluate(model, ema, optimizer, vae, data, cache, args, step, loss, best):
    ep = 22
    # The last validation publishes EMA weights and exits. Only a continuing
    # training loop needs the live weights and Adam moments restored afterward.
    if step == args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        live = None
    else:
        live = {k: v.cpu() for k, v in model.state_dict().items()}
    try:
        for state in optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].cpu()
        torch.cuda.empty_cache()
        model.load_state_dict(ema)
        model.eval()
        vae.cuda()
        actions = data.meta["actions"][ep]
        def latents(k):
            return torch.from_numpy(data.latents[k, ep, :40].copy()).cuda().float()

        canon = latents(0)
        empty = cache[""].cuda().unsqueeze(0)
        canonical_rgb = decode(vae, canon)
        seen, unseen = {}, {}
        vis = args.out_dir / "train_vis"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = []
            for name in SEEN:
                k = data.keys.index(name)
                target = canonical_rgb if k == 0 else decode(vae, latents(k))
                rows.append((name + " reference", target))
                clip = cache[data.variants[k][2]].cuda().unsqueeze(0)
                for cfg in (1.0, 1.8):
                    pred = decode(vae, rollout(model, canon, actions, clip, empty, 2, cfg, cfg, args.seed))
                    mse = (pred.float() - target.float()).square().mean().item()
                    key = f"{name} cfg={cfg}"
                    seen[key] = 10 * math.log10(255**2 / max(mse, 1e-8))
                    rows.append((key, pred))
            save_grid(vis / f"step_{step:06d}_seen.png", rows, (0, 10, 20, 39))
            rows = [("canonical", canonical_rgb)]
            for name, prompt in UNSEEN.items():
                clip = cache[prompt].cuda().unsqueeze(0)
                pred = decode(vae, rollout(model, canon[:30], actions, clip, empty, 4, 2.8, 1.8, args.seed))
                unseen[name] = structure_scores(pred, canonical_rgb[:30], data.meta, ep)
                rows.append((name, pred))
            save_grid(vis / f"step_{step:06d}_unseen.png", rows, (0, 10, 20, 29))
        score = float(np.mean(list(seen.values())))
        mean_unseen_edge = float(np.mean([v["canonical_edge_cosine"] for v in unseen.values()]))
        best, updated = publish(
            model, args.ckpt_dir, step, score, best, args.save_best_only,
            force_promote=(getattr(args, "allow_unseen_promote", False)
                           and score >= 33.75 and mean_unseen_edge >= 0.475),
        )
        return dict(step=step, loss=loss, seen_psnr_db=seen, mean_seen_psnr_db=score,
                    unseen=unseen, mean_unseen_edge_cosine=mean_unseen_edge,
                    best_psnr_db=best, checkpoint_updated=updated)
    finally:
        vae.cpu()
        if live is not None:
            model.load_state_dict(live)
        torch.cuda.empty_cache()
        for state in optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].cuda()
        model.train()


def lr_factor(step, start, end, warmup):
    if warmup == -1:
        start, warmup = 0, 500
    elapsed = step - start
    if elapsed <= warmup:
        return elapsed / warmup
    progress = (elapsed - warmup) / (end - start - warmup)
    return 0.55 + 0.45 * math.cos(math.pi * progress)


def train(args):
    data = Sources(args.data_dir)
    if 22 not in data.meta["val_eps"] or data.latents.shape[2] < 40:
        raise ValueError("Validation requires a held-out episode 22 with at least 40 frames")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    snapshot = pretrained_snapshot("sd2")
    cache = prompt_cache(args.data_dir, data.prompts, snapshot)
    model = OpenVocabPixelTranslator(snapshot, load_pretrained=not args.resume)
    extra = model.load_checkpoint(args.resume) if args.resume else {}
    start = extra.get("step", 0)
    if start >= args.max_steps:
        raise ValueError("Resume step already reached --max-steps")
    if args.warmup_steps >= args.max_steps - start:
        raise ValueError("Warmup must leave room for cosine decay")
    vae = load_vae(snapshot)
    per_step = args.batch_size * args.grad_accum
    samples = Samples(data, cache, (args.max_steps-start) * per_step, args.seed,
                      args.pair_ratio, start * per_step, new_shard_weight=args.new_shard_weight,
                      shard_weights=args.shard_weights, theme_upweight=args.theme_upweight, prev_blur_prob=args.prev_blur_prob,
                      prev_noise_step=args.prev_noise_step)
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
    # Allocate mutable CPU EMA buffers after the loader workers fork.
    ema = {k: v.float().clone() for k, v in model.state_dict().items()}
    model.cuda().train()
    if args.grad_ckpt:
        model.unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameter_groups(args.lr, args.kv_lr_mult), weight_decay=1e-2, foreach=False)
    rates = [g["lr"] for g in optimizer.param_groups]
    (args.out_dir / "train_vis").mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = args.out_dir / "translator_train_log.json"
    history = json.loads(log.read_text()) if args.resume and log.exists() else []
    history = [row for row in history if row["step"] <= start]
    best_path = args.ckpt_dir / "translator_best.pt"
    best = -math.inf
    if args.resume and best_path.exists() and args.resume.samefile(best_path):
        best = extra.get("best_score", extra["score"])
    elif args.resume and best_path.exists():
        saved = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
        best_extra = saved["extra"]
        best = best_extra.get("best_score", best_extra["score"])
        del saved
    t_log = time.perf_counter()
    last_log_step = start
    for step in range(start+1, args.max_steps+1):
        factor = lr_factor(step, start, args.max_steps, args.warmup_steps)
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate * factor
        if step == start + 1 or step == start + args.warmup_steps:
            print(f"step {step}  lr {args.lr * factor:.8g}  kv_lr {args.lr * args.kv_lr_mult * factor:.8g}", flush=True)
        total = torch.zeros((), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            batch = [x.cuda(non_blocking=True) for x in next(batches)]
            loss = flow_loss(model, batch, args.player_weight) / args.grad_accum
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step == args.max_steps:
            eff_decay = min(0.999 ** 10, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for key, value in model.state_dict().items():
                    ema[key].lerp_(value.detach().cpu().float(), 1.0 - eff_decay)
        if step in (start + 10, start + 20) or step % 100 == 0 or step == args.max_steps:
            dt = max(1e-6, time.perf_counter() - t_log)
            n_st = max(1, step - last_log_step)
            s_per_step = dt / n_st
            samp_per_s = (n_st * per_step) / dt
            vram_gb = torch.cuda.max_memory_reserved() / 1e9
            print(
                f"step {step}  loss {total.item():.6f}  {s_per_step:.2f}s/step  "
                f"lr {args.lr * factor:.8g}  {samp_per_s:.1f} samples/s  vram {vram_gb:.2f}GB",
                flush=True,
            )
            t_log = time.perf_counter()
            last_log_step = step
        if step in (args.early_val_step, args.max_steps) or (step - start) % args.val_every == 0:
            row = evaluate(model, ema, optimizer, vae, data, cache, args, step, total.item(), best)
            best = row["best_psnr_db"]
            history.append(row)
            with TemporaryDirectory(dir=log.parent) as tmp:
                staged = Path(tmp) / log.name
                staged.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
                staged.replace(log)
            print(json.dumps(row), flush=True)


def check_cpu():
    """Exercise the file formats and diffusion wiring without loading training assets."""
    from diffusers import UNet2DConditionModel

    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        keys = [*SEEN, *(f"theme_{i}" for i in range(20))]
        themes = {k: {"variants": {str(i): f"{k} {i}" for i in range(5)}} for k in keys}
        (root / "maps_24").mkdir()
        (root / "maps_24/themes_meta.json").write_text(json.dumps(dict(themes=themes)))
        z = np.empty((24, 2, 3, 4, 32, 48), np.float16)
        for k in range(24):
            for ep in range(2):
                for frame in range(3):
                    z[k, ep, frame].fill(k*3 + ep*100 + frame)
        np.save(root / "traj_latents.npy", z)
        box = np.array([2, 3, 5, 7], np.uint8)
        np.savez(root / "traj_meta.npz", theme_keys=keys, actions=np.ones((2, 3), np.uint8),
                 player_box=np.tile(box, (2, 3, 1)), val_eps=[1])
        for j in range(2):
            np.savez(root / f"open_vocab_pairs_shard{j}.npz", z_canon=z[0, 0, :1],
                     z_trans=z[j+1, 0, :1], prompts=[f"pair{j}"], player_box=box[None])
        data = Sources(root)
        dummy = torch.ones(77, 1024, dtype=torch.float16)
        torch.save({p: dummy if p else torch.zeros_like(dummy) for p in data.prompts}, root / "clip_77_cache.pt")
        cache = prompt_cache(root, data.prompts, None)
        assert len(cache) == 123 + len(UNSEEN) and data.train_eps.tolist() == [0]
        for ratio in (0., 1.):
            dataset = Samples(data, cache, 128, 42, ratio)
            pairs, flags, drops = set(), set(), set()
            for i in range(len(dataset)):
                target, canon, prev, clip, act, flag, bucket, sample_box = dataset[i]
                assert np.array_equal(sample_box, box) and canon.max() < 3
                drops.add(clip[0, 0].item() == 0)
                flags.add(flag)
                if not flag:
                    assert act == 5 and bucket == 0 and not prev.any()
                else:
                    assert act == 1 and 0 <= bucket < 10 and canon.min() > 0
                    assert abs((prev - target + 1).mean()) < 0.025
                if ratio:
                    pairs.add(target[0, 0, 0])
            assert drops == {True, False}
            assert flags == ({0} if ratio else {0, 1})
            if ratio:
                assert pairs == {3, 6}

        weighted = Samples(data, cache, 128, 42, 0., new_shard_weight=2.5,
                           theme_upweight="edo_sakura:3", prev_noise_step=0., prev_blur_prob=1.)
        assert np.allclose(weighted.shard_probs, [1/3.5, 2.5/3.5])
        # Unequal shard sizes distinguish per-example weights from shard probabilities.
        from types import SimpleNamespace
        unequal = SimpleNamespace(shards=[{"prompts": range(n)} for n in (1280, 448, 144)])
        explicit = Samples(unequal, cache, 128, 42, 1., new_shard_weight=4., shard_weights="1.0,2.5,5.0")
        assert np.allclose(explicit.shard_probs, np.array([1280, 1120, 720]) / 3120)
        assert np.isclose(weighted.theme_probs[2], 3/26)
        for i in range(len(weighted)):
            target, _, prev, _, _, flag, _, _ = weighted[i]
            if flag:
                x = torch.from_numpy(target - 1)
                assert torch.allclose(torch.from_numpy(prev), 0.65*x + 0.35*F.avg_pool2d(x, 3, 1, 1))
        assert [round(lr_factor(s, 30000, 35000, 200), 6) for s in (30001, 30200, 35000)] == [.005, 1., .1]

        # Load a real reduced-width Diffusers UNet through the production constructor.
        original = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                                        down_block_types=("CrossAttnDownBlock2D",),
                                        up_block_types=("CrossAttnUpBlock2D",), block_out_channels=(8,),
                                        layers_per_block=1, norm_num_groups=4,
                                        cross_attention_dim=1024, attention_head_dim=2)
        original.save_pretrained(root / "unet")
        model = OpenVocabPixelTranslator(root)
        conv = model.unet.conv_in
        assert model.unet.config.in_channels == 12 and conv.in_channels == 12
        assert torch.equal(conv.weight[:, :4], original.conv_in.weight)
        assert torch.equal(conv.bias, original.conv_in.bias) and conv.weight[:, 4:].count_nonzero() == 0
        groups = model.parameter_groups()
        assigned = {id(p): g["lr"] for g in groups for p in g["params"]}
        assert sum(len(g["params"]) for g in groups) == len(assigned) == len(list(model.parameters()))
        for name, param in model.named_parameters():
            kv = "attn2" in name and (".to_k." in name or ".to_v." in name)
            assert math.isclose(assigned[id(param)], 1e-5 if kv else 1e-4)

        observed = []
        def record(module, args, kwargs):
            observed.append((args[0].detach(), kwargs["encoder_hidden_states"].detach()))
        hook = model.unet.register_forward_pre_hook(record, with_kwargs=True)
        batch = list(next(iter(DataLoader(dataset, batch_size=2))))
        for i in (0, 1, 2):
            batch[i] = batch[i][:, :, :8, :8]
        loss = flow_loss(model, batch, 2.5)
        loss.backward()
        assert loss.isfinite() and model.ctrl_embedder.scale.grad is not None
        clip = dummy.expand(2, -1, -1)
        for scale in (1., 1.8):
            observed.clear()
            result = model.sample_step(batch[1], batch[2], clip, torch.zeros_like(dummy), cfg_scale=scale)
            assert result.shape == batch[0].shape and len(observed) == 2
            for inputs, context in observed:
                size = 2 if scale == 1 else 4
                assert inputs.shape == (size, 12, 8, 8) and context.shape == (size, 80, 1024)
                assert torch.equal(context[-2:, :77], clip)
                if scale > 1:
                    assert torch.equal(inputs[:2], inputs[2:]) and torch.equal(context[:2, 77:], context[2:, 77:])
                    assert not context[:2, :77].any()
        hook.remove()

        err = torch.zeros(2, 4, 32, 48)
        err[0, :, :3, :3] = 2
        err[1, :, -3:, -3:] = 1
        boxes = torch.tensor([[0, 0, 2, 2], [46, 30, 48, 32]], dtype=torch.uint8)
        expected = (4+1)*9*2.5 / (2*32*48 + 18*1.5)
        assert math.isclose(weighted_mse(err, torch.zeros_like(err), boxes, 2.5).item(), expected, rel_tol=1e-6)
        # Two native pixels of motion shift the decoded view by four RGB pixels.
        world = torch.randint(256, (8, 16, 3), dtype=torch.uint8)
        frames = torch.stack((world[:, :12], world[:, 4:]))
        camera = {"cam_x": np.array([[0, 2]]), "cam_y": np.array([[0, 0]])}
        metrics = structure_scores(frames, frames, camera, 0)
        assert metrics["camera_warped_rgb_mae"] == 0
        assert math.isclose(metrics["canonical_edge_cosine"], 1., abs_tol=1e-6)
        save_grid(root / "strip.png", [("canonical", frames)], (0, 1))
        assert (root / "strip.png").stat().st_size > 0

        only = root / "only"
        only.mkdir()
        best = -math.inf
        for step, score, expected_step in [(10, 20., 10), (20, 19., 10), (30, 21., 30)]:
            best, updated = publish(model, only, step, score, best, best_only=True)
            assert updated == (step == expected_step)
            checkpoint, = only.iterdir()
            assert checkpoint.name == "translator_best.pt"
            assert torch.load(checkpoint, weights_only=True)["extra"]["step"] == expected_step
        best, updated = publish(model, only, 40, 20., best, best_only=True, force_promote=True)
        assert updated and best == 21.
        assert torch.load(checkpoint, weights_only=True)["extra"] == dict(step=40, score=20., best_score=21.)
        best, _ = publish(model, root, 10, 20., -math.inf)
        publish(model, root, 20, 19., best)
        restored = OpenVocabPixelTranslator(root, load_pretrained=False)
        for name, step in (("best", 10), ("last", 20)):
            assert restored.load_checkpoint(root / f"translator_{name}.pt")["step"] == step
            for key, value in restored.state_dict().items():
                assert torch.equal(value, model.state_dict()[key].half().float())
        publish(model, root, 30, 21., best)
        assert os.path.samefile(root / "translator_best.pt", root / "translator_last.pt")
    print("CPU checks passed: two shards, trajectory split, text dropout, UNet expansion, K/V rates, "
          "80-token context, CFG, flow backward, padded box loss and fp16 checkpoint rotation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("max-steps", 30000), ("val-every", 2500), ("early-val-step", 500),
                          ("batch-size", 8), ("grad-accum", 4), ("seed", 42), ("warmup-steps", -1)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("lr", 1e-4), ("kv-lr-mult", 0.1), ("pair-ratio", 0.35), ("player-weight", 2.5),
                          ("new-shard-weight", 1.), ("prev-blur-prob", 0.), ("prev-noise-step", .030)):
        parser.add_argument("--" + name, type=float, default=default)
    for name, default in (("data-dir", "data/strategy_c_dataset"), ("out-dir", "outputs/strategy_c"),
                          ("ckpt-dir", "checkpoints/pixel_translator_v3")):
        parser.add_argument("--" + name, type=Path, default=ROOT / default)
    parser.add_argument("--shard-weights", default="", help="Per-example weights in sorted shard order, comma-separated")
    parser.add_argument("--theme-upweight", default="", help="Comma-separated theme:weight entries")
    parser.add_argument("--allow-unseen-promote", action="store_true")
    parser.add_argument("--save-best-only", action="store_true")
    parser.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=Path, nargs="?", const=Path("translator_last.pt"),
                        help="EMA checkpoint path (defaults to translator_last.pt in --ckpt-dir)")
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    if args.check_cpu:
        check_cpu()
        return
    if args.resume == Path("translator_last.pt"):
        args.resume = args.ckpt_dir / args.resume
    if (min(args.max_steps, args.val_every, args.early_val_step, args.batch_size, args.grad_accum) < 1
            or (args.warmup_steps != -1 and args.warmup_steps < 1)
            or not 0 <= args.prev_blur_prob <= 1 or not math.isfinite(args.prev_noise_step)
            or args.prev_noise_step < 0 or not math.isfinite(args.new_shard_weight) or args.new_shard_weight <= 0
            or args.seed < 0 or not 0 <= args.pair_ratio <= 1
            or min(args.lr, args.kv_lr_mult, args.player_weight) <= 0):
        parser.error("Invalid training counts, rates, seed or sampling weights")
    train(args)


if __name__ == "__main__":
    main()
