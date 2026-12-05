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
from src.unseen_benchmarks import UNSEEN_W8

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
    def __init__(self, directory, traj_latents_name="traj_latents.npy"):
        self.latents = np.load(directory / traj_latents_name, mmap_mode="r")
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
        self.fullmaps = []
        for path in sorted(directory.glob("open_vocab_fullmaps_*.npz")):
            fm = archive(path)
            if fm["prompts"].ndim != 2 or fm["actions"].ndim != 2:
                raise ValueError(f"Expected fullmap prompt and action matrices in {path}")
            worlds, variants = fm["prompts"].shape
            episodes, frames = fm["actions"].shape
            indices = fm["traj_idx"]
            if (min(worlds, variants, episodes, frames) <= 0
                    or fm["z_canon"].shape != (episodes, frames, *shape)
                    or fm["z_trans"].shape != (worlds, frames, *shape)
                    or fm["player_box"].shape != (episodes, frames, 4)
                    or indices.shape != (worlds,) or not np.issubdtype(indices.dtype, np.integer)
                    or indices.min() < 0 or indices.max() >= episodes):
                raise ValueError(f"Misaligned fullmap arrays in {path}")
            self.fullmaps.append(fm)
            training.update(map(str, fm["prompts"].flat))
        if not self.shards or training.intersection(UNSEEN.values()) or training.intersection(UNSEEN_W8.values()):
            raise ValueError("Expected pair shards disjoint from the held-out prompts")
        self.ends = np.cumsum([len(s["prompts"]) for s in self.shards])
        self.fullmap_ends = (np.cumsum([len(fm["prompts"]) for fm in self.fullmaps])
                             if self.fullmaps else np.zeros(0, dtype=np.int64))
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
                 fullmap_ratio=0.0, new_shard_weight=1., shard_weights="", theme_upweight="",
                 prev_blur_prob=0., prev_noise_step=0.030, fullmap_prev_prob: float = 0.7,
                 seen_prev_prob: float = 0.7, prev_drop_prob: float = 0.0):
        self.data, self.cache = sources, cache
        self.count, self.seed, self.pair_ratio, self.offset = count, seed, pair_ratio, offset
        self.fullmap_ratio = fullmap_ratio
        if fullmap_ratio > 0 and not sources.fullmaps:
            raise ValueError("fullmap_ratio > 0 requires open_vocab_fullmaps_*.npz")

        self.prev_blur_prob, self.prev_noise_step = prev_blur_prob, prev_noise_step
        if not all(0.0 <= p <= 1.0 for p in (fullmap_prev_prob, seen_prev_prob, prev_drop_prob)):
            raise ValueError("Previous-frame probabilities must be in [0, 1]")
        self.fullmap_prev_prob = fullmap_prev_prob
        self.seen_prev_prob = seen_prev_prob
        self.prev_drop_prob = prev_drop_prob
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
        u = rng.random()
        if u < self.fullmap_ratio:
            number = rng.integers(data.fullmap_ends[-1])
            fm_id = data.fullmap_ends.searchsorted(number, side="right")
            fm = data.fullmaps[fm_id]
            w = number - (data.fullmap_ends[fm_id - 1] if fm_id else 0)
            t = int(rng.integers(fm["z_trans"].shape[1]))
            ti = int(fm["traj_idx"][w])
            canon, target, box = fm["z_canon"][ti, t], fm["z_trans"][w, t], fm["player_box"][ti, t]
            prompt = str(fm["prompts"][w, int(rng.integers(fm["prompts"].shape[1]))])
            if t and rng.random() < self.fullmap_prev_prob:
                has_prev, action, bucket = 1, int(fm["actions"][ti, t]), int(rng.integers(10))
                prev = fm["z_trans"][w, t - 1].astype(np.float32)
        elif u < self.fullmap_ratio + self.pair_ratio:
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
            if t and rng.random() < self.seen_prev_prob:
                has_prev, action, bucket = 1, int(data.meta["actions"][ep, t]), int(rng.integers(10))
                prev = data.latents[k, ep, t-1].astype(np.float32)
        if has_prev:
            if self.prev_blur_prob and rng.random() < self.prev_blur_prob:
                x = torch.from_numpy(prev)
                if self.prev_drop_prob > 0:
                    prev = (0.50 * x + 0.50 * F.avg_pool2d(x, 3, 1, 1)).numpy()
                else:
                    prev = (0.65 * x + 0.35 * F.avg_pool2d(x, 3, 1, 1)).numpy()
            if bucket:
                prev += rng.standard_normal(prev.shape, dtype=np.float32) * (self.prev_noise_step * bucket)
            # Mask last so blur and noise cannot refill dropped blocks.
            if self.prev_drop_prob and rng.random() < self.prev_drop_prob:
                h, w = prev.shape[-2:]
                keep = rng.random((1, max(1, h // 4), max(1, w // 4))) < 0.70
                mask = torch.from_numpy(keep).float().unsqueeze(0)
                prev *= F.interpolate(mask, size=(h, w), mode="nearest")[0].numpy()
        else:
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


def intra_block_2x2_loss(img: torch.Tensor) -> torch.Tensor:
    a, b = img[..., 0::2, 0::2], img[..., 0::2, 1::2]
    c, d = img[..., 1::2, 0::2], img[..., 1::2, 1::2]
    return ((a - b).abs() + (a - c).abs() + (b - d).abs() + (c - d).abs()).mean() / 4


def flow_loss(model, batch, player_weight, *, lat_edge_weight=0.0, rgb_edge_weight=0.0,
              grid_purity_weight=0.0, vae=None):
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
    loss = weighted_mse(prediction, eps - target, box, player_weight)
    use_rgb_vae = (rgb_edge_weight > 0 or grid_purity_weight > 0) and vae is not None
    if lat_edge_weight == 0 and not use_rgb_vae:
        return loss
    z_hat = noisy.float() - t[:, None, None, None].float() * prediction.float()
    if lat_edge_weight > 0:
        w_t = (1.0 - t).clamp(min=0.10)[:, None, None, None].float()
        dx = z_hat.diff(dim=-1) - target.float().diff(dim=-1)
        dy = z_hat.diff(dim=-2) - target.float().diff(dim=-2)
        loss = loss + lat_edge_weight * ((w_t * dx.abs()).mean() + (w_t * dy.abs()).mean())
    if not use_rgb_vae:
        return loss
    sel = torch.nonzero(t <= 0.55, as_tuple=False).flatten()[:2]
    if not len(sel):
        return loss
    h_lat, w_lat = z_hat.shape[-2:]
    ch, cw = min(16, h_lat), min(24, w_lat)
    rh = torch.randint(h_lat - ch + 1, ()).item()
    rw = torch.randint(w_lat - cw + 1, ()).item()
    crop = (sel, slice(None), slice(rh, rh + ch), slice(rw, rw + cw))
    scale = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.18215))
    vae_dtype = next(vae.post_quant_conv.parameters()).dtype

    def decode_crop(latents):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return vae.decoder(vae.post_quant_conv((latents[crop] / scale).to(vae_dtype))).float()

    pred_rgb = decode_crop(z_hat)
    if rgb_edge_weight > 0:
        with torch.no_grad():
            tgt_rgb = decode_crop(target)
        l_rgb = (F.l1_loss(pred_rgb.diff(dim=-1), tgt_rgb.diff(dim=-1))
                 + F.l1_loss(pred_rgb.diff(dim=-2), tgt_rgb.diff(dim=-2))
                 + 0.25 * F.l1_loss(pred_rgb, tgt_rgb))
        loss = loss + rgb_edge_weight * l_rgb
    if grid_purity_weight > 0:
        loss = loss + grid_purity_weight * intra_block_2x2_loss(pred_rgb)
    return loss


def load_vae(snapshot, decoder_ckpt):
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.bfloat16)
    weights = torch.load(decoder_ckpt, map_location="cpu", weights_only=True)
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


def promotion_metric(args):
    if args.promote_by_unseen:
        return "unseen_composite"
    return "unseen_floor_override" if args.allow_unseen_promote else "seen_psnr"


def initial_best(best_path, resume, resume_extra, target_metric):
    if not resume or not best_path.exists():
        return -math.inf
    if resume.samefile(best_path):
        best_extra = resume_extra
    else:
        best_extra = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)["extra"]
    expected_metric = "unseen_composite" if target_metric == "unseen_composite" else "seen_psnr"
    if best_extra.get("promote_metric", "seen_psnr") != expected_metric:
        return -math.inf
    return best_extra.get("best_score", best_extra.get("score", -math.inf))


def publish(model, directory, step, score, best_score, best_only=False, force_promote=False, *,
            eligible=True, promote_metric="seen_psnr", metrics=None):
    last, best = (directory / f"translator_{key}.pt" for key in ("last", "best"))
    improved = eligible and (not best.exists() or score > best_score or force_promote)
    out_best = max(score, best_score) if improved else best_score
    extra = dict(step=step, score=score, best_score=None if out_best == -math.inf else out_best,
                 promote_metric=promote_metric)
    if metrics:
        extra.update(metrics)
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


def publish_evaluation(model, args, step, loss, best, seen, unseen):
    mean_seen_psnr = float(np.mean(list(seen.values())))
    mean_unseen_edge = float(np.mean([v["canonical_edge_cosine"] for v in unseen.values()]))
    mean_unseen_warped_mae = float(np.mean([v["camera_warped_rgb_mae"] for v in unseen.values()]))
    metrics = dict(mean_unseen_warped_mae=mean_unseen_warped_mae,
                   mean_unseen_lap_var_t0=float(np.mean([v["lap_var_t0"] for v in unseen.values()])),
                   mean_unseen_lap_var_t16=float(np.mean([v["lap_var_t16"] for v in unseen.values()])))
    promote_metric = promotion_metric(args)
    score = mean_seen_psnr
    eligible = True
    if args.promote_by_unseen:
        score = mean_unseen_edge - 2.0 * mean_unseen_warped_mae
        eligible = mean_seen_psnr >= args.seen_floor
    best, updated = publish(
        model, args.ckpt_dir, step, score, best, args.save_best_only,
        eligible=eligible, promote_metric=promote_metric, metrics=metrics,
        force_promote=(promote_metric == "unseen_floor_override"
                       and mean_seen_psnr >= 33.75 and mean_unseen_edge >= 0.475),
    )
    return dict(step=step, loss=loss, seen_psnr_db=seen, mean_seen_psnr_db=mean_seen_psnr,
                unseen=unseen, mean_unseen_edge_cosine=mean_unseen_edge,
                promote_metric=promote_metric, score=score, eligible=eligible,
                best_score=None if best == -math.inf else best,
                best_psnr_db=None if args.promote_by_unseen else best, checkpoint_updated=updated, **metrics)


def laplacian_variance(frame):
    import cv2

    gray = cv2.cvtColor(frame.numpy(), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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
                for t in (0, 16):
                    unseen[name][f"lap_var_t{t}"] = laplacian_variance(pred[t])
                rows.append((name, pred))
            save_grid(vis / f"step_{step:06d}_unseen.png", rows, (0, 10, 20, 29))
        return publish_evaluation(model, args, step, loss, best, seen, unseen)
    finally:
        vae.cpu()
        use_rgb_vae = args.rgb_edge_weight > 0 or args.grid_purity_weight > 0
        if use_rgb_vae:
            vae.post_quant_conv.cuda()
            vae.decoder.cuda()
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
    data = Sources(args.data_dir, args.traj_latents)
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
    vae = load_vae(snapshot, args.decoder_ckpt)
    per_step = args.batch_size * args.grad_accum
    samples = Samples(data, cache, (args.max_steps-start) * per_step, args.seed,
                      args.pair_ratio, start * per_step, fullmap_ratio=args.fullmap_ratio,
                      new_shard_weight=args.new_shard_weight,
                      shard_weights=args.shard_weights, theme_upweight=args.theme_upweight,
                      prev_blur_prob=args.prev_blur_prob, prev_noise_step=args.prev_noise_step,
                      fullmap_prev_prob=args.fullmap_prev_prob, seen_prev_prob=args.seen_prev_prob,
                      prev_drop_prob=args.prev_drop_prob)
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
    use_rgb_vae = args.rgb_edge_weight > 0 or args.grid_purity_weight > 0
    if use_rgb_vae:
        vae.post_quant_conv.cuda()
        vae.decoder.cuda()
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
    target_metric = promotion_metric(args)
    best = initial_best(best_path, args.resume, extra, target_metric)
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
        for accum_idx in range(args.grad_accum):
            batch = [x.cuda(non_blocking=True) for x in next(batches)]
            # The decoded losses occur once per step, so undo their accumulation divisor.
            if use_rgb_vae and accum_idx == 0:
                vae_arg = vae
                rgb_w = args.rgb_edge_weight * args.grad_accum
                grid_w = args.grid_purity_weight * args.grad_accum
            else:
                vae_arg = None
                rgb_w = grid_w = 0.0
            loss = flow_loss(model, batch, args.player_weight, lat_edge_weight=args.lat_edge_weight,
                             rgb_edge_weight=rgb_w, grid_purity_weight=grid_w, vae=vae_arg) / args.grad_accum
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
            best = row["best_score"] if row["best_score"] is not None else -math.inf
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

        try:
            Samples(data, cache, 1, 42, 0., fullmap_ratio=1.)
        except ValueError as exc:
            assert str(exc) == "fullmap_ratio > 0 requires open_vocab_fullmaps_*.npz"
        else:
            raise AssertionError("Missing fullmap archive was accepted")

        fm_prompts = np.array([["map A", "world A"], ["map B", "world B"]])
        fm_actions = np.array([[0, 1, 2], [2, 3, 4]])
        fm_boxes = np.stack([np.tile(box + ep, (3, 1)) for ep in range(2)])
        np.savez(root / "open_vocab_fullmaps_test.npz", z_canon=z[0], z_trans=z[1:3, 0],
                 traj_idx=[1, 0], actions=fm_actions, player_box=fm_boxes, prompts=fm_prompts)
        crisp = "traj_latents_crisp_w8.npy"
        np.save(root / crisp, z + 1)
        fm_data = Sources(root, crisp)
        assert isinstance(fm_data.latents, np.memmap) and fm_data.latents[0, 0, 0, 0, 0, 0] == 1
        assert fm_data.fullmap_ends.tolist() == [2]
        for j, p in enumerate(fm_prompts.flat):
            cache[str(p)] = torch.full_like(dummy, j + 2)
        torch.save(cache, root / "clip_77_cache.pt")
        fm_cache = prompt_cache(root, fm_data.prompts, None)
        fm_samples = Samples(fm_data, fm_cache, 128, 42, 0., fullmap_ratio=1.,
                             prev_blur_prob=1., prev_noise_step=.03)
        flags, variants, noisy_buckets = set(), set(), set()
        for i in range(len(fm_samples)):
            target, canon, prev, clip, act, flag, bucket, sample_box = fm_samples[i]
            world, frame = divmod(int(target[0, 0, 0]) - 3, 3)
            ep = 1 - world
            assert np.array_equal(canon, z[0, ep, frame]) and np.array_equal(sample_box, fm_boxes[ep, frame])
            variant = int(clip[0, 0])
            if variant:
                assert variant in (2 + 2 * world, 3 + 2 * world)
            variants.add(variant)
            flags.add(flag)
            if flag:
                assert frame > 0 and act == fm_actions[ep, frame] and 0 <= bucket < 10
                x = torch.from_numpy(target - 1)
                blur = (0.65 * x + 0.35 * F.avg_pool2d(x, 3, 1, 1)).numpy()
                if bucket:
                    noise = (prev - blur) / (.03 * bucket)
                    assert abs(noise.mean()) < .06 and abs(noise.std() - 1) < .06
                else:
                    assert np.array_equal(prev, blur)
                noisy_buckets.add(bucket)
            else:
                assert act == 5 and bucket == 0 and not prev.any()
        assert flags == {0, 1} and variants == {0, 2, 3, 4, 5} and 0 in noisy_buckets and max(noisy_buckets) > 0

        for fullmap_ratio in (0., 1.):
            augmented = Samples(fm_data, fm_cache, 32, 42, 0., fullmap_ratio=fullmap_ratio,
                                fullmap_prev_prob=fullmap_ratio, seen_prev_prob=1. - fullmap_ratio,
                                prev_drop_prob=1., prev_blur_prob=1., prev_noise_step=0.)
            no_prev = Samples(fm_data, fm_cache, 32, 42, 0., fullmap_ratio=fullmap_ratio,
                              fullmap_prev_prob=1. - fullmap_ratio, seen_prev_prob=fullmap_ratio)
            kept_blocks = []
            for i in range(len(augmented)):
                assert no_prev[i][5] == 0
                target, canon, prev, _, act, flag, _, _ = augmented[i]
                assert all(a.shape == (4, 32, 48) and np.isfinite(a).all() for a in (target, canon, prev))
                if fullmap_ratio:
                    world, frame = divmod(int(target[0, 0, 0]) - 3, 3)
                    expected_action = fm_actions[1 - world, frame]
                else:
                    frame = int(canon[0, 0, 0]) - 1
                    expected_action = 1
                assert flag == int(frame > 0) and act == (expected_action if flag else 5)
                if flag:
                    # The fixture has strictly positive previous frames, constant within each channel.
                    keep = prev[0, ::4, ::4] != 0
                    kept_blocks.append(keep)
                    mask = keep.repeat(4, axis=0).repeat(4, axis=1)
                    x = torch.from_numpy(target - 1)
                    blurred = (0.50 * x + 0.50 * F.avg_pool2d(x, 3, 1, 1)).numpy()
                    assert np.array_equal(prev, blurred * mask)
            assert kept_blocks and 0.65 < np.mean(kept_blocks) < 0.75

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
        blocks = torch.tensor([[[[0., 10.], [20., 30.]]]]).repeat_interleave(2, -2).repeat_interleave(2, -1)
        assert intra_block_2x2_loss(blocks).item() == 0
        blocks[0, 0, :2, :2] = torch.tensor([[0., 3.], [9., 5.]])
        assert intra_block_2x2_loss(blocks).item() == (3 + 9 + 2 + 4) / 16
        mock_vae = SimpleNamespace(post_quant_conv=torch.nn.Conv2d(4, 4, 1).requires_grad_(False),
                                   decoder=torch.nn.Conv2d(4, 3, 1).requires_grad_(False))
        decoded = []
        def record_crop(module, inputs, output):
            decoded.append(output)
            if output.requires_grad:
                output.retain_grad()
        crop_hook = mock_vae.decoder.register_forward_hook(record_crop)
        edge_batch = list(next(iter(DataLoader(dataset, batch_size=4))))
        for rgb_w, grid_w in ((.08, 0.), (0., .25), (.08, .25)):
            torch.default_generator.manual_seed(42)
            model.zero_grad(set_to_none=True)
            decoded.clear()
            loss = flow_loss(model, edge_batch, 2.5, lat_edge_weight=.15, rgb_edge_weight=rgb_w,
                             grid_purity_weight=grid_w, vae=mock_vae)
            assert len(decoded) == (2 if rgb_w else 1)
            pred_crop = decoded[0]
            assert 1 <= len(pred_crop) <= 2 and pred_crop.shape[1:] == (3, 16, 24)
            if rgb_w:
                assert not decoded[1].requires_grad
            assert loss.isfinite()
            loss.backward()
            assert pred_crop.grad.isfinite().all() and pred_crop.grad.abs().sum() > 0
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        crop_hook.remove()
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
        assert laplacian_variance(frames[0]) > 0 and laplacian_variance(torch.zeros_like(frames[0])) == 0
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
        assert torch.load(checkpoint, weights_only=True)["extra"] == dict(step=40, score=20., best_score=21.,
                                                                        promote_metric="seen_psnr")
        best, _ = publish(model, root, 10, 20., -math.inf)
        publish(model, root, 20, 19., best)
        restored = OpenVocabPixelTranslator(root, load_pretrained=False)
        for name, step in (("best", 10), ("last", 20)):
            assert restored.load_checkpoint(root / f"translator_{name}.pt")["step"] == step
            for key, value in restored.state_dict().items():
                assert torch.equal(value, model.state_dict()[key].half().float())
        publish(model, root, 30, 21., best)
        assert os.path.samefile(root / "translator_best.pt", root / "translator_last.pt")
        staging = root / "staging"
        staging.mkdir()
        best_path = staging / "translator_best.pt"
        last_path = staging / "translator_last.pt"
        resume = root / "translator_best.pt"
        metric = "unseen_composite"
        assert initial_best(best_path, resume, {"score": 21.}, metric) == -math.inf
        assert initial_best(resume, resume, {"score": 21.}, metric) == -math.inf
        assert initial_best(resume, resume, {"score": 21.}, "unseen_floor_override") == 21.
        args = SimpleNamespace(promote_by_unseen=True, allow_unseen_promote=True, seen_floor=32.5,
                               save_best_only=False, ckpt_dir=staging)
        unseen = {name: dict(canonical_edge_cosine=.75, camera_warped_rgb_mae=i / 32,
                             lap_var_t0=i, lap_var_t16=2*i) for i, name in enumerate(UNSEEN)}
        row = publish_evaluation(model, args, 31, 1., -math.inf, {"seen": 32.49}, unseen)
        assert not row["eligible"] and not row["checkpoint_updated"] and not best_path.exists()
        assert row["best_score"] is None and json.dumps(row, allow_nan=False)
        last_extra = torch.load(last_path, weights_only=True)["extra"]
        for key in ("score", "best_score", "promote_metric", "mean_unseen_warped_mae",
                    "mean_unseen_lap_var_t0", "mean_unseen_lap_var_t16"):
            assert last_extra[key] == row[key]
        assert row["promote_metric"] == metric and row["mean_unseen_warped_mae"] == .125
        assert row["mean_unseen_lap_var_t0"] == 4. and row["mean_unseen_lap_var_t16"] == 8.
        row = publish_evaluation(model, args, 32, 1., -math.inf, {"seen": 32.5}, unseen)
        best = row["best_score"]
        assert best == .5 and row["checkpoint_updated"] and initial_best(best_path, resume, {}, metric) == best
        assert initial_best(best_path, resume, {}, "seen_psnr") == -math.inf
        for scores in unseen.values():
            scores["canonical_edge_cosine"] = 1.
        for best_only in (True, False):
            args.save_best_only = best_only
            row = publish_evaluation(model, args, 33, 1., best, {"seen": 32.49}, unseen)
            assert row["score"] > best and row["best_score"] == best and not row["checkpoint_updated"]
            assert torch.load(best_path, weights_only=True)["extra"]["step"] == 32
            assert torch.load(last_path, weights_only=True)["extra"]["step"] == (32 if best_only else 33)
    print("CPU checks passed, including fullmap sampling and augmentation, latent and RGB edge gradients, "
          "2x2 grid purity gradients, "
          "and metric-aware checkpoint rotation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("max-steps", 30000), ("val-every", 2500), ("early-val-step", 500),
                          ("batch-size", 8), ("grad-accum", 4), ("seed", 42), ("warmup-steps", -1)):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (("lr", 1e-4), ("kv-lr-mult", 0.1), ("pair-ratio", 0.35), ("player-weight", 2.5),
                          ("new-shard-weight", 1.), ("prev-blur-prob", 0.), ("prev-noise-step", .030),
                          ("fullmap-prev-prob", 0.7), ("seen-prev-prob", 0.7), ("prev-drop-prob", 0.0),
                          ("fullmap-ratio", 0.0), ("lat-edge-weight", 0.0), ("rgb-edge-weight", 0.0),
                          ("grid-purity-weight", 0.0), ("seen-floor", 32.5)):
        parser.add_argument("--" + name, type=float, default=default)
    for name, default in (("data-dir", "data/strategy_c_dataset"), ("out-dir", "outputs/strategy_c"),
                          ("ckpt-dir", "checkpoints/pixel_translator_v3"),
                          ("decoder-ckpt", "checkpoints/vae_decoder_pixelart/decoder_strategy_c_fp16.pt")):
        parser.add_argument("--" + name, type=Path, default=ROOT / default)
    parser.add_argument("--traj-latents", type=str, default="traj_latents.npy")
    parser.add_argument("--shard-weights", default="", help="Per-example weights in sorted shard order, comma-separated")
    parser.add_argument("--theme-upweight", default="", help="Comma-separated theme:weight entries")
    parser.add_argument("--allow-unseen-promote", action="store_true")
    parser.add_argument("--promote-by-unseen", action="store_true")
    parser.add_argument("--save-best-only", action="store_true")
    parser.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=Path, nargs="?", const=Path("translator_last.pt"),
                        help="EMA checkpoint path (defaults to translator_last.pt in --ckpt-dir)")
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    for name in ("fullmap_prev_prob", "seen_prev_prob", "prev_drop_prob"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if not math.isfinite(args.grid_purity_weight) or args.grid_purity_weight < 0:
        parser.error("--grid-purity-weight must be finite and >= 0")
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
            or args.fullmap_ratio < 0 or not 0 <= args.pair_ratio + args.fullmap_ratio <= 1
            or not all(math.isfinite(w) and w >= 0 for w in (args.lat_edge_weight, args.rgb_edge_weight))
            or min(args.lr, args.kv_lr_mult, args.player_weight) <= 0):
        parser.error("Invalid training counts, rates, seed or sampling weights")
    train(args)


if __name__ == "__main__":
    main()
