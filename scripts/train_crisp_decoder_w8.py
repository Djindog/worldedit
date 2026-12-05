"""Fine-tune the Strategy C decoder on crisp Paper Town and nine-town pixel art."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pixel_art_metrics import compute_frame_metrics, score_rollout_vs_original

DECODERS = ROOT / "checkpoints/vae_decoder_pixelart"
DATA = ROOT / "data/strategy_c_dataset"
QA = ROOT / "outputs/wave8"
PARTS = ("decoder", "post_quant_conv")
LATENT = (4, 32, 48)
ROLL_EPISODES, ROLL_STEPS = 4, 30  # Last rollout episode is validation only.
SCORES = ("m1_grid_purity_pct", "m2_edge_crispness_pct", "m3_surface_palette_pct",
          "m4_ortho_pct", "m5_walk_retention_pct", "overall_pixel_art_pct")


def intra_block_2x2_loss(img):
    a, b = img[:, :, 0::2, 0::2], img[:, :, 0::2, 1::2]
    c, d = img[:, :, 1::2, 0::2], img[:, :, 1::2, 1::2]
    return ((a - b).abs() + (a - c).abs() + (b - d).abs() + (c - d).abs()).mean() / 4


def edge_l1_loss(pred, target):
    return (F.l1_loss(pred.diff(dim=-1), target.diff(dim=-1))
            + F.l1_loss(pred.diff(dim=-2), target.diff(dim=-2)))


def native_edge_l1_loss(pred, target):
    rec_nat = F.avg_pool2d(pred, 2, 2)
    tgt_nat = F.avg_pool2d(target, 2, 2)
    loss = pred.sum() * 0.0
    if rec_nat.shape[-1] > 1:
        loss = loss + F.l1_loss(rec_nat.diff(dim=-1), tgt_nat.diff(dim=-1))
    if rec_nat.shape[-2] > 1:
        loss = loss + F.l1_loss(rec_nat.diff(dim=-2), tgt_nat.diff(dim=-2))
    return loss


def flat_native_tv_loss(pred, target):
    rec_nat = F.avg_pool2d(pred, 2, 2)
    tgt_nat = F.avg_pool2d(target, 2, 2)
    loss = pred.sum() * 0.0
    if rec_nat.shape[-1] > 1:
        dx_x = tgt_nat.diff(dim=-1)
        dx_r = rec_nat.diff(dim=-1)
        mask_x = (dx_x.abs().mean(dim=1, keepdim=True) <= 4.0 / 127.5).to(dx_r.dtype)
        loss = loss + (dx_r.abs().mean(dim=1, keepdim=True) * mask_x).sum() / mask_x.sum().clamp_min(1.0)
    if rec_nat.shape[-2] > 1:
        dy_x = tgt_nat.diff(dim=-2)
        dy_r = rec_nat.diff(dim=-2)
        mask_y = (dy_x.abs().mean(dim=1, keepdim=True) <= 4.0 / 127.5).to(dy_r.dtype)
        loss = loss + (dy_r.abs().mean(dim=1, keepdim=True) * mask_y).sum() / mask_y.sum().clamp_min(1.0)
    return loss


def crisp_loss(rec, x, intra_weight=1.00, native_edge_weight=0.50, flat_tv_weight=0.45):
    return (F.l1_loss(rec, x) + 0.35 * F.mse_loss(rec, x)
            + 0.85 * edge_l1_loss(rec, x) + intra_weight * intra_block_2x2_loss(rec)
            + native_edge_weight * native_edge_l1_loss(rec, x) + flat_tv_weight * flat_native_tv_loss(rec, x))


def load_seen(directory):
    from scripts.collect_strategy_c_data import load_maps, trajectories
    from src.tuxemon_sim import PaperTownSimulator

    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    keys, maps = load_maps(directory, sim, check=False)
    episodes, actions = trajectories(sim, 8, 60, np.random.default_rng(8801))
    themes = json.loads((directory / "themes_meta.json").read_text())["themes"]
    prompts = {key: themes[key]["variants"]["detailed"] for key in keys}
    seen = np.empty((len(keys), 8, 60, 256, 384, 3), np.uint8)
    zero_above = np.zeros_like(sim.above_rgba)
    for i, ground in enumerate(maps):
        for ep, states in enumerate(episodes):
            for t, state in enumerate(states):
                seen[i, ep, t] = sim.render(state) if i == 0 else sim.render(state, ground, zero_above)
    return seen, actions, prompts


def load_towns():
    directory = ROOT / "data/sdxl_ortho_lora_dataset"
    records = json.loads((directory / "manifest.json").read_text())
    if len(records) <= 64:
        raise ValueError("Expected nine-town training crops and 64 held-out crops")
    frames = np.empty((len(records), 256, 256, 3), np.uint8)
    for i, record in enumerate(records):
        with Image.open(directory / record["file"]) as image:
            rgb = np.array(image.convert("RGB"))
        ns = int(record.get("native_size", 128))
        native = cv2.resize(rgb, (ns, ns), interpolation=cv2.INTER_NEAREST)
        grid = cv2.resize(native, (2 * ns, 2 * ns), interpolation=cv2.INTER_NEAREST)
        if 2 * ns < 256:
            pad = 256 - 2 * ns
            grid = cv2.copyMakeBorder(grid, 0, pad, 0, pad, cv2.BORDER_REFLECT)
        frames[i] = grid[:256, :256]
    return frames[:-64], frames[-64:]


def normalize(rgb, device):
    return rgb.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 127.5 - 1


@torch.inference_mode()
def build_rollouts(vae, snapshot, checkpoint, seen, actions, prompts, seed):
    from scripts.eval_strategy_c_town_center import encode_prompts
    from scripts.train_strategy_c_translator import rollout
    from src.pixel_translator import OpenVocabPixelTranslator

    # Encode the canonical routes once. rollout() uses the arriving action at t,
    # switch action 5 at t=0, and each sampled latent as the next previous latent.
    device = vae.device
    canon = []
    for route in seen[0, :ROLL_EPISODES, :ROLL_STEPS]:
        chunks = []
        for rgb in torch.from_numpy(route).split(4):
            z = vae.encode(normalize(rgb, device)).latent_dist.mode()
            chunks.append((z * vae.config.scaling_factor).to(torch.bfloat16))
        canon.append(torch.cat(chunks))
    clip = encode_prompts(snapshot, {"": "", **prompts}, device=device)
    model = OpenVocabPixelTranslator(snapshot, load_pretrained=False).to(torch.bfloat16)
    model.load_checkpoint(checkpoint)
    model.eval().requires_grad_(False).to(device)
    # RGB targets are views of seen[theme, ep, t], not another bank of images.
    flow = np.empty((len(prompts), ROLL_EPISODES, ROLL_STEPS, *LATENT), np.float16)
    try:
        for theme, key in enumerate(prompts):
            for ep, route in enumerate(canon):
                cfg = 1.8 if (ep % 2 == 1 and key != "original") else 1.0
                traj = rollout(model, route, actions[ep], clip[key], clip[""], 4, cfg, cfg,
                               seed + theme * ROLL_EPISODES + ep)
                flow[theme, ep] = traj.to(device="cpu", dtype=torch.float16).numpy()
                if not np.isfinite(flow[theme, ep]).all():
                    raise FloatingPointError(f"Nonfinite rollout for {key}, episode {ep}")
    finally:
        del model
    return flow


def aligned_crop(rgb, z, rw):
    rx = rw * 8
    return rgb[:, rx:rx + 256], None if z is None else z[:, :, rw:rw + 32]


def augment_color(rgb, rng):
    # A single lookup table per channel keeps every aligned 2x2 block constant.
    perm = rng.permutation(3)
    gains = rng.uniform(0.75, 1.25, 3)
    offsets = rng.uniform(-24, 24, 3)
    lut = (np.arange(256)[:, None] * gains + offsets).round().clip(0, 255).astype(np.uint8)
    return lut[rgb[..., perm], np.arange(3)]


class TrainingSamples(IterableDataset):
    """Shuffle exact 20-sample quotas on the host, including for small minibatches."""

    def __init__(self, seen, town_train, flow, seed, count, ood_quotas=False):
        self.seen, self.towns, self.flow = seen, town_train, flow
        self.seed, self.count = seed, count
        self.episodes = np.arange(seen.shape[1])
        self.times = np.flatnonzero(np.arange(seen.shape[2]) % 15 != 7)
        self.quota = dict(original=3, seen=7, color=7, town=3)
        if flow is not None:
            if ood_quotas:
                self.quota = dict(original=3, seen=3, color=6, town=4, rollout=4)
            else:
                self.quota = dict(original=3, seen=4, color=4, town=2, rollout=7)
            self.episodes = self.episodes[self.episodes != flow.shape[1] - 1]
            self.roll_times = self.times[self.times < flow.shape[2]]

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        sources = np.repeat(list(self.quota), list(self.quota.values()))
        for i in range(self.count):
            if i % len(sources) == 0:
                rng.shuffle(sources)
            source = str(sources[i % len(sources)])
            z = None
            if source == "town":
                rgb = self.towns[rng.integers(len(self.towns))]
            else:
                # The dedicated original quota is 15% of *all* samples.
                if source == "original":
                    theme = 0
                elif source == "seen":
                    theme = rng.integers(1, len(self.seen))
                else:
                    theme = rng.integers(len(self.seen))
                if source == "rollout":
                    ep = rng.integers(self.flow.shape[1] - 1)
                    t = rng.choice(self.roll_times)
                    z = self.flow[theme, ep, t]
                else:
                    ep = rng.choice(self.episodes)
                    t = rng.choice(self.times)
                rw = int(rng.integers(0, 17))
                rgb, z = aligned_crop(self.seen[theme, ep, t], z, rw)
                if source == "color":
                    rgb = augment_color(rgb, rng)
            yield rgb, z, source


def collate(samples):
    rgbs, latents, sources = zip(*samples)
    flow_z = [z for z in latents if z is not None]
    return (torch.from_numpy(np.stack(rgbs)), torch.tensor([z is not None for z in latents]),
            torch.from_numpy(np.stack(flow_z)) if flow_z else None, sources)


@torch.no_grad()
def prepare_batch(vae, batch, device):
    rgb, flow_mask, flow_z, _ = batch
    x = normalize(rgb, device)
    # Encoder modes are in decoder units. Only the translator uses scaled SD2 units.
    if flow_z is None:
        return x, vae.encode(x).latent_dist.mode()
    z = x.new_empty((len(x), 4, 32, 32))
    mask = flow_mask.to(device)
    z[mask] = flow_z.to(x) / vae.config.scaling_factor
    if not flow_mask.all():
        z[~mask] = vae.encode(x[~mask]).latent_dist.mode()
    return x, z


def perturb_ood_latents(z, sources, prob, generator=None):
    if prob <= 0:
        return z
    z_out = z.clone()
    for i, source in enumerate(sources):
        if source not in ("color", "town"):
            continue
        if torch.rand((), device=z.device, generator=generator).item() < prob:
            alpha = 0.10 + 0.20 * torch.rand((), device=z.device, generator=generator).item()
            sigma = 0.08 * torch.rand((), device=z.device, generator=generator).item()
            eps = torch.randn(z[i].shape, device=z.device, dtype=z.dtype, generator=generator)
            blurred = F.avg_pool2d(z[i:i + 1], 3, stride=1, padding=1)[0]
            z_out[i] = (1.0 - alpha) * z[i] + alpha * blurred + sigma * eps
    return z_out


def decode(vae, z):
    return vae.decoder(vae.post_quant_conv(z))


@torch.inference_mode()
def reconstruct(vae, rgb, flow, device, batch_size):
    """Mean per-frame PSNR on unrounded output, with uint8 frames for pixel metrics."""
    frames, psnr = [], []
    for pos in range(0, len(rgb), batch_size):
        sl = slice(pos, pos + batch_size)
        x = normalize(torch.from_numpy(rgb[sl]), device)
        if flow is None:
            z = vae.encode(x).latent_dist.mode()
        else:
            z = torch.from_numpy(flow[sl]).to(x) / vae.config.scaling_factor
        rec = decode(vae, z)
        if not rec.isfinite().all():
            raise FloatingPointError("Nonfinite validation reconstruction")
        rec = rec.clamp(-1, 1)
        mse = ((rec - x) * 0.5).square().mean((1, 2, 3))
        psnr.extend((-10 * mse.clamp_min(1e-12).log10()).tolist())
        frames.append(((rec + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(frames), psnr


def evaluate(vae, seen, town_val, flow, keys, device, batch_size):
    vae.eval()
    report, examples = {}, {}
    held = np.flatnonzero(np.arange(seen.shape[2]) % 15 == 7)
    groups = [("seen24_crisp", range(seen.shape[1]), held, None)]
    if flow is not None:
        groups.append(("rollout_aligned", [flow.shape[1] - 1], np.arange(flow.shape[2]), flow))
    for name, episodes, times, latents in groups:
        dbs, originals, scores = [], [], []
        for ep in episodes:
            # Compare every theme in this episode to the same raw canonical reference.
            original = compute_frame_metrics(seen[0, ep, times[0]])
            for theme, key in enumerate(keys):
                gt = seen[theme, ep, times]
                z = None if latents is None else latents[theme, ep, times]
                pred, db = reconstruct(vae, gt, z, device, batch_size)
                dbs.extend(db)
                if theme == 0:
                    originals.extend(db)
                score = score_rollout_vs_original(pred, original, eval_ts=range(len(times)))
                scores.append([score[k] for k in SCORES])
                if theme == 1 and ep == episodes[0]:
                    j = len(times) // 2
                    label = f"{name} / {key} / episode {ep} / t={times[j]}"
                    examples[label] = (gt[j].copy(), pred[j].copy())
        report[name + "_val_psnr_db"] = float(np.mean(dbs))
        report[name + "_pixel_art"] = dict(zip(SCORES, np.mean(scores, axis=0).tolist()))
        if latents is None:
            report["original_val_psnr_db"] = float(np.mean(originals))
    _, db = reconstruct(vae, town_val, None, device, batch_size)
    report["nine_town_ood_psnr_db"] = float(np.mean(db))
    return report, examples


def compact_state(vae):
    return {part: {k: v.detach().to(device="cpu", dtype=torch.float16)
                   for k, v in getattr(vae, part).state_dict().items()} for part in PARTS}


def load_parts(vae, weights):
    for part in PARTS:
        getattr(vae, part).load_state_dict(weights[part])


def save_preview(path, before, after, old_name, new_name):
    w, h = 384, 256
    row_height = 24 + h + 192
    image = Image.new("RGB", (3 * w, 24 + len(before) * row_height), "#20242a")
    draw = ImageDraw.Draw(image)
    for col, title in enumerate(("Ground truth", old_name, new_name)):
        draw.text((w * col + 6, 5), title, fill="white")
    for row, (key, (gt, old)) in enumerate(before.items()):
        y = 24 + row * row_height
        draw.text((6, y + 4), key + "   |   center detail at 3x", fill="white")
        for col, rgb in enumerate((gt, old, after[key][1])):
            frame = Image.fromarray(rgb)
            x, top = w * col, y + 24
            image.paste(frame, (x, top))
            box = (128, 96, 256, 160)
            draw.rectangle((x + 127, top + 95, x + 256, top + 160), outline="white")
            image.paste(frame.crop(box).resize((w, 192), Image.Resampling.NEAREST), (x, top + h))
    image.save(path)


def publish(path, qa, weights, metrics, before, after):
    path.parent.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp, TemporaryDirectory(dir=qa) as qa_tmp:
        checkpoint = Path(tmp) / "decoder.pt"
        report = Path(qa_tmp) / "decoder_w8_metrics.json"
        preview = Path(qa_tmp) / "qa_w8_decoder_before_after.png"
        report.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        save_preview(preview, before, after, Path(metrics["init_decoder"]).name, path.name)
        torch.save({**weights, "metrics": metrics}, checkpoint)
        report.replace(qa / report.name)
        preview.replace(qa / preview.name)
        checkpoint.replace(path)


def check_output(args):
    out = args.out_decoder.resolve()
    protected = {args.init_decoder.resolve(), (DECODERS / "decoder_fp16.pt").resolve(),
                 (DECODERS / "decoder_strategy_c_fp16.pt").resolve(), (DATA / "traj_latents.npy").resolve(),
                 (ROOT / "src/object_editor.py").resolve(), (ROOT / "src/global_restyler.py").resolve(),
                 (QA / "decoder_w8_metrics.json").resolve(), (QA / "qa_w8_decoder_before_after.png").resolve()}
    if args.translator_ckpt:
        protected.add(args.translator_ckpt.resolve())
    if out in protected or out.is_relative_to((DATA / "maps_24").resolve()):
        raise ValueError(f"Decoder output would replace a protected input or QA artifact: {out}")


def train(args):
    from diffusers import AutoencoderKL
    from src.paths import pretrained_snapshot

    check_output(args)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    train_rng = torch.Generator(device=device).manual_seed(args.seed)
    seen, actions, prompts = load_seen(args.seen_maps_dir)
    town_train, town_val = load_towns()
    snapshot = pretrained_snapshot("sd2")
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.float32)
    load_parts(vae, torch.load(args.init_decoder, weights_only=True, map_location="cpu"))
    vae.requires_grad_(False).eval().to(device)
    flow = None
    if args.translator_ckpt is not None:
        flow = build_rollouts(vae, snapshot, args.translator_ckpt, seen, actions, prompts, args.seed)
        torch.cuda.empty_cache()
    validation = (vae, seen, town_val, flow, list(prompts), device, args.batch_size)
    before, old_examples = evaluate(*validation)
    print("Before training", json.dumps(before), flush=True)
    for part in PARTS:
        getattr(vae, part).train().requires_grad_(True)
    params = [p for p in vae.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warmup = min(40, max(1, args.steps // 10))

    def lr_multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    dataset = TrainingSamples(seen, town_train, flow, args.seed, args.steps * args.batch_size,
                              ood_quotas=args.ood_quotas)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    counts = Counter()
    for step, batch in enumerate(loader, 1):
        counts.update(batch[-1])
        x, z = prepare_batch(vae, batch, device)
        z = perturb_ood_latents(z, batch[-1], args.latent_deblur_prob, generator=train_rng)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec = decode(vae, z)
        loss = crisp_loss(rec.float(), x, intra_weight=args.intra_weight,
                          native_edge_weight=args.native_edge_weight, flat_tv_weight=args.flat_tv_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            print(f"Step {step}/{args.steps}, loss {loss.item():.5f}", flush=True)
    weights = compact_state(vae)
    load_parts(vae, weights)  # Report the quality of the actual fp16 artifact.
    after, new_examples = evaluate(*validation)
    metrics = dict(before=before, after=after, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                   latent_deblur_prob=args.latent_deblur_prob, ood_quotas=args.ood_quotas,
                   intra_weight=args.intra_weight, native_edge_weight=args.native_edge_weight,
                   flat_tv_weight=args.flat_tv_weight,
                   seed=args.seed, trajectory_seed=8801, init_decoder=str(args.init_decoder),
                   out_decoder=str(args.out_decoder), seen_maps_dir=str(args.seen_maps_dir),
                   translator_ckpt=str(args.translator_ckpt) if flow is not None else None,
                   train_sample_counts=dict(counts), seen_val_times=[7, 22, 37, 52],
                   rollout_val_episode=ROLL_EPISODES - 1 if flow is not None else None,
                   nine_town_val_count=len(town_val), original_target_db=40.5,
                   original_target_met=after["original_val_psnr_db"] >= 40.5)
    publish(args.out_decoder, QA, weights, metrics, old_examples, new_examples)
    print(json.dumps(metrics, indent=2), flush=True)


def check_cpu():
    from types import SimpleNamespace

    torch.set_num_threads(1)
    torch.default_generator.manual_seed(42)
    rng = np.random.default_rng(42)
    # Space palette levels so only identical colors meet the flat-transition threshold.
    native = rng.integers(0, 16, (128, 192, 3), dtype=np.uint8) * 17
    rgb = native.repeat(2, axis=0).repeat(2, axis=1)
    x = normalize(torch.from_numpy(rgb[None]), "cpu")
    blur = F.avg_pool2d(x, 3, stride=1, padding=1)
    assert intra_block_2x2_loss(x).item() == 0 < intra_block_2x2_loss(blur).item()
    assert edge_l1_loss(x, x).item() == 0 < edge_l1_loss(blur, x).item()
    assert native_edge_l1_loss(x, x).item() == 0 < native_edge_l1_loss(blur, x).item()
    assert flat_native_tv_loss(x, x).item() == 0
    assert crisp_loss(x, x).item() == 0
    custom_weights = dict(intra_weight=1.30, native_edge_weight=0.70, flat_tv_weight=0.85)
    assert crisp_loss(x, x, **custom_weights).item() == 0
    custom_loss = crisp_loss(blur.requires_grad_(), x, **custom_weights)
    assert torch.isfinite(custom_loss) and custom_loss.item() > 0
    custom_loss.backward()
    assert blur.grad.isfinite().all() and blur.grad.abs().sum() > 0

    flat = torch.full((1, 3, 16, 16), 0.25)
    noisy = flat.clone()
    noisy[:, :, 4:12:2, 4:8] += 0.01
    noisy.requires_grad_()
    flat_loss = flat_native_tv_loss(noisy, flat)
    assert flat_loss.item() > 0
    flat_loss.backward()
    assert noisy.grad.isfinite().all() and noisy.grad.abs().sum() > 0

    block = torch.tensor([[[[0., 1.], [3., 2.]]]], requires_grad=True)
    zeros = torch.zeros_like(block)
    assert intra_block_2x2_loss(block).item() == 1.5
    assert edge_l1_loss(block, zeros).item() == 3
    assert native_edge_l1_loss(block, zeros).item() == 0
    assert flat_native_tv_loss(block, zeros).item() == 0
    crisp_loss(block, zeros).backward()
    assert block.grad.isfinite().all() and block.grad.abs().sum() > 0

    cols = np.broadcast_to(np.arange(48, dtype=np.float16), LATENT)
    markers = np.broadcast_to(np.repeat(cols[0, 0], 8)[None, :, None], rgb.shape).astype(np.uint8)
    for rw in range(17):
        crop, z = aligned_crop(markers, cols, rw)
        assert crop.shape == (256, 256, 3) and z.shape == (4, 32, 32)
        np.testing.assert_array_equal(crop[::8, ::8, 0], z[0])
        assert z[0, 0, 0] == rw and z[0, -1, -1] == rw + 31

    class TinyVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(scaling_factor=0.25)
            self.encoder = nn.Conv2d(3, 4, 1).requires_grad_(False)
            self.post_quant_conv = nn.Conv2d(4, 4, 1)
            self.decoder = nn.Sequential(nn.Conv2d(4, 3 * 64, 1), nn.PixelShuffle(8))

        def encode(self, x):
            mode = self.encoder(F.avg_pool2d(x, 8))
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mode))

    vae = TinyVAE()
    # Give trainable and held-out frames different colors. A sampled rollout's
    # latent column markers must also survive collating with permuted RGB crops.
    seen = np.broadcast_to(rgb, (2, 4, 23, *rgb.shape)).copy()
    seen[..., 0] = markers[..., 0]
    seen[..., 1] = np.arange(23, dtype=np.uint8)[None, None, :, None, None]
    seen[..., 2] = np.arange(4, dtype=np.uint8)[None, :, None, None, None]
    flow = np.broadcast_to(cols, (2, 4, 23, *LATENT))
    towns = rgb[None, :, :256]
    ood_samples = TrainingSamples(seen, towns, flow, seed=13, count=20, ood_quotas=True)
    assert ood_samples.quota == dict(original=3, seen=3, color=6, town=4, rollout=4)
    assert Counter(source for _, _, source in ood_samples) == ood_samples.quota

    sources = ("original", "color", "seen", "town", "rollout")
    generator = torch.Generator(device="cpu").manual_seed(13)
    z = torch.randn((len(sources), 4, 32, 32), generator=generator)
    assert perturb_ood_latents(z, sources, 0.0, generator=generator) is z
    clean = z.clone()
    perturbed = perturb_ood_latents(z, sources, 1.0, generator=generator)
    assert perturbed.isfinite().all()
    for i, source in enumerate(sources):
        assert torch.equal(perturbed[i], clean[i]) == (source not in ("color", "town"))

    for bank in (None, flow):
        samples = TrainingSamples(seen, towns, bank, seed=13, count=20)
        assert set(samples.times).isdisjoint({7, 22})
        if bank is not None:
            assert 3 not in samples.episodes and set(samples.roll_times).isdisjoint({7, 22})
        counts = Counter()
        for batch in DataLoader(samples, batch_size=6, collate_fn=collate):
            rgbs, mask, stored, sources = batch
            counts.update(sources)
            target, z = prepare_batch(vae, batch, "cpu")
            n = len(sources)
            assert target.shape == (n, 3, 256, 256) and z.shape == (n, 4, 32, 32)
            assert target.device.type == z.device.type == "cpu" and not z.requires_grad
            assert intra_block_2x2_loss(target).item() == 0
            for frame, source in zip(rgbs, sources):
                if source in ("original", "seen", "rollout"):
                    assert int(frame[0, 0, 1]) % 15 != 7
                    if bank is not None:
                        assert int(frame[0, 0, 2]) != 3
            torch.testing.assert_close(z[~mask], vae.encode(target[~mask]).latent_dist.mode())
            if stored is not None:
                torch.testing.assert_close(z[mask] * vae.config.scaling_factor, stored.float())
                torch.testing.assert_close(rgbs[mask][:, ::8, ::8, 0].float(), stored[:, 0].float())
        assert counts == samples.quota
    # Exercise a batch consisting entirely of rollout samples as well.
    all_flow = collate([(markers[:, :256], cols[:, :, :32], "rollout")])
    _, z = prepare_batch(vae, all_flow, "cpu")
    torch.testing.assert_close(z[0] * vae.config.scaling_factor, all_flow[2][0].float())

    validation = (vae, seen[:, :2], towns, flow[:, :2, :2], ["original", "theme"], "cpu", 2)
    before, old = evaluate(*validation)
    rec = decode(vae, z)
    loss = crisp_loss(rec, normalize(all_flow[0], "cpu"))
    loss.backward()
    with torch.no_grad():
        for p in vae.parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
                p.add_(p.grad, alpha=-0.001)
            else:
                assert p.grad is None
    weights = compact_state(vae)
    load_parts(vae, weights)
    after, new = evaluate(*validation)
    assert set(after["seen24_crisp_pixel_art"]) == set(after["rollout_aligned_pixel_art"]) == set(SCORES)
    assert len(old) == len(new) == 2
    metrics = dict(init_decoder="old.pt", before=before, after=after)
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "checkpoints/new.pt"
        qa = Path(tmp) / "wave8"
        publish(out, qa, weights, metrics, old, new)
        saved = torch.load(out, map_location="cpu", weights_only=True)
        assert saved["metrics"] == json.loads((qa / "decoder_w8_metrics.json").read_text()) == metrics
        assert set(saved) == {*PARTS, "metrics"}
        assert all(v.dtype == torch.float16 for part in PARTS for v in saved[part].values())
        restored = TinyVAE()
        load_parts(restored, saved)
        torch.testing.assert_close(decode(vae, z), decode(restored, z), rtol=0, atol=0)
        with Image.open(qa / "qa_w8_decoder_before_after.png") as preview:
            preview.verify()
    print("CPU check passed. Losses, all 17 crop offsets, sample mixes, OOD perturbations, latent scaling, "
          "mock decoder gradients, validation metrics, QA image and atomic fp16 reload verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-decoder", type=Path, default=DECODERS / "decoder_strategy_c_fp16.pt")
    parser.add_argument("--out-decoder", type=Path, default=DECODERS / "decoder_strategy_c_w8_fp16.pt")
    parser.add_argument("--seen-maps-dir", type=Path, default=DATA / "maps_24_crisp_w8")
    parser.add_argument("--translator-ckpt", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latent-deblur-prob", type=float, default=0.0)
    parser.add_argument("--ood-quotas", action="store_true")
    parser.add_argument("--intra-weight", type=float, default=1.00)
    parser.add_argument("--native-edge-weight", type=float, default=0.50)
    parser.add_argument("--flat-tv-weight", type=float, default=0.45)
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.latent_deblur_prob) or not 0.0 <= args.latent_deblur_prob <= 1.0:
        parser.error("--latent-deblur-prob must be finite and in [0.0, 1.0]")
    for name in ("intra_weight", "native_edge_weight", "flat_tv_weight"):
        weight = getattr(args, name)
        if not math.isfinite(weight) or weight < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.check_cpu:
        check_cpu()
        return
    if min(args.steps, args.batch_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--steps, --batch-size and --lr must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
