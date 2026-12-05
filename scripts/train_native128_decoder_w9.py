"""Train the Wave 9 native-grid SD2 decoder and validate its compact checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_crisp_decoder_w8 import (
    DATA, DECODERS, PARTS, ROLL_EPISODES, SCORES, TrainingSamples, build_rollouts, collate,
    compact_state, load_parts, load_seen, load_towns, normalize, prepare_batch, save_preview,
)
from src.native_pixel_decoder import (
    NATIVE_128_FORMAT, NativePixelGridHead, decode_pixelart, decode_pixelart_native_128,
    load_pixelart_decoder, trainable_native_128_params,
)
from src.pixel_art_metrics import compute_frame_metrics, score_rollout_vs_original

QA_W9 = ROOT / "outputs/wave9"
REPORT = "decoder_w9_native128_metrics.json"
PREVIEW = "qa_w9_native128_before_after.png"


def native_edge_l1(pred_nat, target_nat):
    loss = pred_nat.sum() * 0.0
    for axis in (-1, -2):
        if pred_nat.shape[axis] > 1:
            loss = loss + F.l1_loss(pred_nat.diff(dim=axis), target_nat.diff(dim=axis))
    return loss


def flat_multiscale_tv_loss(pred_nat, target_nat, offsets=(1, 2, 4), weights=(0.50, 0.30, 0.20)):
    loss = pred_nat.sum() * 0.0
    for d, weight in zip(offsets, weights):
        for axis in (-1, -2):
            if pred_nat.shape[axis] > d:
                pred = pred_nat.transpose(axis, -1)
                target = target_nat.transpose(axis, -1)
                mask = (target[..., d:] - target[..., :-d]).abs().mean(dim=1, keepdim=True) <= 4.0 / 127.5
                delta = (pred[..., d:] - pred[..., :-d]).abs().mean(dim=1, keepdim=True)
                loss = loss + weight * (mask * delta).sum() / mask.sum().clamp_min(1)
    return loss


def native_crisp_loss(rec_nat, x_nat, edge_weight=1.00, flat_tv_weight=0.55):
    return (F.l1_loss(rec_nat, x_nat) + 0.35 * F.mse_loss(rec_nat, x_nat)
            + edge_weight * native_edge_l1(rec_nat, x_nat)
            + flat_tv_weight * flat_multiscale_tv_loss(rec_nat, x_nat))


def perturb_ood_latents_gentle(z, sources, prob, generator):
    if prob <= 0:
        return z
    result = z.clone()
    for i, source in enumerate(sources):
        if source in ("color", "town") and torch.rand((), device=z.device, generator=generator) < prob:
            alpha = 0.08 + 0.14 * torch.rand((), device=z.device, generator=generator)
            sigma = 0.05 * torch.rand((), device=z.device, generator=generator)
            blurred = F.avg_pool2d(z[i:i+1], 3, stride=1, padding=1)[0]
            noise = torch.randn(z[i].shape, device=z.device, dtype=z.dtype, generator=generator)
            result[i] = torch.lerp(z[i], blurred, alpha.to(z.dtype)) + sigma * noise
    return result


@torch.inference_mode()
def evaluate_decoder(vae, seen, town_val, flow, keys, device, batch_size, native_head=None):
    vae.eval()
    if native_head is not None:
        native_head.eval()

    def reconstruct(rgb, latents=None):
        frames, dbs = [], []
        for pos in range(0, len(rgb), batch_size):
            sl = slice(pos, pos + batch_size)
            x = normalize(torch.from_numpy(rgb[sl]), device)
            z = (vae.encode(x).latent_dist.mode() if latents is None
                 else torch.from_numpy(latents[sl]).to(x) / vae.config.scaling_factor)
            # The baseline always measures the full legacy decoder, even on a reused VAE.
            if native_head is None and getattr(vae, "_native_pixel_head", None) is not None:
                rec = vae.decoder(vae.post_quant_conv(z))
            else:
                rec = decode_pixelart(vae, z, native_head)
            if not rec.isfinite().all():
                raise FloatingPointError("Nonfinite validation reconstruction")
            rec = rec.clamp(-1, 1)
            mse = ((rec - x) * 0.5).square().mean((1, 2, 3))
            dbs.extend((-10 * mse.clamp_min(1e-12).log10()).tolist())
            frames.append(((rec + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(frames), dbs

    report, examples = {}, {}
    held = np.flatnonzero(np.arange(seen.shape[2]) % 15 == 7)
    groups = [("seen24_crisp", range(seen.shape[1]), held, None)]
    if flow is not None:
        groups.append(("rollout_aligned", [flow.shape[1] - 1], np.arange(flow.shape[2]), flow))
    for name, episodes, times, bank in groups:
        dbs, originals, scores = [], [], []
        for ep in episodes:
            original = compute_frame_metrics(seen[0, ep, times[0]])
            for theme, key in enumerate(keys):
                gt = seen[theme, ep, times]
                frames, db = reconstruct(gt, None if bank is None else bank[theme, ep, times])
                dbs.extend(db)
                if theme == 0:
                    originals.extend(db)
                score = score_rollout_vs_original(frames, original, eval_ts=range(len(times)))
                scores.append([score[k] for k in SCORES])
                if theme == 1 and ep == episodes[0]:
                    j = len(times) // 2
                    examples[f"{name} / {key} / episode {ep} / t={times[j]}"] = (gt[j], frames[j])
        report[name + "_val_psnr_db"] = float(np.mean(dbs))
        report[name + "_pixel_art"] = dict(zip(SCORES, np.mean(scores, axis=0).tolist()))
        if bank is None:
            report["original_val_psnr_db"] = float(np.mean(originals))
    _, dbs = reconstruct(town_val)
    report["nine_town_ood_psnr_db"] = float(np.mean(dbs))
    return report, examples


def training_samples(seen, towns, flow, args):
    count = (args.warmup_steps + args.steps) * args.batch_size
    dataset = TrainingSamples(seen, towns, flow, args.seed, count)
    if flow is not None:
        dataset.quota = dict(original=3, seen=4, color=5, town=3, rollout=5)
    return dataset


def phase_lr(step, steps, base_lr, warmup_only):
    """One-based step within the current optimizer's lifetime."""
    ramp = min(40, steps // 4) if warmup_only else min(60, max(1, steps // 10))
    if step <= ramp:
        return base_lr * step / ramp
    if warmup_only:
        return base_lr
    progress = (step - ramp) / (steps - ramp)
    return base_lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def fit(vae, head, loader, args, device):
    batches = iter(loader)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    counts = Counter()
    for warmup_only, steps, lr in [(True, args.warmup_steps, args.warmup_lr), (False, args.steps, args.lr)]:
        if steps == 0:
            continue
        params = trainable_native_128_params(vae, head, warmup_only=warmup_only)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        for step in range(1, steps + 1):
            batch = next(batches)
            counts.update(batch[-1])
            x, z = prepare_batch(vae, batch, device)
            z = perturb_ood_latents_gentle(z, batch[-1], args.latent_deblur_prob, rng)
            x_nat = x[:, :, 0::2, 0::2]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                rec_nat = decode_pixelart_native_128(vae, z, head)
            loss = native_crisp_loss(rec_nat.float(), x_nat, args.edge_weight, args.flat_tv_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.param_groups[0]["lr"] = phase_lr(step, steps, lr, warmup_only)
            optimizer.step()
            if step % 100 == 0:
                print(f"{'Warmup' if warmup_only else 'Full'} step {step}/{steps}, loss {loss.item():.5f}", flush=True)
    return dict(counts)


def validate_and_save(vae, head, validation, before_examples, metrics, path, qa):
    weights = dict(format=NATIVE_128_FORMAT, **compact_state(vae),
                   native_grid_head={k: v.detach().to(device="cpu", dtype=torch.float16)
                                     for k, v in head.state_dict().items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    qa.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp, TemporaryDirectory(dir=qa) as qa_tmp:
        checkpoint = Path(tmp) / "candidate.pt"
        torch.save(weights, checkpoint)
        param = next(vae.decoder.parameters())
        restored = load_pixelart_decoder(vae, checkpoint, device=param.device, dtype=param.dtype)
        after, examples = evaluate_decoder(vae, *validation, native_head=restored)
        metrics["after"] = after
        report, preview = Path(qa_tmp) / REPORT, Path(qa_tmp) / PREVIEW
        report.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        save_preview(preview, before_examples, examples, Path(metrics["init_decoder"]).name, path.name)
        torch.save({**weights, "metrics": metrics}, checkpoint)
        report.replace(qa / REPORT)
        preview.replace(qa / PREVIEW)
        checkpoint.replace(path)


def check_output(args):
    protected = {args.init_decoder, DECODERS / "decoder_fp16.pt", DECODERS / "decoder_strategy_c_fp16.pt",
                 DECODERS / "decoder_strategy_c_w8_fp16.pt", DATA / "traj_latents.npy",
                 ROOT / "src/object_editor.py", ROOT / "src/global_restyler.py", ROOT / "scripts/train_crisp_decoder_w8.py"}
    if args.translator_ckpt is not None:
        protected.add(args.translator_ckpt)
    outputs = [p.resolve() for p in (args.out_decoder, QA_W9 / REPORT, QA_W9 / PREVIEW)]
    if (len(set(outputs)) != len(outputs) or set(outputs).intersection(p.resolve() for p in protected)
            or any(p.is_relative_to((DATA / "maps_24").resolve()) for p in outputs)):
        raise ValueError("Decoder or QA output would overwrite a protected input or another output")


def train(args):
    from diffusers import AutoencoderKL
    from src.paths import pretrained_snapshot

    check_output(args)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    seen, actions, prompts = load_seen(args.seen_maps_dir)
    town_train, town_val = load_towns()
    snapshot = pretrained_snapshot("sd2")
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=torch.float32)
    load_parts(vae, torch.load(args.init_decoder, map_location="cpu", weights_only=True))
    vae.eval().requires_grad_(False).to(device)
    flow = None
    if args.translator_ckpt is not None:
        flow = build_rollouts(vae, snapshot, args.translator_ckpt, seen, actions, prompts, args.seed)
        torch.cuda.empty_cache()
    validation = (seen, town_val, flow, list(prompts), device, args.batch_size)
    before, examples = evaluate_decoder(vae, *validation)
    print("Before training", json.dumps(before), flush=True)
    head = NativePixelGridHead().to(device)
    dataset = training_samples(seen, town_train, flow, args)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate, num_workers=0)
    counts = fit(vae, head, loader, args, device)
    metrics = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "check_cpu"}
    metrics.update(before=before, train_sample_counts=counts, trajectory_seed=8801,
                   seen_val_times=[7, 22, 37, 52], nine_town_val_count=len(town_val),
                   rollout_val_episode=ROLL_EPISODES - 1 if flow is not None else None)
    validate_and_save(vae, head, validation, examples, metrics, args.out_decoder, QA_W9)
    print(json.dumps(metrics, indent=2), flush=True)


def check_cpu():
    from diffusers import AutoencoderKL
    from PIL import Image

    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cpu")
    rng = np.random.default_rng(42)

    # Across a flat row the per-offset TV equals the stride of a unit ramp.
    ramp = torch.arange(5.).reshape(1, 1, 1, 5).requires_grad_()
    flat = torch.zeros_like(ramp)
    for pred, target in [(ramp, flat), (ramp.mT, flat.mT)]:
        torch.testing.assert_close(flat_multiscale_tv_loss(pred, target), torch.tensor(1.9))
        assert native_edge_l1(pred, target).item() == 1.
        assert flat_multiscale_tv_loss(pred, pred).item() == 0.
    assert native_crisp_loss(ramp[..., :1], flat[..., :1]).item() == 0.
    native_crisp_loss(ramp, flat).backward()
    assert ramp.grad.isfinite().all() and ramp.grad.abs().sum() > 0

    sources = ("original", "color", "seen", "town", "rollout")
    z = torch.randn(len(sources), 4, 3, 5)
    generator = torch.Generator().manual_seed(7)
    assert perturb_ood_latents_gentle(z, sources, 0., generator) is z
    noisy = perturb_ood_latents_gentle(z, sources, 1., generator)
    for i, source in enumerate(sources):
        assert torch.equal(z[i], noisy[i]) == (source not in ("color", "town"))
    assert phase_lr(1, 20, 1., True) == 0.2 and phase_lr(20, 20, 1., True) == 1.
    assert phase_lr(2, 20, 1., False) == 1. and phase_lr(20, 20, 1., False) == 0.05

    args = parse_args(["--warmup-steps", "1", "--steps", "1", "--batch-size", "10"])
    full_frame = np.zeros((256, 384, 3), dtype=np.uint8)
    dataset = training_samples(np.broadcast_to(full_frame, (2, 2, 8, *full_frame.shape)),
                               full_frame[None, :, :256], np.zeros((2, 2, 2, 4, 32, 48), np.float16), args)
    assert Counter(source for _, _, source in dataset) == dict(original=3, seen=4, color=5, town=3, rollout=5)

    # Instantiate a four-block diffusers VAE locally to exercise its actual resnet signatures.
    vae = AutoencoderKL(down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                        block_out_channels=(128, 8, 8, 8), layers_per_block=1, norm_num_groups=4)
    vae.eval().requires_grad_(False)
    head = NativePixelGridHead()
    native = rng.integers(0, 256, (2, 1, 8, 8, 12, 3), dtype=np.uint8)
    seen = native.repeat(2, axis=-3).repeat(2, axis=-2)
    town_val = seen[0, 0, :1]
    flow = rng.standard_normal((2, 1, 2, 4, 2, 3)).astype(np.float16)
    args.batch_size = 1
    validation = (seen, town_val, flow, ["original", "theme"], device, args.batch_size)
    before, examples = evaluate_decoder(vae, *validation)
    skipped = vae.decoder.up_blocks[2].upsamplers
    old_skipped = [p.detach().clone() for p in skipped.parameters()]
    old_in = vae.decoder.conv_in.weight.detach().clone()
    loader = DataLoader([(seen[0, 0, 0], None, "color"), (seen[1, 0, 1], None, "town")],
                        batch_size=args.batch_size, collate_fn=collate)
    counts = fit(vae, head, loader, args, device)
    assert counts == {"color": 1, "town": 1}
    assert head.out_proj.weight.count_nonzero() and not torch.equal(vae.decoder.conv_in.weight, old_in)
    for old, p in zip(old_skipped, skipped.parameters()):
        assert torch.equal(old, p) and p.grad is None

    with TemporaryDirectory() as tmp:
        path, qa = Path(tmp) / "checkpoints/native.pt", Path(tmp) / "qa"
        metrics = dict(before=before, init_decoder="baseline.pt")
        validate_and_save(vae, head, validation, examples, metrics, path, qa)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["format"] == NATIVE_128_FORMAT
        assert all(v.dtype == torch.float16 for part in (*PARTS, "native_grid_head") for v in saved[part].values())
        assert saved["metrics"] == json.loads((qa / REPORT).read_text()) == metrics
        restored = load_pixelart_decoder(vae, path, device=device)
        after, _ = evaluate_decoder(vae, *validation, native_head=restored)
        assert after == metrics["after"]
        for group in ("seen24_crisp_pixel_art", "rollout_aligned_pixel_art"):
            assert set(after[group]) == set(SCORES) and after[group]["m1_grid_purity_pct"] == 100.
        with Image.open(qa / PREVIEW) as image:
            image.verify()
    print("CPU check passed. Verified native losses, sample mix, perturbations, both training phases, "
          "held-out validation, FP16 checkpoint reload, metrics and QA preview.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-decoder", type=Path, default=DECODERS / "decoder_strategy_c_w8_fp16.pt")
    parser.add_argument("--out-decoder", type=Path, default=DECODERS / "decoder_strategy_c_native128_fp16.pt")
    parser.add_argument("--seen-maps-dir", type=Path, default=DATA / "maps_24_crisp_w8")
    parser.add_argument("--translator-ckpt", type=Path)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--warmup-lr", type=float, default=3e-4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--edge-weight", type=float, default=1.0)
    parser.add_argument("--flat-tv-weight", type=float, default=0.55)
    parser.add_argument("--latent-deblur-prob", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup_steps < 0 or min(args.steps, args.batch_size) < 1:
        parser.error("Expected nonnegative --warmup-steps and positive --steps and --batch-size")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.warmup_lr)):
        parser.error("Learning rates must be finite and positive")
    if not all(math.isfinite(v) and v >= 0 for v in (args.edge_weight, args.flat_tv_weight)):
        parser.error("Loss weights must be finite and nonnegative")
    if not 0 <= args.latent_deblur_prob <= 1:
        parser.error("--latent-deblur-prob must be in [0, 1]")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.check_cpu:
        check_cpu()
    else:
        train(args)
