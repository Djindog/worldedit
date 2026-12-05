"""Polish the canonical ACTION_START with gameplay replay and gate EMA promotion."""
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Dataset

from scripts import eval_wave5_stage1_ood_stress as ood
from scripts.eval_stage1_no_odom import decode_latents_to_uint8
from scripts.eval_wave6_ncc_upgrade import check_gpu
from scripts.generate_stage1_border_shard import DATA, MANIFEST, SHARD
from scripts.train_stage1_ncc_mem import CKPT, EditableWorldModel, Samples, evaluate
from scripts.train_stage1_ncc_mem_w2 import probe_schedule
from scripts.train_stage1_ncc_mem_w6 import disk_check, evaluate_ood, move_moments
from scripts.train_stage1_north_exit import (
    NORTH, OUT, ROUTES, TILES, gates as north_gates, live_suite, read_shard, sha256, transition_pool,
)
from src.world_model import ACTION_START

REPORT = OUT / "stage1_start_fix_eval.json"
SHEET_COMP = OUT / "qa_start_frame_fix.png"
SHEET_24 = OUT / "qa_start_24seeds_after.png"
SHEET_NORTH = OUT / "qa_north_border_recovery_after_startfix.png"
STEPS, GRAD_ACCUM = 620, 2
START_BATCH, REPLAY_BATCH = 3, 13
EVAL_STEPS = (500, 560, 620)
LR_EMB, LR_OTHER, EMA_ALPHA, EMA_INTERVAL = 1.5e-4, 5.0e-6, 0.04, 10
SOURCE_MASS = dict(archive=0.55, border=0.15, north=0.30)
START_GIVEN_DROP = 0.0
SEEDS = (42, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 123, 99)
COMP_SEEDS = (42, 11, 0, 1, 2, 3, 7, 123)
CANON_EP = 14


def persist(report):
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    disk_check(len(data.encode()))
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        path = Path(directory) / REPORT.name
        path.write_text(data, encoding="utf-8")
        os.replace(path, REPORT)


class ReplayDataset(Dataset):
    def __init__(self, latents, meta):
        assert not meta["is_augmented"][:92].any()
        assert tuple(meta[k][CANON_EP, 0] for k in ("x", "y", "cam_x", "cam_y")) == (224, 144, 136, 88)
        self.sources = dict(
            archive=Samples(latents[:92], {k: v[:92] for k, v in meta.items()}, episodes=range(92)),
            border=read_shard(SHARD, MANIFEST),
            north=read_shard(DATA / "north_border_exit_shard.npz", OUT / "north_shard_manifest.json"),
        )
        self.pools = {name: transition_pool(source) for name, source in self.sources.items()}
        self.names = tuple(self.sources)
        self.probs = [SOURCE_MASS[name] for name in self.names]

    def __len__(self):
        return STEPS * GRAD_ACCUM * REPLAY_BATCH

    def __getitem__(self, index):
        rng = np.random.default_rng([46, index])
        name = rng.choice(self.names, p=self.probs)
        pool = self.pools[name]
        ep, t, is_exit = pool[rng.integers(len(pool))]
        drop = rng.random() < (0.70 if is_exit else 0.40)
        return self.sources[name].make_sample(ep, t, drop, rng)


def zero_inputs(batch, dtype):
    zero_mem = torch.zeros((batch, 4, 32, 48), device="cuda", dtype=dtype)
    return zero_mem.repeat(1, 3, 1, 1), zero_mem, zero_mem[:, :1]


class StartArchive:
    def __init__(self, vae, latents, meta):
        self.poses = list(zip(meta["x"][:24, 0].tolist(), meta["y"][:24, 0].tolist()))
        self.canon_z = torch.from_numpy(latents[CANON_EP, 0:1]).cuda().float()
        assert self.canon_z.shape == (1, 4, 32, 48)
        with torch.inference_mode():
            self.real_starts_rgb = decode_latents_to_uint8(
                vae, torch.from_numpy(latents[:24, 0]).cuda(), ood.SCALE
            )
        assert self.real_starts_rgb.shape == (24, 256, 384, 3)
        assert self.real_starts_rgb.dtype == np.uint8

    @torch.inference_mode()
    def eval_seeds(self, model, vae, seeds, num_steps=6):
        model.half().eval()
        zeros = zero_inputs(1, torch.float16)
        rows, images = [], {}
        canon, nearest = {}, {}
        for seed in seeds:
            z = model.sample_frame(*zeros, ACTION_START, 5, num_steps=num_steps,
                                   generator=torch.Generator("cuda").manual_seed(seed))
            rgb = decode_latents_to_uint8(vae, z, ood.SCALE)[0]
            delta = np.subtract(self.real_starts_rgb, rgb, dtype=np.float32)
            mse = np.square(delta, out=delta).mean(axis=(1, 2, 3), dtype=np.float64)
            psnr = 10 * np.log10(255**2 / np.maximum(mse, 1e-6))
            ep = int(psnr.argmax())
            canon[seed], nearest[seed] = float(psnr[CANON_EP]), float(psnr[ep])
            rows.append(dict(seed=seed, nearest_start_psnr_db=nearest[seed], nearest_ep=ep,
                             nearest_xy=self.poses[ep], canon_psnr_db=canon[seed]))
            images[seed] = rgb
        summary = dict(
            seed42_canon_psnr=canon[42], seed11_canon_psnr=canon[11],
            min_24_canon_psnr=min(canon.values()), mean_24_canon_psnr=sum(canon.values()) / len(canon),
            seed42_nearest_psnr=nearest[42], min_24_nearest_psnr=min(nearest.values()),
            mean_24_nearest_psnr=sum(nearest.values()) / len(nearest),
        )
        return rows, summary, images


def training_loss(model, start, replay):
    replay = [v.cuda(non_blocking=True) for v in replay]
    t_r = probe_schedule(torch.rand(len(replay[0]), device="cuda"))
    half = (START_BATCH + 1) // 2
    discrete = torch.randint(1, 7, (half,), device="cuda") / 6
    continuous = torch.empty(START_BATCH - half, device="cuda").uniform_(0.02, 0.98)
    t = torch.cat((discrete, continuous, t_r))
    target, hist, mem, mask, act, bucket, shift, has_mem = [
        torch.cat((s, r)) for s, r in zip(start, replay, strict=True)
    ]
    eps = torch.randn_like(target)
    with torch.autocast("cuda", dtype=torch.float16):
        pred = model(torch.lerp(target, eps, t[:, None, None, None]), t,
                     hist, mem, mask, act, bucket, shift, has_mem)
        return mse_loss(pred.float(), eps - target)


def promotion_gates(summary, held, stress, live):
    checks = north_gates(held, stress, live)
    pooled = stress["pooled"]
    checks.update(
        ood_psnr=pooled["rgb_psnr_db"] >= 19.5, ood_camera=pooled["camera_correct"] >= 675,
        ood_border=pooled["border_move_correct"] >= 130,
        seed42_canon_ok=summary["seed42_canon_psnr"] >= 32.0,
        seed11_canon_ok=summary["seed11_canon_psnr"] >= 32.0,
        min_24_canon_ok=summary["min_24_canon_psnr"] >= 30.0,
        mean_24_canon_ok=summary["mean_24_canon_psnr"] >= 34.0,
    )
    return checks


def validate(step, model, vae, archive, latents, meta, episodes):
    rows, summary, images = archive.eval_seeds(model, vae, SEEDS)
    # Run 4 benchmarks use fp32 weights rounded to fp16, with bf16 autocast.
    model.float()
    held, _ = evaluate(model.eval(), vae, latents, meta, record_events=True, strip_times=(), **ood.INFERENCE)
    held["ep95_t40"] = next(e for e in held["per_episode"][95]["events"] if e["t"] == 40)
    held["pooled"] = {k: sum(ep[k] for ep in held["per_episode"].values())
                      for k in ("camera_correct", "camera_total", "collision_correct", "collision_total")}
    stress, _ = evaluate_ood(model, vae, episodes)
    live, north_strip = live_suite(model.half(), vae)
    checks = promotion_gates(summary, held, stress, live)
    eligible = all(checks.values())
    exact_north_center = sum(r["route"].startswith("north_") and r["metrics"]["final_vy"] == 10 for r in live)
    rank = (eligible, exact_north_center, stress["pooled"]["rgb_psnr_db"],
            held["mean"]["rgb_psnr_db"], summary["mean_24_canon_psnr"])
    result = dict(step=step, num_steps=6, per_seed=rows, summary=summary, heldout=held, ood=stress,
                  live=live, gate_checks=checks, eligible=eligible, exact_north_center=exact_north_center, rank=rank)
    return result, images, north_strip


def backend_settings(training):
    torch.backends.cudnn.benchmark = training
    torch.backends.cudnn.allow_tf32 = training
    torch.backends.cuda.matmul.allow_tf32 = training


def lr_factor(s):
    return 0.25 + 0.75 * 0.5 * (1 + math.cos(math.pi * s / (STEPS - 1)))


def optimize(model, vae, archive, batches, latents, meta, episodes, ema, report):
    vae.cpu()
    model.float().train().requires_grad_(True)
    model.unet.enable_gradient_checkpointing()
    action_emb_params = [model.cond_embedder.action_emb.weight]
    other_params = [p for n, p in model.named_parameters() if n != "cond_embedder.action_emb.weight"]
    opt = torch.optim.AdamW([{"params": action_emb_params, "lr": LR_EMB},
                             {"params": other_params, "lr": LR_OTHER}], weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=STEPS + 1)
    empty = torch.zeros(START_BATCH, device="cuda", dtype=torch.long)
    start = (archive.canon_z.repeat(START_BATCH, 1, 1, 1), *zero_inputs(START_BATCH, torch.float32),
             torch.full_like(empty, ACTION_START), empty, torch.full_like(empty, 5), empty)
    torch.cuda.empty_cache()
    backend_settings(training=True)
    selected = best_weights = best_images = best_strip = None
    for step in range(1, STEPS + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(GRAD_ACCUM):
            loss = training_loss(model, start, next(batches)) / GRAD_ACCUM
            scaler.scale(loss).backward()
            step_loss += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        report["training_history"].append(dict(step=step, loss=step_loss.item(), lr=scheduler.get_last_lr()))
        if step < STEPS:
            scheduler.step()
        if step % EMA_INTERVAL == 0:
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), EMA_ALPHA)
        if step not in EVAL_STEPS:
            continue

        opt.zero_grad(set_to_none=True)
        training_weights = {k: v.cpu() for k, v in model.state_dict().items()} if step < STEPS else None
        move_moments(opt, "cpu")
        for k, v in model.half().state_dict().items():
            v.copy_(ema[k].half())
        torch.cuda.empty_cache()
        backend_settings(training=False)
        row, images, strip = validate(step, model, vae.cuda(), archive, latents, meta, episodes)
        report["history"].append(row)
        if selected is None or row["rank"] > selected["rank"]:
            selected, best_images, best_strip = row, images, strip
            if row["eligible"]:
                best_weights = {k: v.half().cpu() for k, v in ema.items()}
        persist(report)
        if step < STEPS:
            vae.cpu()
            model.float().load_state_dict(training_weights)
            del training_weights
            torch.cuda.empty_cache()
            move_moments(opt, "cuda")
            backend_settings(training=True)
            model.train()
    assert [r["step"] for r in report["history"]] == list(EVAL_STEPS)
    return selected, best_weights, best_images, best_strip


def save_canvas(canvas, path):
    disk_check(canvas.width * canvas.height * 4)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        staged = Path(directory) / path.name
        canvas.save(staged)
        os.replace(staged, path)


def save_sheet(path, bands):
    width, height, caption = 384, 256, 32
    font = ImageFont.truetype('DejaVuSans.ttf', 14)
    canvas = Image.new("RGB", (len(bands[0][1]) * width, len(bands) * (height + caption)), "#18212a")
    draw = ImageDraw.Draw(canvas)
    for i, (label, seeds, result, images) in enumerate(bands):
        metrics = {row["seed"]: row for row in result["per_seed"]}
        y = i * (height + caption)
        for j, seed in enumerate(seeds):
            row = metrics[seed]
            x = j * width
            canvas.paste(Image.fromarray(images[seed]), (x, y))
            px, py = row["nearest_xy"]
            text = f'{label} s={seed} · {row["canon_psnr_db"]:.1f}dB · ({px},{py})'
            draw.text((x+8, y+height+5), text, font=font, fill="white")
    save_canvas(canvas, path)


def save_north_sheet(before, after, step, promoted):
    width, height, gutter, band = 384, 256, 310, 36
    canvas = Image.new("RGB", (gutter + len(TILES)*width, band + 2*(height+band)), "#17212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for i, t in enumerate(TILES):
        draw.text((gutter + (i+0.5)*width, band//2), f"t = {t}", font=font, anchor="mm")
    status = "Promoted" if promoted else "Ineligible"
    for i, (title, tiles) in enumerate((("Before Start-Fix", before), (f"After Start-Fix · {status}", after))):
        y = band + i*(height+band)
        info = f"U35+D35 · seed 42\n{len(NORTH)} actions" + (f" · EMA step {step}" if i else "")
        draw.multiline_text((8, y + 84), title + "\n" + info, font=font, spacing=7)
        for j, (rgb, (cx, cy, vx, vy)) in enumerate(tiles):
            x = gutter + j*width
            canvas.paste(Image.fromarray(rgb), (x, y))
            draw.text((x+width//2, y+height+band//2), f"cam=({cx},{cy})   p=({vx},{vy})", font=font, anchor="mm")
    save_canvas(canvas, SHEET_NORTH)


def promote(model, report):
    size = report["baseline_bytes"]
    disk_check(size + (8 << 20))
    with tempfile.TemporaryDirectory(dir=CKPT.parent) as directory:
        # Match the baseline torch.save archive prefix, which affects zip size.
        staged = Path(directory) / "ema.pt"
        model.save_checkpoint(str(staged))
        if staged.stat().st_size != size:
            raise RuntimeError("Staged checkpoint size differs from baseline")
        report["staged_sha256"] = sha256(staged)
        disk_check()
        with CKPT.open("rb") as current:
            fcntl.flock(current, fcntl.LOCK_EX)
            if (CKPT.stat().st_size != size or sha256(CKPT) != report["baseline_sha256"]
                    or not os.path.samestat(os.fstat(current.fileno()), CKPT.stat())):
                raise RuntimeError("Deployed checkpoint changed since preflight")
            os.replace(staged, CKPT)
            report["promotion_status"] = "replaced_pending_verification"
            report["deployed_bytes"] = CKPT.stat().st_size
            report["deployed_sha256"] = sha256(CKPT)
            if report["deployed_bytes"] != size or report["deployed_sha256"] != report["staged_sha256"]:
                raise RuntimeError("Deployed checkpoint size or SHA-256 differs from staged file")
    report.update(promoted=True, promotion_status="verified")


def run(report):
    check_gpu()
    report.update(free_bytes_at_start=disk_check(), baseline_bytes=CKPT.stat().st_size,
                  baseline_sha256=sha256(CKPT), promoted=False, promotion_status="pending",
                  history=[], training_history=[], canon_ep=CANON_EP, gate_metric="canon_psnr_db",
                  training=dict(seed=46, steps=STEPS, grad_accum=GRAD_ACCUM, start_batch=START_BATCH,
                                replay_batch=REPLAY_BATCH, lr_emb=LR_EMB, lr_other=LR_OTHER,
                                ema_alpha=EMA_ALPHA, ema_interval=EMA_INTERVAL, eval_steps=EVAL_STEPS),
                  sampling=dict(source_mass=SOURCE_MASS, start_given_drop=START_GIVEN_DROP,
                                exit_drop=0.70, other_drop=0.40),
                  inference=dict(**ood.INFERENCE, live_routes=[name for name, _, _ in ROUTES]))
    torch.manual_seed(46)
    torch.set_num_threads(4)
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz", allow_pickle=False) as data:
        meta = dict(data)
    replay = ReplayDataset(latents, meta)
    batches = iter(DataLoader(replay, batch_size=REPLAY_BATCH, num_workers=4, persistent_workers=True,
                              pin_memory=True))
    snapshot = ood.pretrained_snapshot("sd2")
    with torch.inference_mode():
        episodes = ood.generate()
        ood.encode_offline(episodes, snapshot)
    torch.cuda.empty_cache()
    backend_settings(training=False)
    vae = ood.load_vae(snapshot).requires_grad_(False).cuda().eval()
    archive = StartArchive(vae, latents, meta)
    model = EditableWorldModel(sd2_snapshot=snapshot, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    if sha256(CKPT) != report["baseline_sha256"]:
        raise RuntimeError("Checkpoint changed while loading the baseline")
    ema = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    model.cuda().half().eval()
    before_rows, before_summary, before_imgs = archive.eval_seeds(model, vae, SEEDS)
    before_live, before_north_strip = live_suite(model, vae)
    baseline = dict(step=0, num_steps=6, per_seed=before_rows, summary=before_summary, live=before_live)
    report.update(archive_start_xy=archive.poses, baseline=baseline)
    persist(report)

    selected, best_weights, after, north_strip = optimize(model, vae, archive, batches, latents, meta,
                                                         episodes, ema, report)
    report.update(selected_step=selected["step"], gate_checks=selected["gate_checks"])
    if selected["eligible"]:
        model.load_state_dict(best_weights)
        promote(model, report)
        report["promoted_step"] = selected["step"]
    else:
        report.update(promotion_status="gates_failed", deployed_sha256=sha256(CKPT),
                      deployed_bytes=CKPT.stat().st_size)
        if (report["deployed_sha256"] != report["baseline_sha256"] or
                report["deployed_bytes"] != report["baseline_bytes"]):
            raise RuntimeError("Deployed checkpoint changed during evaluation")
    persist(report)
    save_sheet(SHEET_COMP, [("Before", COMP_SEEDS, baseline, before_imgs), ("After", COMP_SEEDS, selected, after)])
    save_sheet(SHEET_24, [("After", SEEDS[i:i+6], selected, after) for i in range(0, len(SEEDS), 6)])
    save_north_sheet(before_north_strip, north_strip, selected["step"], report["promoted"])
    report["visual_paths"] = dict(comparison=str(SHEET_COMP), after_24=str(SHEET_24), north=str(SHEET_NORTH))
    persist(report)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    try:
        run(report)
    except Exception as exc:
        report["error"] = repr(exc)
        persist(report)
        raise
