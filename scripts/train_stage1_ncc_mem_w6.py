"""Wave 6 Track 2 continuation. Rank both EMA evaluations before any promotion."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader, Dataset

from scripts import eval_wave5_stage1_ood_stress as ood
from scripts.diag_ncc_ep92 import checkpoint_sha256
from scripts.eval_wave6_ncc_upgrade import check_gpu
from scripts.generate_stage1_border_shard import DATA, SHARD, MANIFEST
from scripts.train_stage1_ncc_mem import (
    BATCH, CKPT, EPISODES, EditableWorldModel, Samples, evaluate, gt_delta, loss_for,
)
from scripts.train_stage1_ncc_mem_w2 import probe_schedule
from scripts.train_stage1_ncc_mem_w4 import STRIP_TIMES

STEPS, GRAD_ACCUM = 2000, 2
MEM_DROP, START_GIVEN_DROP, SHARD_SHARE = 0.4, 0.08, 0.38
OUT = ROOT / "outputs/wave6"
REPORT = OUT / "stage1_ncc_mem_w6_eval.json"
OOD_REPORT = OUT / "stage1_ood_720step_w6_metrics.json"
STRIP = OUT / "qa_w6_ncc_stage1_strip.png"
SHEET = OUT / "qa_w6_stage1_ood_stress.png"
DISK_FLOOR = 2 * 1024**3


def transition_pool(source):
    pool = []
    for ep in source.episodes:
        prev_cam = gt_delta(source.meta, ep, 2)[:2]
        for t in range(3, source.frames.shape[1]):
            d = gt_delta(source.meta, ep, t)
            cam, player = d[:2], d[2:]
            vx = (int(source.meta["x"][ep, t-1]) - int(source.meta["cam_x"][ep, t-1])) // 4
            vy = (int(source.meta["y"][ep, t-1]) - int(source.meta["cam_y"][ep, t-1]) - 16) // 4
            scroll = cam != (0, 0)
            if source.meta["collided"][ep, t]:
                weight = 8
            elif (not scroll and player != (0, 0)) or (scroll and prev_cam == (0, 0)):
                weight = 6
            elif scroll and (vx, vy) != (22, 10):
                weight = 6 if cam[1] == 1 else 5
            elif source.meta["collided"][ep, t-1]:
                weight = 3
            else:
                weight = 2 if cam[1] == 1 else 1
            pool.extend([(ep, t)] * weight)
            prev_cam = cam
    return pool


class WeightedSamplesW6(Dataset):
    def __init__(self, latents, meta):
        if meta["is_augmented"][:92].any():
            raise ValueError("Archived train split contains augmentations")
        self.archive = Samples(latents[:92], {k: v[:92] for k, v in meta.items()}, episodes=range(92))
        manifest = json.loads(MANIFEST.read_text())
        if not manifest["leak_audit_passed"] or sha256(SHARD.read_bytes()).hexdigest() != manifest["shard_sha256"]:
            raise ValueError("Shard differs from its audited manifest")
        with np.load(SHARD, allow_pickle=False) as shard:
            shard_meta = {k: shard[k] for k in (*ood.POSE, "actions", "collided")}
            shard_meta["is_augmented"] = np.zeros(32, dtype=bool)
            self.shard = Samples(shard["latents"], shard_meta, episodes=range(32))
        self.pools = [transition_pool(s) for s in (self.archive, self.shard)]

    def __len__(self):
        return STEPS * GRAD_ACCUM * BATCH

    def __getitem__(self, index):
        rng = np.random.default_rng([6006, index])
        drop = rng.random() < MEM_DROP
        if drop and rng.random() < START_GIVEN_DROP:
            return self.archive.make_sample(int(rng.choice(self.archive.starts)), 0, True, rng)
        # Keep the legacy reset-spawn distribution and 38% shard mass overall.
        shard = rng.random() < SHARD_SHARE / (1 - MEM_DROP * START_GIVEN_DROP)
        pool = self.pools[int(shard)]
        ep, t = pool[rng.integers(len(pool))]
        return (self.shard if shard else self.archive).make_sample(ep, t, drop, rng)


@torch.inference_mode()
def evaluate_ood(model, vae, episodes):
    total, rows, strips = Counter(), {}, {}
    for name, ep in episodes.items():
        gt = ep["gt"]
        pred, deltas = ood.rollout(model, gt[:3].to("cuda", ood.DTYPE), ep["actions"])
        truth_rgb = ood.decode_rgb(vae, gt[3:].cuda())
        pred_rgb = ood.decode_rgb(vae, pred)
        counts, mistakes = ood.score(ep, pred_rgb, truth_rgb, deltas)
        total.update(counts)
        rows[name] = dict(**ood.summarize(counts), first_mismatches=mistakes,
                          initial_pose=ep["poses"][0].tolist(), action_sha256=ep["action_sha256"],
                          scored_actions=ep["actions"])
        strips[name] = [[rgb[t - ood.TIMES.start].copy() for t in ood.STRIP_TIMES]
                        for rgb in (truth_rgb, pred_rgb)]
        print(name, rows[name]["rgb_psnr_db"], flush=True)
    assert total["camera_total"] == 720 and len(rows) == 6
    return dict(per_trajectory=rows, pooled=ood.summarize(total)), strips


def gate_checks(held, stress):
    h, p = held["pooled"], stress["pooled"]
    routes = stress["per_trajectory"]
    event = held["ep95_t40"]
    return dict(
        heldout_psnr=held["mean"]["rgb_psnr_db"] >= 33.90,
        heldout_camera=h["camera_correct"] == h["camera_total"] == 240,
        heldout_collisions=h["collision_correct"] == h["collision_total"] == 10,
        ep95_t40=event["collided"] and tuple(event["gt"]) == tuple(event["final"]["delta"]) == ood.ZERO,
        ood_psnr=p["rgb_psnr_db"] > 14.393, ood_camera=p["camera_correct"] > 534,
        ood_collisions=p["collision_correct"] >= 46, ood_border=p["border_move_correct"] > 100,
        long_random_explore=routes["long_random_explore"]["rgb_psnr_db"] >= 30.0,
        wall_ram_sequence=routes["wall_ram_sequence"]["rgb_psnr_db"] >= 33.0,
    )


def save_strip(strips, step):
    w, h, margin = 384, 256, 164
    canvas = Image.new("RGB", (margin + w * len(STRIP_TIMES), 40 + 2*h*len(EPISODES)), "#19212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    for col, t in enumerate(STRIP_TIMES):
        draw.text((margin + (col + 0.5)*w, 20), f"t={t}", font=font, anchor="mm")
    for i, ep in enumerate(EPISODES):
        for j, frames in enumerate(strips[ep]):
            top = 40 + (2*i + j)*h
            label = "Ground truth" if j == 0 else f"Wave 6 +{step}"
            draw.multiline_text((8, top + h//2 - 22), f"Ep {ep}\n{label}", font=font)
            for col, frame in enumerate(frames):
                canvas.paste(Image.fromarray(frame), (margin + col*w, top))
    canvas.save(STRIP)


def move_moments(opt, device):
    for state in opt.state.values():
        for k in ("exp_avg", "exp_avg_sq"):
            state[k] = state[k].to(device)


def persist(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def disk_check(extra=0):
    free = shutil.disk_usage(CKPT.parent).free
    if free - extra <= DISK_FLOOR:
        raise OSError(f"Insufficient disk reserve: {free} free, {extra} additional bytes required")
    return free


def promote(model, expected_hash):
    old = CKPT.stat()
    disk_check(old.st_blocks * 512 + 8 * 1024**2)
    with tempfile.TemporaryDirectory(dir=CKPT.parent) as directory:
        path = Path(directory) / "ema.pt"
        model.save_checkpoint(str(path))
        new = path.stat()
        if new.st_size != old.st_size:
            raise RuntimeError("Serialized checkpoint byte count changed")
        if checkpoint_sha256() != expected_hash:
            raise RuntimeError("Live checkpoint changed since continuation started")
        disk_check()
        os.replace(path, CKPT)
    return disk_check()


def train():
    check_gpu()
    disk_check()
    torch.manual_seed(46)
    torch.set_num_threads(4)
    baseline = json.loads((OUT / "ncc_upgrade_ablation.json").read_text())
    original = checkpoint_sha256()
    if original != baseline["checkpoint_sha256"] or baseline["selection"]["rule"] != "core_-0.08":
        raise ValueError("Expected the Track 1 baseline and step-3750 EMA")
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as f:
        meta = dict(f)
    batches = iter(DataLoader(WeightedSamplesW6(latents, meta), batch_size=BATCH, num_workers=4,
                              persistent_workers=True, pin_memory=True))
    snap = ood.pretrained_snapshot("sd2")
    with torch.inference_mode():
        episodes = ood.generate()
        ood.encode_offline(episodes, snap)
    torch.cuda.empty_cache()
    vae = ood.load_vae(snap).requires_grad_(False)
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    ema = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    model.cuda().train()
    model.unet.enable_gradient_checkpointing()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS-1, eta_min=4e-6)
    report = dict(reference_step=3750, baseline_sha256=original, promoted=False, history=[],
                  sampling=dict(archive_share=0.62, shard_share=SHARD_SHARE, memory_drop=MEM_DROP,
                                start_given_drop=START_GIVEN_DROP, start_pool="archived clean starts 0..23"),
                  training=dict(steps=STEPS, batch=BATCH, grad_accum=GRAD_ACCUM, lr=[1.5e-5, 4e-6],
                                weight_decay=1e-4, grad_clip=1.0, ema_decay_per_update=0.999,
                                ema_update_interval=10, seed=46), inference=ood.INFERENCE)
    best_rank = best_weights = best_strips = None
    for step in range(1, STEPS+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            loss = loss_for(model, next(batches), probe_schedule) / GRAD_ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step < STEPS:
            scheduler.step()
        if step % 10 == 0:
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), 0.001)
        if step == 1 or step % 100 == 0:
            disk_check()
            print(step, "last microbatch loss", loss.item() * GRAD_ACCUM, flush=True)
        if step not in (1000, 2000):
            continue
        opt.zero_grad(set_to_none=True)
        check_gpu()
        live = {k: v.cpu() for k, v in model.state_dict().items()} if step < STEPS else {}
        move_moments(opt, "cpu")
        for k, v in model.state_dict().items():
            v.copy_(ema[k].half())
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        # Match Track 1's fresh-process FP32 matmul precision for the benchmarks.
        torch.backends.cuda.matmul.allow_tf32 = False
        held, held_strips = evaluate(model.eval(), vae.cuda(), latents, meta, record_events=True,
                                     strip_times=STRIP_TIMES, **ood.INFERENCE)
        held["ep95_t40"] = next(e for e in held["per_episode"][95]["events"] if e["t"] == 40)
        held["pooled"] = {k: sum(r[k] for r in held["per_episode"].values()) for k in
                          ("camera_correct", "camera_total", "collision_correct", "collision_total")}
        stress, stress_strips = evaluate_ood(model, vae, episodes)
        checks = gate_checks(held, stress)
        passed = all(checks.values())
        row = dict(step=step, cumulative_step=3750 + step, heldout=held, ood=stress,
                   gate_checks=checks, eligible=passed)
        report["history"].append(row)
        rank = (passed, stress["pooled"]["rgb_psnr_db"], stress["pooled"]["camera_accuracy"],
                held["mean"]["rgb_psnr_db"])
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_weights = {k: v.half().cpu() for k, v in ema.items()} if passed else None
            best_strips = held_strips, stress_strips
            selected = row
        persist(REPORT, report)
        print("Evaluation", step, rank, checks, flush=True)
        if step < STEPS:
            vae.cpu()
            model.load_state_dict(live)
            del live
            torch.cuda.empty_cache()
            move_moments(opt, "cuda")
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            model.train()

    if selected["eligible"]:
        model.load_state_dict(best_weights)
        report["free_bytes_after_overwrite"] = promote(model, original)
        report.update(promoted=True, promoted_step=selected["step"])
    final_hash = checkpoint_sha256()
    if not report["promoted"] and final_hash != original:
        raise RuntimeError("Failed gate but live checkpoint changed")
    report.update(selected_step=selected["step"], selected_cumulative_step=selected["cumulative_step"],
                  selection="promoted" if report["promoted"] else "highest-scoring ineligible candidate",
                  deployed_sha256=final_hash, checkpoint_growth_bytes=0)
    reference = json.loads((ood.OUT / "stage1_ood_720step_metrics.json").read_text())
    protocol = {k: v for k, v in reference.items() if k not in {
        "checkpoint", "checkpoint_sha256", "reference_step", "reference_heldout_rgb_psnr_db",
        "per_trajectory", "pooled"}}
    persist(OOD_REPORT, dict(**protocol, **selected["ood"], step=selected["step"],
                             cumulative_step=selected["cumulative_step"], selection=report["selection"],
                             promoted=report["promoted"], checkpoint_sha256=final_hash if report["promoted"] else None,
                             parent_sha256=original))
    save_strip(best_strips[0], selected["step"])
    ood.save_sheet(selected["ood"]["per_trajectory"], best_strips[1], SHEET)
    persist(REPORT, report)
    return report["promoted"]


@torch.inference_mode()
def noise_check():
    from src.world_engine import WorldEditEngine

    check_gpu()
    report = json.loads(REPORT.read_text())
    assert report["promoted"] and report["deployed_sha256"] == checkpoint_sha256()
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom", compile_fast_path=False)
    assert Path(engine.world_model_ckpt).resolve() == CKPT
    frame = engine.reset(seed=42)["canon_frame"]
    assert frame.shape == (256, 384, 3) and frame.dtype == np.uint8 and engine.hist[0].isfinite().all()
    gray = np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)
    report["noise_start"] = dict(seed=42, shape=list(frame.shape), rgb_std=float(frame.std()),
                                mean_abs_horizontal_edge=float(np.abs(np.diff(gray, axis=1)).mean()),
                                mean_abs_vertical_edge=float(np.abs(np.diff(gray, axis=0)).mean()),
                                rgb_sha256=sha256(frame.tobytes()).hexdigest())
    Image.fromarray(frame).save("/tmp/w6_track2_promoted_reset.png")
    persist(REPORT, report)


if __name__ == "__main__":
    if sys.argv[1:] == ["--noise-check"]:
        noise_check()
    elif train():
        os.execv(sys.executable, [sys.executable, __file__, "--noise-check"])
