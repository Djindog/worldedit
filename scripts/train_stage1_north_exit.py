"""Fine-tune Stage 1 on north exits and promote only after all three EMA evaluations."""
import hashlib
import json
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
from torch.utils.data import DataLoader, Dataset

from scripts import eval_wave5_stage1_ood_stress as ood
from scripts.eval_stage1_no_odom import decode_latents_to_uint8
from scripts.eval_wave6_ncc_upgrade import check_gpu
from scripts.generate_stage1_border_shard import DATA, MANIFEST, SHARD
from scripts.train_stage1_ncc_mem import BATCH, CKPT, EditableWorldModel, Samples, evaluate, gt_delta
from scripts.train_stage1_ncc_mem_w2 import probe_schedule
from scripts.train_stage1_ncc_mem_w6 import disk_check, evaluate_ood, move_moments
from src.latent_ncc import two_pass_step
from src.spatial_memory import SpatialMemoryBank
from src.world_model import ACTION_START

OUT = ROOT / "outputs/stage1_north_fix"
REPORT = OUT / "stage1_north_fix_eval.json"
NORTH_SHEET = OUT / "qa_north_border_recovery.png"
OOD_SHEET = OUT / "qa_north_fix_ood_stress.png"
STEPS, GRAD_ACCUM = 1500, 2
EVAL_STEPS = (1000, 1250, 1500)
DTYPE = torch.float16
START_GIVEN_DROP = 0.08
SOURCE_MASS = dict(archive=0.50, border=0.15, north=0.35)
TILES = (0, 15, 25, 32, 38, 45, 48, 52, 60, 70)
NORTH = [1]*35 + [2]*35
ROUTES = (
    ("north_u35_d35", NORTH, (42, 2, 123)),
    ("north_u35_d10_idle3_d25", [1]*35 + [2]*10 + [0]*3 + [2]*25, (42,)),
    ("north_u35_l4_r4_d35", [1]*35 + [3]*4 + [4]*4 + [2]*35, (42,)),
    ("west_u4_l45_r45", [1]*4 + [3]*45 + [4]*45, (42,)),
    ("east_u10_r50_l50", [1]*10 + [4]*50 + [3]*50, (42,)),
    ("south_d30_u30", [2]*30 + [1]*30, (42,)),
    ("collision_roof_u16_l16_d10", [1]*16 + [3]*16 + [2]*10, (42,)),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_shard(path, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    if (manifest["leak_audit_passed"] is not True or path.stat().st_size != manifest["bytes"]
            or sha256(path) != manifest["shard_sha256"]):
        raise ValueError(f"Shard failed manifest verification: {path}")
    with np.load(path, allow_pickle=False) as data:
        frames = data["latents"]
        meta = {k: data[k] for k in (*ood.POSE, "actions", "collided")}
    if list(frames.shape) != manifest["shape"] or str(frames.dtype) != manifest["dtype"]:
        raise ValueError(f"Unexpected shard latents: {path}")
    meta["is_augmented"] = np.zeros(len(frames), dtype=bool)
    return Samples(frames, meta, episodes=range(len(frames)))


def transition_pool(source):
    pool = []
    meta = source.meta
    for ep in source.episodes:
        prev_cam = gt_delta(meta, ep, 2)[:2]
        for t in range(3, source.frames.shape[1]):
            d = gt_delta(meta, ep, t)
            cam, player = d[:2], d[2:]
            scroll = cam != (0, 0)
            cx_prev, cy_prev = (int(meta[k][ep, t-1]) for k in ("cam_x", "cam_y"))
            vx = (int(meta["x"][ep, t-1]) - cx_prev) // 4
            vy = (int(meta["y"][ep, t-1]) - cy_prev - 16) // 4
            border_exit = scroll and (cx_prev == 0 or cy_prev in (0, 192) or prev_cam == (0, 0))
            north_follow = cy_prev in (4, 8) and cam == (0, 1)
            is_exit = border_exit or north_follow
            if is_exit:
                weight = 24
            elif meta["collided"][ep, t] or (scroll and (vx, vy) != (22, 10)):
                weight = 8
            elif player != (0, 0) and (not scroll or meta["collided"][ep, t-1]):
                weight = 4
            else:
                weight = 1
            pool.extend([(ep, t, is_exit)] * weight)
            prev_cam = cam
    return pool


class WeightedSamplesNorthFix(Dataset):
    def __init__(self, latents, meta):
        assert not meta["is_augmented"][:92].any()
        self.archive = Samples(latents[:92], {k: v[:92] for k, v in meta.items()}, episodes=range(92))
        assert self.archive.starts == list(range(24))
        self.sources = dict(archive=self.archive, border=read_shard(SHARD, MANIFEST),
                            north=read_shard(DATA / "north_border_exit_shard.npz",
                                             OUT / "north_shard_manifest.json"))
        self.pools = {name: transition_pool(source) for name, source in self.sources.items()}
        self.stats = {}
        proposals = {}
        for name, pool in self.pools.items():
            frac = sum(is_exit for _, _, is_exit in pool) / len(pool)
            drop_rate = 0.70 * frac + 0.40 * (1 - frac)
            # A dropped shard transition can become an archived start. Compensate
            # for these transfers so the final samples have the requested mass.
            proposals[name] = SOURCE_MASS[name] / (1 - START_GIVEN_DROP * drop_rate)
            self.stats[name] = dict(sample_mass=SOURCE_MASS[name], weighted_pool=len(pool),
                                    unique_transitions=len(self.sources[name].episodes)
                                    * (self.sources[name].frames.shape[1] - 3),
                                    exit_fraction=frac, mean_drop_probability=drop_rate)
        proposals["archive"] = 1 - proposals["border"] - proposals["north"]
        self.names = tuple(self.sources)
        self.probs = [proposals[name] for name in self.names]
        for name in self.names:
            self.stats[name]["proposal_mass"] = proposals[name]
        print("Sampling", json.dumps(self.stats), flush=True)

    def __len__(self):
        return STEPS * GRAD_ACCUM * BATCH

    def __getitem__(self, index):
        rng = np.random.default_rng([7007, index])
        name = self.names[rng.choice(len(self.names), p=self.probs)]
        pool = self.pools[name]
        ep, t, is_exit = pool[rng.integers(len(pool))]
        drop = rng.random() < (0.70 if is_exit else 0.40)
        if drop and rng.random() < START_GIVEN_DROP:
            return self.archive.make_sample(int(rng.choice(self.archive.starts)), 0, True, rng)
        return self.sources[name].make_sample(ep, t, drop, rng)


def training_loss(model, batch):
    target, hist, mem, mask, action, bucket, shift, has_mem = (x.cuda(non_blocking=True) for x in batch)
    t = probe_schedule(torch.rand(len(target), device="cuda"))
    eps = torch.randn_like(target)
    with torch.autocast("cuda", dtype=DTYPE):
        pred = model(torch.lerp(target, eps, t[:, None, None, None]), t, hist, mem,
                     mask, action, bucket, shift, has_mem)
        return torch.nn.functional.mse_loss(pred.float(), eps - target)


def live_checks(name, m):
    if name.startswith("north_"):
        return dict(north_boundary=m["min_cam_y"] <= 347, north_sprite=m["min_vy"] <= 1,
                    return_y=m["final_cam_y"] >= 368, centered=m["final_vy"] in (9, 10))
    if name.startswith("west_"):
        return dict(west_boundary=m["min_cam_x"] <= 200, west_sprite=m["min_vx"] <= 16,
                    return_x=m["final_cam_x"] >= 230, centered=m["final_vx"] == 22)
    if name.startswith("east_"):
        return dict(east_boundary=m["max_cam_x"] >= 250, return_x=m["final_cam_x"] <= 234,
                    centered=m["final_vx"] == 22)
    if name.startswith("south_"):
        return dict(south_boundary=m["max_cam_y"] >= 375, return_y=m["final_cam_y"] <= 368,
                    centered=m["final_vy"] == 10)
    assert name == "collision_roof_u16_l16_d10"
    return dict(roof_blocks=m["final_cam_y"] <= 355)


@torch.inference_mode()
def live_suite(model, vae):
    rows, strip = [], []
    for name, actions, seeds in ROUTES:
        for seed in seeds:
            bank = SpatialMemoryBank(dtype=DTYPE)
            rng = torch.Generator("cuda").manual_seed(seed)
            zero = torch.zeros((1, 4, 32, 48), device="cuda", dtype=DTYPE)
            frame = model.sample_frame(zero.repeat(1, 3, 1, 1), zero, zero[:, :1],
                                       ACTION_START, 5, num_steps=6, generator=rng)
            hist = [frame] * 3
            bank.write_observation(frame, ema_alpha=0.0)
            poses = [(bank.cam_x, bank.cam_y, bank.player_vx, bank.player_vy)]
            capture = name == "north_u35_d35" and seed == 42
            tiles = [frame] if capture else []
            for t, action in enumerate(actions, 1):
                history = torch.cat(hist, dim=1)

                def sample(mem, mask, steps):
                    return model.sample_frame(history, mem, mask, action, 5,
                                              num_steps=steps, generator=rng)

                frame, _ = two_pass_step(bank, hist[0], action, sample, **ood.INFERENCE)
                hist = [frame, *hist[:2]]
                poses.append((bank.cam_x, bank.cam_y, bank.player_vx, bank.player_vy))
                if capture and t in TILES:
                    tiles.append(frame)
            metrics = {}
            for i, key in enumerate(("cam_x", "cam_y", "vx", "vy")):
                values = [p[i] for p in poses]
                metrics.update({f"min_{key}": min(values), f"max_{key}": max(values),
                                f"final_{key}": values[-1]})
            checks = live_checks(name, metrics)
            rows.append(dict(route=name, seed=seed, metrics=metrics, checks=checks,
                             passed=all(checks.values()), actions=actions, poses=poses))
            print(name, seed, checks, poses[-1], flush=True)
            if capture:
                rgb = decode_latents_to_uint8(vae, torch.cat(tiles), ood.SCALE)
                strip = [(frame, poses[t]) for frame, t in zip(rgb, TILES)]
    assert len(rows) == 9 and len(strip) == len(TILES)
    return rows, strip


def gates(held, stress, live):
    h, p = held["pooled"], stress["pooled"]
    wall, explore = (stress["per_trajectory"][k] for k in ("wall_ram_sequence", "long_random_explore"))
    event = held["ep95_t40"]
    return dict(held_psnr=held["mean"]["rgb_psnr_db"] >= 34.5,
                held_camera=h["camera_correct"] == h["camera_total"] == 240,
                held_collision=h["collision_correct"] == h["collision_total"] == 10,
                ep95_t40=event["collided"] and tuple(event["gt"]) == tuple(event["final"]["delta"]) == ood.ZERO,
                wall_psnr=wall["rgb_psnr_db"] >= 33, wall_collision=wall["collision_correct"] == 24,
                explore_psnr=explore["rgb_psnr_db"] >= 30, explore_camera=explore["camera_correct"] == 120,
                ood_psnr=p["rgb_psnr_db"] >= 18.0, ood_camera=p["camera_correct"] >= 650,
                ood_border=p["border_move_correct"] >= 120, ood_collision=p["collision_correct"] >= 42,
                live_all=len(live) == 9 and all(r["passed"] for r in live))


def save_comparison(before, after, step, promoted):
    width, height, gutter, band = 384, 256, 210, 36
    canvas = Image.new("RGB", (gutter + len(TILES)*width, band + 2*(height+band)), "#17212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for i, t in enumerate(TILES):
        draw.text((gutter + (i+0.5)*width, band//2), f"t = {t}", font=font, anchor="mm")
    label = "After · Promoted" if promoted else "Candidate · Ineligible"
    for i, (title, tiles) in enumerate((("Before · Wave 6", before), (label, after))):
        y = band + i*(height+band)
        info = "U35+D35 · seed 42" + (f"\nEMA step {step}" if i else "")
        draw.multiline_text((8, y + 84), title + "\n" + info, font=font, spacing=7)
        for j, (rgb, (cx, cy, vx, vy)) in enumerate(tiles):
            x = gutter + j*width
            canvas.paste(Image.fromarray(rgb), (x, y))
            draw.text((x+width//2, y+height+band//2), f"cam=({cx},{cy})   p=({vx},{vy})",
                      font=font, anchor="mm")
    disk_check(canvas.width * canvas.height * 4)
    canvas.save(NORTH_SHEET)


def persist(report):
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    disk_check(len(content.encode()))
    with tempfile.NamedTemporaryFile(mode="w", dir=OUT, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.replace(tmp, REPORT)
        finally:
            tmp.unlink(missing_ok=True)


def promote(model, report):
    size = report["baseline_bytes"]
    disk_check(size + (8 << 20))
    with tempfile.TemporaryDirectory(dir=CKPT.parent) as directory:
        path = Path(directory) / "ema.pt"
        model.save_checkpoint(str(path))
        if path.stat().st_size != size:
            raise RuntimeError("Staged checkpoint size differs from the baseline")
        expected = sha256(path)
        if CKPT.stat().st_size != size or sha256(CKPT) != report["baseline_sha256"]:
            raise RuntimeError("Deployed checkpoint changed during training")
        disk_check()
        os.replace(path, CKPT)
    if CKPT.stat().st_size != size or sha256(CKPT) != expected:
        raise RuntimeError("Checkpoint integrity check failed after replacement")
    return expected


def train(report):
    check_gpu()
    report.update(baseline_bytes=CKPT.stat().st_size, baseline_sha256=sha256(CKPT),
                  free_bytes_at_start=disk_check(), promoted=False, history=[],
                  training=dict(steps=STEPS, batch=BATCH, grad_accum=GRAD_ACCUM, samples=STEPS*BATCH*GRAD_ACCUM,
                                lr=[1.2e-5, 3e-6], weight_decay=1e-4, grad_clip=1.0,
                                dtype=str(DTYPE), ema_alpha=0.01,
                                ema_interval=10, eval_steps=EVAL_STEPS, seed=46),
                  inference=dict(**ood.INFERENCE, live_dtype=str(DTYPE), benchmark_dtype=str(ood.DTYPE)))
    torch.manual_seed(46)
    torch.set_num_threads(4)
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz", allow_pickle=False) as archive:
        meta = dict(archive)
    dataset = WeightedSamplesNorthFix(latents, meta)
    report["sampling"] = dict(sources=dataset.stats, start_given_drop=START_GIVEN_DROP,
                              exit_drop=0.70, other_drop=0.40, start_episodes=[0, 23])
    persist(report)
    batches = iter(DataLoader(dataset, batch_size=BATCH, num_workers=4, persistent_workers=True, pin_memory=True))
    snapshot = ood.pretrained_snapshot("sd2")
    with torch.inference_mode():
        episodes = ood.generate()
        ood.encode_offline(episodes, snapshot)
    torch.cuda.empty_cache()
    vae = ood.load_vae(snapshot).requires_grad_(False).cuda()
    model = EditableWorldModel(sd2_snapshot=snapshot, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    ema = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    baseline_live, before = live_suite(model.cuda().half().eval(), vae)
    report["baseline"] = dict(step=0, live=baseline_live, live_passes=sum(r["passed"] for r in baseline_live))
    persist(report)
    vae.cpu()
    model.float().train()
    model.unet.enable_gradient_checkpointing()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-5, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS-1, eta_min=3e-6)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, growth_interval=STEPS+1)
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    best_key = best_weights = None
    for step in range(1, STEPS+1):
        opt.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            loss = training_loss(model, next(batches)) / GRAD_ACCUM
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        if step < STEPS:
            scheduler.step()
        if step % 10 == 0:
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), 0.01)
        if step == 1 or step % 100 == 0:
            print("Step", step, "loss", float(loss.detach()) * GRAD_ACCUM, "free bytes", disk_check(), flush=True)
        if step not in EVAL_STEPS:
            continue
        check_gpu()
        opt.zero_grad(set_to_none=True)
        training_weights = {k: v.cpu() for k, v in model.state_dict().items()} if step < STEPS else None
        move_moments(opt, "cpu")
        for k, v in model.state_dict().items():
            v.copy_(ema[k].half())
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        held, _ = evaluate(model.eval(), vae.cuda(), latents, meta, record_events=True,
                           strip_times=(), **ood.INFERENCE)
        held["ep95_t40"] = next(e for e in held["per_episode"][95]["events"] if e["t"] == 40)
        held["pooled"] = {k: sum(r[k] for r in held["per_episode"].values()) for k in
                          ("camera_correct", "camera_total", "collision_correct", "collision_total")}
        stress, ood_strip = evaluate_ood(model, vae, episodes)
        live, north_strip = live_suite(model.half(), vae)
        checks = gates(held, stress, live)
        exact_north_center = sum(r["route"].startswith("north_") and r["metrics"]["final_vy"] == 10 for r in live)
        rank = (sum(r["passed"] for r in live), exact_north_center, stress["pooled"]["rgb_psnr_db"],
                stress["pooled"]["camera_accuracy"], held["mean"]["rgb_psnr_db"])
        row = dict(step=step, heldout=held, ood=stress, live=live, gate_checks=checks,
                   eligible=all(checks.values()), rank=rank)
        report["history"].append(row)
        persist(report)
        print("Evaluation", step, rank, checks, flush=True)
        key = (row["eligible"], rank)
        if best_key is None or key > best_key:
            best_key, selected, after, strips = key, row, north_strip, ood_strip
            if row["eligible"]:
                best_weights = {k: v.half().cpu() for k, v in ema.items()}
        if step < STEPS:
            vae.cpu()
            model.float().load_state_dict(training_weights)
            del training_weights
            torch.cuda.empty_cache()
            move_moments(opt, "cuda")
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            model.train()

    assert [r["step"] for r in report["history"]] == list(EVAL_STEPS)
    report["selected_step"] = selected["step"]
    if selected["eligible"]:
        model.load_state_dict(best_weights)
        deployed = promote(model, report)
        report.update(promoted=True, promoted_step=selected["step"], deployed_sha256=deployed)
    else:
        deployed = sha256(CKPT)
        if deployed != report["baseline_sha256"] or CKPT.stat().st_size != report["baseline_bytes"]:
            raise RuntimeError("Baseline integrity check failed")
        report.update(deployed_sha256=deployed, selection="highest-ranked ineligible candidate for diagnostics")
    report.update(deployed_bytes=CKPT.stat().st_size, free_bytes_after_selection=disk_check())
    persist(report)
    save_comparison(before, after, selected["step"], report["promoted"])
    disk_check(40 << 20)
    ood.save_sheet(selected["ood"]["per_trajectory"], strips, OOD_SHEET)
    report["visuals"] = [str(p.relative_to(ROOT)) for p in (NORTH_SHEET, OOD_SHEET)]
    persist(report)


def engine_check(report):
    check_gpu()
    from src.world_engine import WorldEditEngine
    if not report["promoted"] or sha256(CKPT) != report["deployed_sha256"]:
        raise RuntimeError("Expected the promoted checkpoint")
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom")
    assert Path(engine.world_model_ckpt).resolve() == CKPT
    result = engine.reset(42)
    poses = [result["cam_pos"]]
    for action in NORTH:
        poses.append(engine.step(action)["cam_pos"])
    passed = poses[-1][1] >= 368
    report["post_promotion_engine"] = dict(seed=42, cam_positions=poses, final_cam_y=poses[-1][1], passed=passed)
    persist(report)
    if not passed:
        raise RuntimeError("Promoted checkpoint failed the end-to-end north return")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    disk_check()
    report = {}
    try:
        if sys.argv[1:] == ["--engine-check"]:
            report = json.loads(REPORT.read_text())
            engine_check(report)
        elif not sys.argv[1:]:
            train(report)
            if report["promoted"]:
                os.execv(sys.executable, [sys.executable, __file__, "--engine-check"])
        else:
            raise SystemExit("Unexpected command-line arguments")
    except Exception as exc:
        if report:
            report["error"] = repr(exc)
            persist(report)
        raise
