"""Paper Town Stage 1 training and held-out two-pass NCC evaluation."""

import os

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
import json
import math
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scripts.eval_stage1_no_odom import EPISODES, STRIP_TIMES, TIMES, DTYPE, decode, strip_frames
from scripts.train_stage1_papertown_no_odom import VAL_EPS, load_vae
from src.latent_ncc import DATA, check_cpu, gt_delta, two_pass_step
from src.paths import pretrained_snapshot
from src.spatial_memory import SpatialMemoryBank, build_training_memory_view
from src.world_model import EditableWorldModel, ACTION_START

CKPT = ROOT / "checkpoints/world_model/world_model_papertown_ncc_mem.pt"
OUT = ROOT / "outputs/strategy_c"
BATCH = 16
STEPS = 3000


class Samples(Dataset):
    def __init__(self, latents, meta, *, episodes=None):
        self.frames = torch.from_numpy(latents)
        self.meta = meta
        self.episodes = (sorted(set(range(len(latents))) - VAL_EPS)
                         if episodes is None else list(episodes))
        self.starts = [
            e for e in self.episodes if e < 24 and not meta["is_augmented"][e]
        ]
        self.coords = [torch.from_numpy(meta[k]) for k in ("cam_x", "cam_y", "x", "y")]
        # All trajectories must have grid-aligned coordinates and physical player deltas.
        for coords in self.coords:
            values = coords[self.episodes]
            if (
                values.shape != (len(self.episodes), self.frames.shape[1])
                or (values % 4).any()
                or (values.diff().abs() > 4).any()
            ):
                raise ValueError("Invalid training trajectory")

    def __len__(self):
        return STEPS * BATCH * 2

    def __getitem__(self, index):
        rng = np.random.default_rng([42, index])
        drop = np.random.default_rng([17, index // BATCH]).random() < 0.35
        start = drop and rng.random() < 0.08 / 0.35
        ep = int(rng.choice(self.starts if start else self.episodes))
        t = 0 if start else int(rng.integers(3, self.frames.shape[1]))
        return self.make_sample(ep, t, drop, rng)

    def make_sample(self, ep, t, drop, rng):
        frames = self.frames[ep]
        start = t == 0
        target = frames[t].float()
        mem, mask = build_training_memory_view(
            frames, *(c[ep] for c in self.coords), t, drop_mem_prob=float(drop), rng=rng
        )
        hist = (
            torch.zeros(12, *target.shape[1:])
            if start
            else frames[t - 3 : t].flip((0,)).flatten(0, 1).float()
        )
        bucket = int(rng.integers(1, 10)) if not start and rng.random() < 0.70 else 0
        if bucket:
            hist.add_(
                torch.from_numpy(rng.standard_normal(hist.shape, dtype=np.float32)),
                alpha=bucket * 0.035,
            )
        return (
            target,
            hist,
            mem.float(),
            mask.float(),
            ACTION_START if start else int(self.meta["actions"][ep, t]),
            bucket,
            5,
            int(not drop),
        )


def legacy_timesteps(p):
    return torch.where(
        p < 0.25,
        1.0,
        torch.where(
            p < 0.5,
            torch.randint(1, 5, p.shape, device="cuda") * 0.25,
            torch.randn_like(p).sigmoid(),
        ),
    )


def loss_for(model, batch, schedule=legacy_timesteps):
    target, hist, mem, mask, action, bucket, shift, has_mem = (
        x.cuda(non_blocking=True) for x in batch
    )
    t = schedule(torch.rand(len(target), device="cuda"))
    eps = torch.randn_like(target)
    with torch.autocast("cuda", dtype=DTYPE):
        v = model(
            torch.lerp(target, eps, t[:, None, None, None]),
            t,
            hist,
            mem,
            mask,
            action,
            bucket,
            shift,
            has_mem,
        )
        return torch.nn.functional.mse_loss(v.float(), eps - target)


@torch.inference_mode()
def episode(model, vae, latents, meta, ep, record_events=False, strip_times=STRIP_TIMES, **inference):
    gt = torch.from_numpy(latents[ep, :63]).cuda()
    seed = gt[:3].to(DTYPE)
    bank = SpatialMemoryBank(device=seed.device, dtype=DTYPE)
    bank.player_vx = int(meta["x"][ep, 0] - meta["cam_x"][ep, 0]) // 4
    bank.player_vy = int(meta["y"][ep, 0] - meta["cam_y"][ep, 0] - 16) // 4
    for s in range(3):
        if s:
            bank.advance_pose(*gt_delta(meta, ep, s))
        bank.write_observation(seed[s : s + 1])
    hist = list(seed.flip((0,)).split(1))
    gen = torch.Generator("cuda").manual_seed(42)
    predictions, deltas, events = [], [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=DTYPE):
        for t in TIMES:
            action = int(meta["actions"][ep, t])
            history = torch.cat(hist, dim=1)

            def sample(mem, mask, steps):
                return model.sample_frame(
                    history, mem, mask, action, 5, num_steps=steps, generator=gen
                )

            record = record_events and (meta["collided"][ep, t] or (ep == 92 and 12 <= t <= 25))
            trace = {} if record else None
            frame, delta = two_pass_step(bank, hist[0], action, sample, trace=trace, **inference)
            if record:
                events.append(dict(t=t, action=action, gt=gt_delta(meta, ep, t),
                                   collided=bool(meta["collided"][ep, t]), **trace))
            hist = [frame, *hist[:2]]
            predictions.append(frame)
            deltas.append(delta)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000 / len(TIMES)
    rgb = decode(vae, torch.cat(predictions))
    target = decode(vae, gt[3:])
    diff = np.subtract(rgb, target, dtype=np.float32)
    mse = np.square(diff, out=diff).mean(dtype=np.float64)
    truth = [gt_delta(meta, ep, t) for t in TIMES]
    collisions = [i for i, t in enumerate(TIMES) if meta["collided"][ep, t]]
    hits = sum(deltas[i] == truth[i] for i in collisions)
    row = dict(
        rgb_psnr_db=10 * math.log10(255**2 / max(mse, 1e-6)),
        ms_per_frame=ms,
        camera_correct=sum(a[:2] == b[:2] for a, b in zip(deltas, truth)),
        camera_total=len(TIMES),
        collision_correct=hits,
        collision_total=len(collisions),
    )
    if record_events:
        row['events'] = events
    return row, (strip_frames(target, strip_times), strip_frames(rgb, strip_times))


def evaluate(model, vae, latents, meta, **inference):
    rows, strips = {}, {}
    for ep in EPISODES:
        rows[ep], strips[ep] = episode(model, vae, latents, meta, ep, **inference)
    mean = {
        k: float(np.mean([r[k] for r in rows.values()]))
        for k in ("rgb_psnr_db", "ms_per_frame")
    }
    for k in ("camera", "collision"):
        mean[k + "_accuracy"] = sum(r[k + "_correct"] for r in rows.values()) / sum(
            r[k + "_total"] for r in rows.values()
        )
    return dict(per_episode=rows, mean=mean), strips


def train():
    if CKPT.exists():
        raise FileExistsError(CKPT)
    correct, total = check_cpu()["camera"]
    if correct / total < 0.98:
        raise RuntimeError("NCC gate failed")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    latents = np.load(DATA / "latents.npy")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    batches = iter(
        DataLoader(
            Samples(latents, meta),
            batch_size=BATCH,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )
    )
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT.with_name("world_model_papertown_v1.pt")))
    ema = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    vae = load_vae(snap)
    model.cuda().train()
    model.unet.enable_gradient_checkpointing()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5, weight_decay=1e-4, foreach=False
    )
    history, best = [], -math.inf
    start, last = time.perf_counter(), 0
    for step in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = 5e-5 * (
            step / 150
            if step <= 150
            else 0.55 + 0.45 * math.cos(math.pi * (step - 150) / (STEPS - 150))
        )
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(2):
            loss = loss_for(model, next(batches)) / 2
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 10 == 0:
            decay = min(0.999**10, (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), 1 - decay)
        if step in (1, 20) or step % 100 == 0:
            print(
                f"step {step} loss {loss_sum:.5f} {(time.perf_counter() - start) / (step - last):.3f} s/step",
                flush=True,
            )
            start, last = time.perf_counter(), step
        if step % 1000:
            continue
        opt.zero_grad(set_to_none=True)
        live = {k: v.cpu() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        # Free the training GPU workspace while keeping all Adam moments in RAM.
        for state in opt.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = state[k].cpu()
        torch.cuda.empty_cache()
        model.eval()
        row, _ = evaluate(model, vae.cuda(), latents, meta)
        row["step"] = step
        history.append(row)
        if row["mean"]["rgb_psnr_db"] > best:
            with tempfile.TemporaryDirectory(dir=CKPT.parent) as tmp:
                path = Path(tmp) / "ema.pt"
                model.save_checkpoint(str(path))
                os.replace(path, CKPT)
            best = row["mean"]["rgb_psnr_db"]
        (OUT / "stage1_ncc_mem_eval.json").write_text(
            json.dumps(dict(history=history), indent=2, allow_nan=False)
        )
        print(json.dumps(row), flush=True)
        vae.cpu()
        model.load_state_dict(live)
        del live
        torch.cuda.empty_cache()
        for state in opt.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = state[k].cuda()
        model.train()
        start = time.perf_counter()


if __name__ == "__main__":
    train()
    # Release training allocations before graph capture in the live engine.
    os.execv(sys.executable, [sys.executable, str(ROOT / "scripts/eval_stage1_ncc_mem.py")])
