"""Continue the Wave 2 NCC checkpoint on clean Paper Town episodes 0 through 91."""
import json
import os
from pathlib import Path
import shutil
import sys

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import DataLoader

from scripts.train_stage1_ncc_mem import (
    BATCH, CKPT, DATA, EPISODES, EditableWorldModel, Samples, evaluate, gt_delta,
    load_vae, loss_for, pretrained_snapshot,
)
from scripts.train_stage1_ncc_mem_w2 import probe_schedule, save_ema

STEPS = 2500
GRAD_ACCUM = 2
STRIP_TIMES = (3, 18, 40, 62)
OUT = ROOT / "outputs/wave4"
REPORT = OUT / "stage1_ncc_mem_w4_eval.json"
STRIP = OUT / "qa_w4_ncc_stage1_strip.png"


class WeightedSamplesW4(Samples):
    def __init__(self, latents, meta):
        super().__init__(latents[:92], {k: v[:92] for k, v in meta.items()},
                         episodes=range(92))
        self.pool = []
        for ep in self.episodes:
            prev_cam = gt_delta(self.meta, ep, 2)[:2]
            for t in range(3, self.frames.shape[1]):
                delta = gt_delta(self.meta, ep, t)
                cam, player = delta[:2], delta[2:]
                border = cam == (0, 0) and player != (0, 0)
                exiting = prev_cam == (0, 0) and cam != (0, 0)
                if self.meta["collided"][ep, t]:
                    weight = 8
                elif border or exiting:
                    weight = 4
                elif t > 3 and self.meta["collided"][ep, t - 1]:
                    weight = 2
                else:
                    weight = 1
                self.pool.extend([(ep, t)] * weight)
                prev_cam = cam

    def __len__(self):
        return STEPS * BATCH * GRAD_ACCUM

    def __getitem__(self, index):
        rng = np.random.default_rng([2027, index])
        drop = rng.random() < 0.40
        if drop and rng.random() < 0.08 / 0.40:
            ep, t = int(rng.choice(self.starts)), 0
        else:
            ep, t = self.pool[rng.integers(len(self.pool))]
        return self.make_sample(ep, t, drop, rng)


def save_strip(strips, step):
    h, w = strips[92][0][0].shape[:2]
    canvas = Image.new("RGB", (160 + len(STRIP_TIMES)*w, 40 + len(EPISODES)*2*h), "#19212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    for i, t in enumerate(STRIP_TIMES):
        draw.text((160 + (i + 0.5)*w, 20), f"t={t}", font=font, anchor="mm")
    for i, ep in enumerate(EPISODES):
        for j, frames in enumerate(strips[ep]):
            y = 40 + (2*i + j)*h
            label = "Ground truth" if j == 0 else f"Wave 4 +{step}"
            draw.multiline_text((8, y + h//2 - 22), f"Ep {ep}\n{label}", font=font)
            for col, frame in enumerate(frames):
                canvas.paste(Image.fromarray(frame), (160 + col*w, y))
    canvas.save(STRIP)


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    batches = iter(DataLoader(WeightedSamplesW4(latents, meta), batch_size=BATCH,
                              num_workers=4, pin_memory=True, persistent_workers=True))
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    ema = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    vae = load_vae(snap)
    model.cuda().train()
    model.unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-5, weight_decay=1e-4,
                                  foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=5e-6)
    best_promoted = 33.35
    best_evaluated = -float("inf")
    inference = dict(probe_steps=1, eps=0.01, protect=True)
    report = dict(inference=inference, promoted=False, history=[])
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            loss = loss_for(model, next(batches), probe_schedule) / GRAD_ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 10 == 0:
            decay = min(0.999**10, (2500 + step) / (2510 + step))
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), 1 - decay)
        if step == 1 or step % 100 == 0:
            print(step, "last microbatch loss", loss.item() * GRAD_ACCUM, flush=True)
        if step not in (1250, 2500):
            continue

        optimizer.zero_grad(set_to_none=True)
        live = {k: v.cpu() for k, v in model.state_dict().items()} if step < STEPS else {}
        for state in optimizer.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = state[k].cpu()
        for k, v in model.state_dict().items():
            v.copy_(ema[k].half())
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        row, strips = evaluate(model.eval(), vae.cuda(), latents, meta, record_events=True,
                               strip_times=STRIP_TIMES, **inference)
        trace = next(e for e in row["per_episode"][95]["events"] if e["t"] == 40)
        rows = row["per_episode"].values()
        row["pooled"] = {}
        for metric in ("camera", "collision"):
            correct, total = metric + "_correct", metric + "_total"
            row["pooled"].update({key: sum(r[key] for r in rows) for key in (correct, total)})
            for r in rows:
                r[metric + "_accuracy"] = r[correct] / r[total] if r[total] else None
        for r in rows:
            del r["events"]
        score = row["mean"]["rgb_psnr_db"]
        cam_ok = row["mean"]["camera_accuracy"] * 240 >= 237.9
        coll_ok = row["mean"]["collision_accuracy"] >= 0.90
        promote = score > best_promoted and cam_ok and coll_ok
        row.update(step=step, cumulative_step=2500 + step, ep95_t40=trace,
                   checkpoint_updated=promote, previous_best_promoted=best_promoted)
        if promote:
            save_ema(model)
            free = shutil.disk_usage(CKPT.parent).free
            if free < 512 * 1024**2:
                raise OSError(f"Only {free} bytes free after checkpoint replacement")
            row["free_bytes_after_overwrite"] = free
            best_promoted = score
            report.update(promoted=True, promoted_step=step)
        if score > best_evaluated:
            save_strip(strips, step)
            best_evaluated = score
            report.update(strip_step=step, strip_rgb_psnr_db=score)
        report["history"].append(row)
        report["best_promoted"] = best_promoted
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        if step < STEPS:
            vae.cpu()
            model.load_state_dict(live)
            del live
            torch.cuda.empty_cache()
            for state in optimizer.state.values():
                for k in ("exp_avg", "exp_avg_sq"):
                    state[k] = state[k].cuda()
            torch.backends.cudnn.benchmark = True
            model.train()


if __name__ == "__main__":
    train()
