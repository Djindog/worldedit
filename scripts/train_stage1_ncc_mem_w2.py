"""Case C fine-tune. Only a qualifying fp16 EMA may replace the Phase B model."""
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
import torch
from torch.utils.data import DataLoader
from scripts.diag_ncc_ep92 import OUT as DIAGNOSTIC, checkpoint_sha256, options
from scripts.train_stage1_ncc_mem import (
    BATCH, CKPT, DATA, EditableWorldModel, Samples, evaluate, gt_delta,
    load_vae, loss_for, pretrained_snapshot,
)

STEPS = 2500


class WeightedSamples(Samples):
    def __init__(self, latents, meta):
        super().__init__(latents, meta)
        self.pool = []
        for ep in self.episodes:
            prev_cam = None
            for t in range(3, self.frames.shape[1]):
                delta = gt_delta(meta, ep, t)
                cam, player = delta[:2], delta[2:]
                border = cam == (0, 0) and player != (0, 0)
                exiting = prev_cam == (0, 0) and cam != (0, 0)
                weight = 5 if meta["collided"][ep, t] else 3 if border or exiting else 1
                self.pool.extend([(ep, t)] * weight)
                prev_cam = cam

    def __len__(self):
        return STEPS * BATCH * 2

    def __getitem__(self, index):
        rng = np.random.default_rng([2026, index])
        drop = rng.random() < 0.40
        if drop and rng.random() < 0.08 / 0.40:
            ep, t = int(rng.choice(self.starts)), 0
        else:
            ep, t = self.pool[rng.integers(len(self.pool))]
        return self.make_sample(ep, t, drop, rng)


def probe_schedule(p):
    t = torch.randn_like(p).sigmoid()
    t = torch.where(p < 0.6, torch.randint(1, 4, p.shape, device=p.device) / 3, t)
    t = torch.where(p < 0.4, torch.randint(1, 3, p.shape, device=p.device) / 2, t)
    return torch.where(p < 0.2, 1.0, t)


def save_ema(model):
    reserve = 512 * 1024**2
    old_size = CKPT.stat().st_blocks * 512
    if shutil.disk_usage(CKPT.parent).free < old_size + reserve:
        raise OSError("Insufficient temporary checkpoint space")
    with tempfile.TemporaryDirectory(dir=CKPT.parent) as directory:
        tmp = Path(directory) / "ema.pt"
        model.save_checkpoint(str(tmp))
        free = shutil.disk_usage(CKPT.parent).free
        if free < reserve or free + old_size < 2.3 * 1024**3:
            raise OSError("Insufficient checkpoint replacement space")
        os.replace(tmp, CKPT)
        print("Free bytes after replacement", shutil.disk_usage(CKPT.parent).free, flush=True)


def train():
    diag = json.loads(DIAGNOSTIC.read_text())
    if diag["case"] != "C":
        raise RuntimeError(f"Training requires Case C. Found {diag['case']}")
    if diag["checkpoint_sha256"] != checkpoint_sha256():
        raise RuntimeError("Checkpoint differs from the diagnosed model")
    inference = options(diag["winner"])
    best = max(19.1688, next(r["mean_psnr_db"] for r in diag["sweep"]
                             if r["config"] == diag["winner"]))
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    batches = iter(DataLoader(WeightedSamples(latents, meta), batch_size=BATCH,
                              num_workers=4, pin_memory=True, persistent_workers=True))
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    ema = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    vae = load_vae(snap)
    model.cuda().train()
    model.unet.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4, foreach=False)
    history = []
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(2):
            loss = loss_for(model, next(batches), probe_schedule) / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0:
            decay = min(0.999**10, (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                ema[k].lerp_(v.detach().cpu().float(), 1 - decay)
        if step == 1 or step % 100 == 0:
            print(step, "last microbatch loss", 2 * loss.item(), flush=True)
        if step not in (1250, 2500):
            continue
        optimizer.zero_grad(set_to_none=True)
        live = {k: v.cpu() for k, v in model.state_dict().items()}
        for state in optimizer.state.values():
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = state[k].cpu()
        # Score precisely the weights that will be serialized.
        for k, v in model.state_dict().items():
            v.copy_(ema[k].half())
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        row, _ = evaluate(model.eval(), vae.cuda(), latents, meta, **inference)
        score = row["mean"]["rgb_psnr_db"]
        row.update(step=step, checkpoint_updated=score > best)
        if score > best:
            save_ema(model)
            best = score
        history.append(row)
        (DIAGNOSTIC.parent / "ncc_w2_training.json").write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(step, row["mean"], flush=True)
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
