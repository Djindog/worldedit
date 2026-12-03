"""Train the lightweight LatentOdometryNet for engine-free camera/player tracking & collision prediction.

Trained on both clean and persistent-edit augmented episodes with latent noise augmentation so
it generalizes cleanly to autoregressive rollouts and Phase 2 edited scenes.
Trains in ~60-90 seconds on A100-20C.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.odometry import DELTA_TO_CLASS, LatentOdometryNet

from src.paths import project_path


def main() -> None:
    t0 = time.perf_counter()
    default_ds = (
        project_path("data/expanded_world_dataset")
        if os.path.exists(project_path("data/expanded_world_dataset/dataset_info.json"))
        else project_path("data/papertown_dataset")
    )
    data_dir = os.environ.get("WORLD_DATA_DIR", default_ds)
    ckpt_dir = project_path('checkpoints/odometry')
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"Training LatentOdometryNet on dataset: {data_dir}")

    latents = np.load(os.path.join(data_dir, "latents.npy"))  # (E, T, 4, 32, 48) fp16
    meta = np.load(os.path.join(data_dir, "meta.npz"))
    info_path = os.path.join(data_dir, "dataset_info.json")
    ds_info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    actions = meta["actions"]
    x = meta["x"]
    y = meta["y"]
    cam_x = meta["cam_x"]
    cam_y = meta["cam_y"]

    E, T = actions.shape
    step_native = 4

    # Compute exact integer delta labels for t = 2..T-1
    d_cam_x = (cam_x[:, 2:] - cam_x[:, 1:-1]) // step_native
    d_cam_y = (cam_y[:, 2:] - cam_y[:, 1:-1]) // step_native
    d_pl_x = (x[:, 2:] - x[:, 1:-1]) // step_native
    d_pl_y = (y[:, 2:] - y[:, 1:-1]) // step_native

    cam_cls = np.zeros((E, T - 2), dtype=np.int64)
    pl_cls = np.zeros((E, T - 2), dtype=np.int64)
    for (dx, dy), cid in DELTA_TO_CLASS.items():
        cam_cls[(d_cam_x == dx) & (d_cam_y == dy)] = cid
        pl_cls[(d_pl_x == dx) & (d_pl_y == dy)] = cid

    # Hold out validation episodes from dataset_info.json (or legacy fallback)
    val_eps = ds_info.get("val_eps", list(range(88, 96)) + list(range(156, 160)))
    val_set = set(val_eps)
    train_eps = [e for e in range(E) if e not in val_set]
    print(f"Odometry train eps: {len(train_eps)}, val eps: {len(val_eps)}")

    device = torch.device("cuda")
    model = LatentOdometryNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    total_steps = int(os.environ.get("ODOM_STEPS", "3500" if E > 200 else "2500"))
    batch_size = 128
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    # Pre-build index arrays for fast sampling (oversample collision transitions slightly for crisp obstacle stopping)
    train_pairs = []
    for e in train_eps:
        for t in range(2, T):
            train_pairs.append((e, t))
    train_pairs = np.array(train_pairs, dtype=np.int32)

    val_pairs = []
    for e in val_eps:
        for t in range(2, T):
            val_pairs.append((e, t))
    val_pairs = np.array(val_pairs, dtype=np.int32)

    rng = np.random.default_rng(42)

    def evaluate() -> dict:
        model.eval()
        correct_cam = 0
        correct_pl = 0
        correct_col = 0
        total_col = 0
        total = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(val_pairs), 256):
                batch = val_pairs[i : i + 256]
                es, ts = batch[:, 0], batch[:, 1]
                z1 = torch.from_numpy(latents[es, ts - 1]).to(device, dtype=torch.bfloat16)
                z2 = torch.from_numpy(latents[es, ts - 2]).to(device, dtype=torch.bfloat16)
                act = torch.from_numpy(actions[es, ts].astype(np.int64)).to(device)
                y_cam = torch.from_numpy(cam_cls[es, ts - 2]).to(device)
                y_pl = torch.from_numpy(pl_cls[es, ts - 2]).to(device)
                lc, lp = model(z1, z2, act)
                pc = lc.argmax(dim=-1)
                pp = lp.argmax(dim=-1)
                correct_cam += int((pc == y_cam).sum().item())
                correct_pl += int((pp == y_pl).sum().item())
                # Collision recall/acc: moving action requested (act > 0) but player stayed still (y_pl == 0)
                col_mask = (act > 0) & (y_pl == 0)
                if col_mask.any():
                    correct_col += int((pp[col_mask] == 0).sum().item())
                    total_col += int(col_mask.sum().item())
                total += len(batch)
        return {
            "val_cam_acc": round(correct_cam / total, 4),
            "val_player_acc": round(correct_pl / total, 4),
            "val_collision_recall": round(correct_col / max(total_col, 1), 4),
        }

    best_acc = 0.0
    best_metrics = {}
    for step in range(1, total_steps + 1):
        model.train()
        idx = rng.integers(0, len(train_pairs), size=batch_size)
        batch = train_pairs[idx]
        es, ts = batch[:, 0], batch[:, 1]

        z1 = torch.from_numpy(latents[es, ts - 1]).to(device, dtype=torch.bfloat16)
        z2 = torch.from_numpy(latents[es, ts - 2]).to(device, dtype=torch.bfloat16)
        # Latent noise augmentation for rollout robustness
        sigma = torch.rand((batch_size, 1, 1, 1), device=device, dtype=torch.bfloat16) * 0.12
        z1 = z1 + torch.randn_like(z1) * sigma
        z2 = z2 + torch.randn_like(z2) * sigma

        act = torch.from_numpy(actions[es, ts].astype(np.int64)).to(device)
        y_cam = torch.from_numpy(cam_cls[es, ts - 2]).to(device)
        y_pl = torch.from_numpy(pl_cls[es, ts - 2]).to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lc, lp = model(z1, z2, act)
            loss = F.cross_entropy(lc, y_cam) + F.cross_entropy(lp, y_pl)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 500 == 0 or step == total_steps:
            m = evaluate()
            score = 0.5 * (m["val_cam_acc"] + m["val_player_acc"])
            if score >= best_acc:
                best_acc = score
                best_metrics = m
                torch.save(model.state_dict(), os.path.join(ckpt_dir, "odometry.pt"))
            print(
                f"Step {step:4d}/{total_steps} | loss={loss.item():.4f} | "
                f"cam_acc={m['val_cam_acc']:.4f} | pl_acc={m['val_player_acc']:.4f} | "
                f"col_recall={m['val_collision_recall']:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    best_metrics["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(ckpt_dir, "metrics.json"), "w") as f:
        json.dump(best_metrics, f, indent=2)
    print("ODOMETRY TRAINING COMPLETE:", json.dumps(best_metrics))


if __name__ == "__main__":
    main()
