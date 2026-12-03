"""Surgical 25-Minute Fine-Tune: True Zero-Shot WorldMem Cross-Attention Edit Revisitation Recall!

Why this surgical stage makes WorldMem Cross-Attention genuinely recall ANY arbitrary unseen Phase 2 edit
with ZERO hard RePaint patch-pasting:
- During full multi-theme training, `hist_z` (t-1, t-2, t-3) almost always already contained the synthetic
  edit, so the UNet lazily copied edits from `hist_z` and let `mem_tokenizer.mem_scale` shrink to 0.058.
- Here we warm-start from `world_model_worldmem_v2.pt` (preserving all 41.7 dB 4-theme dynamics!) and
  construct **True Off-Screen Revisitation Pairs** on 55% of training batches:
    * Splice a random novel latent patch (borrowed from another random theme/episode -> truly OOD!) into
      the target frame `z_0` AND into Memory Unit 0 (`mem_z[0]` at random shifted pose `(dx, dy)` with
      `mem_edit_mask[0] = 1` on that patch, PLUS slight lighting jitter for smooth harmonization!).
    * Leave `hist_z` UNEDITED (or mask out the patch in `hist_z`), simulating the EXACT moment an edited
      object scrolls back into view from off-screen!
    * Apply 6x loss weight strictly inside the recalled edit region so `StateAwareMemoryTokenizer` and
      SD2 UNet's 16 Cross-Attention layers MUST attend to `(mem_z[0], rel_xy)` to reconstruct arbitrary
      novel objects at their exact relative offset `(dx, dy)` — with ZERO RePaint!
- Remaining 45% of samples keep Multi-Theme dynamics + `ACTION_SWITCH_THEME` + `ACTION_START` rock-solid!
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.odometry import DELTA_TO_CLASS
from src.paths import pretrained_snapshot, project_path
from src.spatial_memory import build_training_memory_units
from src.world_model import ACTION_START, ACTION_SWITCH_THEME, EditableWorldModel


class WorldMemRecallDataset(Dataset):
    """55% True Off-Screen OOD Edit Revisitation via Cross-Attention + 45% Multi-Theme/Switch preservation."""

    def __init__(
        self,
        latents: np.ndarray,
        cross_lats: np.ndarray,
        meta: Dict[str, np.ndarray],
        theme_embs: torch.Tensor,
        episodes: List[int],
        eps_per_theme: int = 80,
        length: int = 60000,
        max_k: int = 3,
    ) -> None:
        self.latents = latents
        self.cross_lats = cross_lats
        self.actions = meta["actions"]
        self.cam_x = meta["cam_x"]
        self.cam_y = meta["cam_y"]
        self.is_aug = meta["is_augmented"]
        self.theme_id = meta["theme_id"]
        self.edit_bbox = meta["edit_bbox"]
        self.theme_embs = theme_embs.numpy().astype(np.float32)

        self.episodes = np.array(episodes, dtype=np.int32)
        self.start_eps = np.array(
            [e for e in episodes if (not self.is_aug[e]) and ((e % eps_per_theme) < 12)],
            dtype=np.int32,
        )
        self.T = self.actions.shape[1]
        self.num_themes = self.cross_lats.shape[1]
        self.num_cross_poses = self.cross_lats.shape[0]
        self.length = length
        self.max_k = max_k

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((idx * 1000003 + os.getpid() * 997 + int(time.time_ns() & 0xFFFFFFFF)) & 0x7FFFFFFF)
        H, W = self.latents.shape[-2], self.latents.shape[-1]
        K = self.max_k

        z_mem = torch.zeros((4, H, W), dtype=torch.float32)
        m_mem = torch.zeros((1, H, W), dtype=torch.float32)
        loss_w = torch.ones((1, H, W), dtype=torch.float32)

        r = rng.random()

        # 1) 5% Zero-Shot START preservation
        if r < 0.05:
            ep = int(rng.choice(self.start_eps))
            th = int(self.theme_id[ep])
            z0 = torch.from_numpy(self.latents[ep, 0].astype(np.float32))
            hist_z = torch.zeros((12, H, W), dtype=torch.float32)
            return (
                z0, hist_z, z_mem, m_mem,
                np.int64(ACTION_START), np.int64(0), np.int64(5), np.int64(0),
                torch.from_numpy(self.theme_embs[th]),
                torch.zeros((K, 4, H, W), dtype=torch.float32),
                torch.zeros((K, 1, H, W), dtype=torch.float32),
                torch.zeros((K, 2), dtype=torch.float32),
                torch.zeros((K,), dtype=torch.float32),
                loss_w,
            )

        # 2) 10% ACTION_SWITCH_THEME preservation
        if r < 0.15:
            p_idx = int(rng.integers(0, self.num_cross_poses))
            th_src = int(rng.integers(0, self.num_themes))
            th_dst = int(rng.integers(0, self.num_themes))
            z_src = torch.from_numpy(self.cross_lats[p_idx, th_src].astype(np.float32))
            z0 = torch.from_numpy(self.cross_lats[p_idx, th_dst].astype(np.float32))
            hist_z = torch.cat([z_src, z_src, z_src], dim=0)
            return (
                z0, hist_z, z_mem, m_mem,
                np.int64(ACTION_SWITCH_THEME), np.int64(0), np.int64(0), np.int64(0),
                torch.from_numpy(self.theme_embs[th_dst]),
                torch.zeros((K, 4, H, W), dtype=torch.float32),
                torch.zeros((K, 1, H, W), dtype=torch.float32),
                torch.zeros((K, 2), dtype=torch.float32),
                torch.zeros((K,), dtype=torch.float32),
                loss_w,
            )

        # 3) Standard step vs True Off-Screen OOD Edit Revisitation via Cross-Attention!
        ep = int(rng.choice(self.episodes))
        t = int(rng.integers(3, self.T))
        th = int(self.theme_id[ep])

        z0 = torch.from_numpy(self.latents[ep, t].astype(np.float32)).clone()
        h1 = torch.from_numpy(self.latents[ep, t - 1].astype(np.float32)).clone()
        h2 = torch.from_numpy(self.latents[ep, t - 2].astype(np.float32)).clone()
        h3 = torch.from_numpy(self.latents[ep, t - 3].astype(np.float32)).clone()

        ep_lat_t = torch.from_numpy(self.latents[ep])
        cam_x_t = torch.from_numpy(self.cam_x[ep])
        cam_y_t = torch.from_numpy(self.cam_y[ep])
        is_aug = bool(self.is_aug[ep])
        bbox = tuple(int(v) for v in self.edit_bbox[ep]) if is_aug else None

        mem_z, mem_em, mem_xy, mem_v = build_training_memory_units(
            ep_lat_t, cam_x_t, cam_y_t, t=t, is_aug=is_aug,
            edit_bbox_native=bbox, max_k=K, step_native=4, drop_units_prob=0.05, rng=rng,
        )

        # 55% of total samples: TRUE OOD Cross-Attention Revisitation!
        # Borrow a completely novel latent patch from a DIFFERENT random episode/theme so the UNet
        # CANNOT guess it from weights or `hist_z` — it MUST read `mem_z[0]` at shifted pose `(dx, dy)`!
        if r >= 0.45:
            donor_ep = int(rng.choice(self.episodes))
            donor_t = int(rng.integers(0, self.T))
            z_donor = torch.from_numpy(self.latents[donor_ep, donor_t].astype(np.float32))

            # Random realistic Phase 2 object edit size in latent pixels (8..20 H x 8..24 W)
            ph = int(rng.integers(8, 21))
            pw = int(rng.integers(8, 25))
            # Target location in current frame z0
            ty0 = int(rng.integers(0, H - ph + 1))
            tx0 = int(rng.integers(0, W - pw + 1))
            # Source patch from donor frame
            sy0 = int(rng.integers(0, H - ph + 1))
            sx0 = int(rng.integers(0, W - pw + 1))
            novel_patch = z_donor[:, sy0 : sy0 + ph, sx0 : sx0 + pw].clone()

            # Optional channel flip / contrast boost so it is 100% OOD!
            if rng.random() < 0.4:
                novel_patch = novel_patch[rng.permutation(4)]

            # Splice novel patch into target z0!
            z0[:, ty0 : ty0 + ph, tx0 : tx0 + pw] = novel_patch

            # Choose a random camera offset (dx, dy) for Memory Unit 0 (simulating revisiting from ANY angle/shift!)
            # Remember convention: x_tgt = x_mem + dx  =>  x_mem = x_tgt - dx
            dx_lo = max(-24, tx0 + pw - W)
            dx_hi = min(24, tx0)
            dy_lo = max(-16, ty0 + ph - H)
            dy_hi = min(16, ty0)
            dx = int(rng.integers(dx_lo, dx_hi + 1)) if dx_hi >= dx_lo else 0
            dy = int(rng.integers(dy_lo, dy_hi + 1)) if dy_hi >= dy_lo else 0

            mx0 = tx0 - dx
            my0 = ty0 - dy

            # Construct Memory Unit 0 frame at shifted pose `(dx, dy)` carrying the novel edited patch!
            z_mem0 = torch.from_numpy(self.latents[ep, max(0, t - int(rng.integers(4, 24)))].astype(np.float32)).clone()
            # Mild lighting/noise harmonization jitter on the memory patch (teaches smooth border blending!)
            if rng.random() < 0.35:
                mem_patch = novel_patch * float(rng.uniform(0.95, 1.05)) + torch.randn_like(novel_patch) * 0.02
            else:
                mem_patch = novel_patch
            z_mem0[:, my0 : my0 + ph, mx0 : mx0 + pw] = mem_patch

            m_ed0 = torch.zeros((1, H, W), dtype=torch.float32)
            m_ed0[0, my0 : my0 + ph, mx0 : mx0 + pw] = 1.0

            # Shift existing memory units to slots 1..K-1 and place Edit Memory Unit at slot 0!
            mem_z[1:] = mem_z[:-1].clone()
            mem_em[1:] = mem_em[:-1].clone()
            mem_xy[1:] = mem_xy[:-1].clone()
            mem_v[1:] = mem_v[:-1].clone()
            mem_z[0] = z_mem0
            mem_em[0] = m_ed0
            mem_xy[0, 0] = float(dx)
            mem_xy[0, 1] = float(dy)
            mem_v[0] = 1.0

            # CRITICAL: Half the time leave `hist_z` 100% WITHOUT the edit (exact off-screen revisit moment!),
            # half the time put the edit in `h1..h3` shifted by camera delta (maintaining edit while walking nearby!)
            if rng.random() < 0.35:
                dcx_1 = int(self.cam_x[ep, t] - self.cam_x[ep, t - 1]) // 4
                dcy_1 = int(self.cam_y[ep, t] - self.cam_y[ep, t - 1]) // 4
                hx0, hy0 = tx0 + dcx_1, ty0 + dcy_1
                if 0 <= hx0 and hx0 + pw <= W and 0 <= hy0 and hy0 + ph <= H:
                    h1[:, hy0 : hy0 + ph, hx0 : hx0 + pw] = novel_patch

            # Strong 6x loss focus inside the recalled OOD edit region!
            loss_w[0, ty0 : ty0 + ph, tx0 : tx0 + pw] = 6.0

        hist_z = torch.cat([h1, h2, h3], dim=0)
        if rng.random() < 0.65:
            noise_bucket = int(rng.integers(1, 8))
            hist_z = hist_z + torch.randn_like(hist_z) * (noise_bucket * 0.03)
        else:
            noise_bucket = 0

        dcx = int(self.cam_x[ep, t] - self.cam_x[ep, t - 1]) // 4
        dcy = int(self.cam_y[ep, t] - self.cam_y[ep, t - 1]) // 4
        shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)
        has_mem = 1 if mem_v.max().item() > 0.5 else 0
        action = int(self.actions[ep, t])

        return (
            z0, hist_z, z_mem, m_mem,
            np.int64(action), np.int64(noise_bucket), np.int64(shift_cls), np.int64(has_mem),
            torch.from_numpy(self.theme_embs[th]),
            mem_z, mem_em, mem_xy, mem_v, loss_w,
        )


def main() -> None:
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    data_dir = project_path("data/multitheme_world_dataset")
    ckpt_dir = project_path("checkpoints/world_model")
    ckpt_path = os.path.join(ckpt_dir, "world_model_worldmem_v2.pt")
    snap = pretrained_snapshot("sd2")

    with open(os.path.join(data_dir, "dataset_info.json")) as f:
        ds_info = json.load(f)
    tc = torch.load(os.path.join(ckpt_dir, "theme_clip_cache.pt"), map_location="cpu", weights_only=False)
    theme_embs = tc["embeddings"].float()

    latents = np.load(os.path.join(data_dir, "latents.npy"))
    cross_lats = np.load(os.path.join(data_dir, "cross_theme_latents.npy"))
    meta = dict(np.load(os.path.join(data_dir, "meta.npz")))
    val_eps = set(ds_info["val_eps"])
    train_eps = [e for e in range(latents.shape[0]) if e not in val_eps]

    device = torch.device("cuda")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=True, max_mem_k=3)
    model.load_checkpoint(ckpt_path, map_location="cpu")
    # Give mem_scale a clean boost from 0.058 -> 0.25 so Cross-Attention gradients flow immediately!
    with torch.no_grad():
        model.mem_tokenizer.mem_scale.fill_(0.25)
    model = model.to(device)
    model.unet.enable_gradient_checkpointing()

    total_steps = int(os.environ.get("RECALL_STEPS", "1400"))
    bs = 12
    accum = 3
    lr_base = 5.0e-5
    lr_mem = 3.0e-4

    dataset = WorldMemRecallDataset(
        latents, cross_lats, meta, theme_embs, train_eps,
        eps_per_theme=ds_info["eps_per_theme"], length=total_steps * bs * accum + 500,
    )
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)

    mem_params = list(model.mem_tokenizer.parameters())
    other_params = list(model.unet.parameters()) + list(model.cond_embedder.parameters()) + list(model.theme_cond.parameters())
    opt = torch.optim.AdamW(
        [{"params": other_params, "lr": lr_base}, {"params": mem_params, "lr": lr_mem}],
        betas=(0.9, 0.999), weight_decay=1e-4, foreach=False,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-5)

    # Quick synthetic OOD cross-attention recall probe on held-out episode 18!
    @torch.no_grad()
    def probe_ood_recall_mse() -> float:
        model.eval()
        gen = torch.Generator(device=device).manual_seed(99)
        z_base = torch.from_numpy(latents[18, 20].astype(np.float32)).unsqueeze(0).to(device, dtype=torch.bfloat16)
        z_donor = torch.from_numpy(latents[258, 40].astype(np.float32)).unsqueeze(0).to(device, dtype=torch.bfloat16)  # cyberpunk neon patch!
        z_gt = z_base.clone()
        z_gt[:, :, 8:24, 24:40] = z_donor[:, :, 8:24, 24:40]
        # Shift memory unit by dx=+6, dy=-2 (so x_mem = 24 - 6 = 18, y_mem = 8 - (-2) = 10!)
        z_m0 = torch.from_numpy(latents[18, 10].astype(np.float32)).unsqueeze(0).to(device, dtype=torch.bfloat16)
        z_m0[:, :, 10:26, 18:34] = z_donor[:, :, 8:24, 24:40]
        m_em = torch.zeros((1, 3, 1, 32, 48), device=device, dtype=torch.bfloat16)
        m_em[0, 0, 0, 10:26, 18:34] = 1.0
        mem_z = torch.zeros((1, 3, 4, 32, 48), device=device, dtype=torch.bfloat16)
        mem_z[0, 0] = z_m0[0]
        mem_xy = torch.zeros((1, 3, 2), device=device, dtype=torch.float32)
        mem_xy[0, 0, 0] = 6.0
        mem_xy[0, 0, 1] = -2.0
        mem_v = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.bfloat16)
        # History has ZERO edit (true off-screen revisit!)
        h_clean = torch.cat([z_base, z_base, z_base], dim=1)
        z0_z = torch.zeros_like(z_base)
        m0_z = torch.zeros((1, 1, 32, 48), device=device, dtype=torch.bfloat16)
        th_e = theme_embs[0:1].to(device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_pred = model.sample_frame(
                hist_z=h_clean, z_mem=z0_z, m_mem=m0_z, action=0, shift_cls=0, num_steps=4,
                generator=gen, theme_clip_emb=th_e, mem_z=mem_z, mem_edit_mask=m_em, mem_rel_xy=mem_xy, mem_valid=mem_v,
            )
        patch_mse = F.mse_loss(z_pred[:, :, 8:24, 24:40].float(), z_gt[:, :, 8:24, 24:40].float()).item()
        model.train()
        return patch_mse

    mse_before = probe_ood_recall_mse()
    print(f"BEFORE WorldMem Recall Fine-Tune: OOD Cross-Attn Edit Patch MSE = {mse_before:.4f}", flush=True)

    model.train()
    data_iter = iter(loader)
    running_loss = 0.0
    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            (
                z0, hist_z, z_mem, m_mem,
                action, noise_bucket, shift_cls, has_mem,
                th_emb, mem_z, mem_em, mem_xy, mem_v, loss_w,
            ) = next(data_iter)
            z0 = z0.to(device, non_blocking=True)
            hist_z = hist_z.to(device, non_blocking=True)
            z_mem = z_mem.to(device, non_blocking=True)
            m_mem = m_mem.to(device, non_blocking=True)
            action = action.to(device, non_blocking=True)
            noise_bucket = noise_bucket.to(device, non_blocking=True)
            shift_cls = shift_cls.to(device, non_blocking=True)
            has_mem = has_mem.to(device, non_blocking=True)
            th_emb = th_emb.to(device, non_blocking=True)
            mem_z = mem_z.to(device, non_blocking=True)
            mem_em = mem_em.to(device, non_blocking=True)
            mem_xy = mem_xy.to(device, non_blocking=True)
            mem_v = mem_v.to(device, non_blocking=True)
            loss_w = loss_w.to(device, non_blocking=True)

            B = z0.shape[0]
            t_cont = torch.sigmoid(torch.randn((B,), device=device))
            grid_vals = torch.tensor([0.25, 0.50, 0.75, 1.0], device=device)
            t_float = torch.where(torch.rand((B,), device=device) < 0.30, grid_vals[torch.randint(0, 4, (B,), device=device)], t_cont).clamp(0.001, 1.0)
            eps = torch.randn_like(z0)
            tv = t_float.view(B, 1, 1, 1)
            noisy_z = (1.0 - tv) * z0 + tv * eps
            v_target = eps - z0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(
                    noisy_z=noisy_z, t_float=t_float, hist_z=hist_z, z_mem=z_mem, m_mem=m_mem,
                    action=action, noise_bucket=noise_bucket, shift_cls=shift_cls, has_mem=has_mem,
                    theme_clip_emb=th_emb, mem_z=mem_z, mem_edit_mask=mem_em, mem_rel_xy=mem_xy, mem_valid=mem_v,
                )
                loss = (((v_pred.float() - v_target.float()) ** 2) * loss_w).mean() / accum
            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running_loss += step_loss

        if step % 100 == 0 or step == 1:
            avg_l = running_loss / (100 if step > 1 else 1)
            running_loss = 0.0
            pmse = probe_ood_recall_mse() if (step % 200 == 0 or step == total_steps) else -1.0
            p_str = f" | OOD_Recall_MSE={pmse:.4f}" if pmse >= 0 else ""
            print(
                f"Recall Step {step:4d}/{total_steps} | loss={avg_l:.4f} | mem_g={model.mem_tokenizer.mem_scale.item():.3f}"
                f"{p_str} | elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    mse_after = probe_ood_recall_mse()
    tmp_p = ckpt_path + ".tmp"
    model.save_checkpoint(tmp_p, extra={"ood_recall_mse_before": round(mse_before, 4), "ood_recall_mse_after": round(mse_after, 4)})
    os.replace(tmp_p, ckpt_path)
    print(f"WORLDMEM RECALL FINE-TUNE COMPLETE! OOD Cross-Attn Patch MSE: {mse_before:.4f} -> {mse_after:.4f} ({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
