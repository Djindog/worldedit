"""Stage 4 (Phase 5): Train WorldEdit v2 — Multi-Theme Generative Architecture + WorldMem Cross-Attention.

Warm-starts directly from our 39.14 dB 3-Zone checkpoint (`world_model_3zone_repaint_v1.pt`) and trains:
  1. Multi-Theme Generative World Dynamics (Original, Medieval Kingdom, Ancient Edo, Cyberpunk Megacity)
     conditioned on frozen SD2 OpenCLIP text embeddings (`ThemeConditioner`).
  2. Instant 4-Step Mid-Session `ACTION_SWITCH_THEME` (Modern <-> Medieval <-> Edo <-> Cyberpunk)
     across all 3 zones (Paper Town, Route 1, Cotton Town) at exact `(x, y)` coordinates!
  3. WorldMem-2D State-Aware Cross-Attention Dynamic Memory (`StateAwareMemoryTokenizer`, K=3 retrieved
     keyframes/edit units with exact 2D relative pose PE): trained with 100% spatial-concat dropout on
     edited episodes & 85% dropout on clean episodes so Cross-Attention replaces hard RePaint patch-pasting!

Saves best EMA checkpoint to `checkpoints/world_model/world_model_worldmem_v2.pt` (preserving
`world_model_3zone_repaint_v1.pt` cleanly for Ablation 3!).
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModel, CLIPTokenizer

from src.odometry import DELTA_TO_CLASS
from src.paths import pretrained_snapshot, project_path
from src.spatial_memory import (
    SpatialMemoryBank,
    build_training_memory_units,
    build_training_memory_view,
)
from src.world_model import ACTION_START, ACTION_SWITCH_THEME, EditableWorldModel


@torch.no_grad()
def compute_sd2_theme_embeddings(sd2_snapshot: str, theme_prompts: Dict[str, str], theme_names: List[str]) -> torch.Tensor:
    """Encode world architecture prompts with SD2's own frozen OpenCLIP text encoder -> (num_themes, 1024)."""
    tok = CLIPTokenizer.from_pretrained(sd2_snapshot, subfolder="tokenizer")
    txt = CLIPTextModel.from_pretrained(sd2_snapshot, subfolder="text_encoder", torch_dtype=torch.float16).cuda().eval()
    embs = []
    for name in theme_names:
        p = theme_prompts[name]
        inp = tok(p, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").to("cuda")
        out = txt(inp.input_ids)[0].float()  # (1, 77, 1024)
        # Mean-pool over active non-padding tokens
        mask = inp.attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, dim=-1) * math.sqrt(1024.0) * 0.25
        embs.append(pooled[0].cpu())
    del txt, tok
    torch.cuda.empty_cache()
    return torch.stack(embs, dim=0)  # (num_themes, 1024)


class MultiThemeWorldMemDataset(Dataset):
    """RAM-resident Multi-Theme + WorldMem Cross-Attention + Cross-Theme Switch Dataset."""

    def __init__(
        self,
        latents: np.ndarray,
        cross_lats: np.ndarray,
        meta: Dict[str, np.ndarray],
        theme_embs: torch.Tensor,
        episodes: List[int],
        eps_per_theme: int = 80,
        length: int = 350000,
        start_prob: float = 0.06,
        switch_prob: float = 0.12,
        max_k: int = 3,
    ) -> None:
        self.latents = latents
        self.cross_lats = cross_lats  # (P, 4, 4, 32, 48)
        self.actions = meta["actions"]
        self.x = meta["x"]
        self.y = meta["y"]
        self.cam_x = meta["cam_x"]
        self.cam_y = meta["cam_y"]
        self.is_aug = meta["is_augmented"]
        self.theme_id = meta["theme_id"]
        self.edit_bbox = meta["edit_bbox"]
        self.theme_embs = theme_embs.numpy().astype(np.float32)  # (4, 1024)

        self.episodes = np.array(episodes, dtype=np.int32)
        self.start_eps = np.array(
            [e for e in episodes if (not self.is_aug[e]) and ((e % eps_per_theme) < 12)],
            dtype=np.int32,
        )
        self.T = self.actions.shape[1]
        self.num_themes = self.cross_lats.shape[1]
        self.num_cross_poses = self.cross_lats.shape[0]
        self.length = length
        self.start_prob = start_prob
        self.switch_prob = switch_prob
        self.max_k = max_k

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = np.random.default_rng((idx * 1000003 + os.getpid() * 997 + int(time.time_ns() & 0xFFFFFFFF)) & 0x7FFFFFFF)
        H, W = self.latents.shape[-2], self.latents.shape[-1]
        K = self.max_k

        r = rng.random()

        # 1) Zero-shot START_FRAME sample across ALL 4 themes!
        if r < self.start_prob:
            ep = int(rng.choice(self.start_eps))
            th = int(self.theme_id[ep])
            z0 = torch.from_numpy(self.latents[ep, 0].astype(np.float32))
            hist_z = torch.zeros((12, H, W), dtype=torch.float32)
            z_mem = torch.zeros((4, H, W), dtype=torch.float32)
            m_mem = torch.zeros((1, H, W), dtype=torch.float32)
            mem_z = torch.zeros((K, 4, H, W), dtype=torch.float32)
            mem_em = torch.zeros((K, 1, H, W), dtype=torch.float32)
            mem_xy = torch.zeros((K, 2), dtype=torch.float32)
            mem_v = torch.zeros((K,), dtype=torch.float32)
            th_emb = torch.from_numpy(self.theme_embs[th])
            return (
                z0, hist_z, z_mem, m_mem,
                np.int64(ACTION_START), np.int64(0), np.int64(5), np.int64(0),
                th_emb, mem_z, mem_em, mem_xy, mem_v, np.float32(0.0),
            )

        # 2) Mid-Session Cross-Theme Architectural Switch (`ACTION_SWITCH_THEME`: Theme A -> Theme B at same pose!)
        if r < self.start_prob + self.switch_prob:
            p_idx = int(rng.integers(0, self.num_cross_poses))
            th_src = int(rng.integers(0, self.num_themes))
            th_dst = int(rng.integers(0, self.num_themes))
            z_src = torch.from_numpy(self.cross_lats[p_idx, th_src].astype(np.float32))
            z0 = torch.from_numpy(self.cross_lats[p_idx, th_dst].astype(np.float32))
            # Mild history noise augmentation for rollout robustness
            if rng.random() < 0.6:
                nb = int(rng.integers(1, 7))
                z_src_n = z_src + torch.randn_like(z_src) * (nb * 0.03)
            else:
                nb = 0
                z_src_n = z_src
            hist_z = torch.cat([z_src_n, z_src_n, z_src_n], dim=0)
            z_mem = torch.zeros((4, H, W), dtype=torch.float32)
            m_mem = torch.zeros((1, H, W), dtype=torch.float32)
            mem_z = torch.zeros((K, 4, H, W), dtype=torch.float32)
            mem_em = torch.zeros((K, 1, H, W), dtype=torch.float32)
            mem_xy = torch.zeros((K, 2), dtype=torch.float32)
            mem_v = torch.zeros((K,), dtype=torch.float32)
            th_emb = torch.from_numpy(self.theme_embs[th_dst])
            return (
                z0, hist_z, z_mem, m_mem,
                np.int64(ACTION_SWITCH_THEME), np.int64(nb), np.int64(0), np.int64(0),
                th_emb, mem_z, mem_em, mem_xy, mem_v, np.float32(0.5),
            )

        # 3) Action-Conditioned Rollout + WorldMem State-Aware Cross-Attention!
        ep = int(rng.choice(self.episodes))
        t = int(rng.integers(3, self.T))
        is_aug = bool(self.is_aug[ep])
        th = int(self.theme_id[ep])

        z0 = torch.from_numpy(self.latents[ep, t].astype(np.float32))
        h1 = torch.from_numpy(self.latents[ep, t - 1].astype(np.float32))
        h2 = torch.from_numpy(self.latents[ep, t - 2].astype(np.float32))
        h3 = torch.from_numpy(self.latents[ep, t - 3].astype(np.float32))
        hist_z = torch.cat([h1, h2, h3], dim=0)

        if rng.random() < 0.70:
            noise_bucket = int(rng.integers(1, 10))
            hist_z = hist_z + torch.randn_like(hist_z) * (noise_bucket * 0.035)
        else:
            noise_bucket = 0

        ep_lat_t = torch.from_numpy(self.latents[ep])
        cam_x_t = torch.from_numpy(self.cam_x[ep])
        cam_y_t = torch.from_numpy(self.cam_y[ep])
        bbox = tuple(int(v) for v in self.edit_bbox[ep]) if is_aug else None

        # WorldMem Cross-Attention Memory Units (ALWAYS active on aug, 90% on clean!)
        mem_z, mem_em, mem_xy, mem_v = build_training_memory_units(
            ep_lat_t, cam_x_t, cam_y_t, t=t, is_aug=is_aug,
            edit_bbox_native=bbox, max_k=K, step_native=4, drop_units_prob=0.10, rng=rng,
        )

        # CRITICAL: Drop legacy spatial-concat z_mem 100% on aug episodes & 85% on clean episodes
        # so WorldMem Cross-Attention genuinely learns 100% of revisitation & edited-object recall!
        if (not is_aug) and rng.random() < 0.15:
            z_mem, m_mem = build_training_memory_view(
                ep_lat_t, cam_x_t, cam_y_t,
                torch.from_numpy(self.x[ep]), torch.from_numpy(self.y[ep]),
                t=t, step_native=4, max_past_frames=8, drop_mem_prob=0.0, rng=rng,
            )
            z_mem = z_mem.float()
            m_mem = m_mem.float()
        else:
            z_mem = torch.zeros((4, H, W), dtype=torch.float32)
            m_mem = torch.zeros((1, H, W), dtype=torch.float32)

        dcx = int(self.cam_x[ep, t] - self.cam_x[ep, t - 1]) // 4
        dcy = int(self.cam_y[ep, t] - self.cam_y[ep, t - 1]) // 4
        shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)
        has_mem = 1 if (m_mem.max().item() > 0.5 or mem_v.max().item() > 0.5) else 0
        action = int(self.actions[ep, t])
        th_emb = torch.from_numpy(self.theme_embs[th])

        return (
            z0, hist_z, z_mem, m_mem,
            np.int64(action), np.int64(noise_bucket), np.int64(shift_cls), np.int64(has_mem),
            th_emb, mem_z, mem_em, mem_xy, mem_v, np.float32(1.0 if is_aug else 0.0),
        )


def decode_latents_to_uint8(vae: AutoencoderKL, z: torch.Tensor, scaling_factor: float, chunk: int = 4) -> np.ndarray:
    outs = []
    torch.cuda.empty_cache()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, z.shape[0], chunk):
            zc = z[i : i + chunk].to(dtype=torch.bfloat16) / scaling_factor
            imgs = vae.decode(zc).sample.float().clamp(-1, 1)
            imgs = ((imgs + 1.0) * 127.5).permute(0, 2, 3, 1).cpu().numpy().clip(0, 255).astype(np.uint8)
            outs.append(imgs)
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_worldmem_multitheme(
    model: EditableWorldModel,
    vae: AutoencoderKL,
    latents: np.ndarray,
    cross_lats: np.ndarray,
    meta: Dict[str, np.ndarray],
    theme_embs: torch.Tensor,
    theme_names: List[str],
    eval_episodes: Dict[str, int],
    scaling_factor: float,
    step_num: int,
    out_dir: str,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate:
      1) Zero-shot start frames across ALL 4 themes (saved as 1x4 strip)
      2) Instant 4-step `ACTION_SWITCH_THEME` from Modern Paper Town -> Medieval / Edo / Cyberpunk (1x4 strip)
      3) 60-step PURE WORLDMEM CROSS-ATTENTION rollouts (`z_mem=0, m_mem=0`, ZERO RePaint!) across themes & aug edits!
    """
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)
    H, W = latents.shape[-2], latents.shape[-1]
    z_zero = torch.zeros((1, 4, H, W), device=device, dtype=torch.bfloat16)
    m_zero = torch.zeros((1, 1, H, W), device=device, dtype=torch.bfloat16)
    h_zero = torch.zeros((1, 12, H, W), device=device, dtype=torch.bfloat16)

    # 1) Zero-shot start frames across all 4 themes!
    start_imgs = []
    for th_i in range(len(theme_names)):
        th_e = theme_embs[th_i : th_i + 1].to(device=device, dtype=torch.bfloat16)
        z_s = model.sample_frame(
            hist_z=h_zero, z_mem=z_zero, m_mem=m_zero,
            action=ACTION_START, shift_cls=5, num_steps=4, generator=gen, theme_clip_emb=th_e,
        )
        start_imgs.append(decode_latents_to_uint8(vae, z_s, scaling_factor)[0])
    Image.fromarray(np.concatenate(start_imgs, axis=1)).save(
        os.path.join(out_dir, f"step_{step_num:05d}_zeroshot_4themes.png")
    )

    # 2) Instant 4-step `ACTION_SWITCH_THEME`: Modern Paper Town (pose 0) -> Medieval / Edo / Cyberpunk!
    z_orig0 = torch.from_numpy(cross_lats[0, 0]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    sw_imgs = [decode_latents_to_uint8(vae, z_orig0, scaling_factor)[0]]
    sw_psnrs = []
    for th_i in range(1, len(theme_names)):
        th_e = theme_embs[th_i : th_i + 1].to(device=device, dtype=torch.bfloat16)
        z_sw = model.sample_frame(
            hist_z=torch.cat([z_orig0, z_orig0, z_orig0], dim=1),
            z_mem=z_zero, m_mem=m_zero,
            action=ACTION_SWITCH_THEME, shift_cls=0, num_steps=4, generator=gen, theme_clip_emb=th_e,
        )
        im_sw = decode_latents_to_uint8(vae, z_sw, scaling_factor)[0]
        im_gt = decode_latents_to_uint8(
            vae, torch.from_numpy(cross_lats[0, th_i]).unsqueeze(0).to(device=device, dtype=torch.bfloat16), scaling_factor
        )[0]
        mse_sw = float(np.mean((im_sw.astype(np.float32) - im_gt.astype(np.float32)) ** 2))
        sw_psnrs.append(10.0 * math.log10(255.0 ** 2 / max(mse_sw, 1e-6)))
        sw_imgs.append(im_sw)
    Image.fromarray(np.concatenate(sw_imgs, axis=1)).save(
        os.path.join(out_dir, f"step_{step_num:05d}_theme_switch_4step.png")
    )

    # 3) 60-step PURE WORLDMEM CROSS-ATTENTION autoregressive rollouts (`z_mem=0, m_mem=0`, ZERO RePaint!)
    metrics: Dict[str, float] = {"switch_theme_psnr": round(float(np.mean(sw_psnrs)), 2)}
    psnr_list: List[float] = []

    for label, ep in eval_episodes.items():
        roll_len = 60
        th = int(meta["theme_id"][ep])
        th_e = theme_embs[th : th + 1].to(device=device, dtype=torch.bfloat16)
        mem = SpatialMemoryBank(latent_h=H, latent_w=W, device=device, dtype=torch.bfloat16)
        x0, y0 = int(meta["x"][ep, 0]), int(meta["y"][ep, 0])
        cx0, cy0 = int(meta["cam_x"][ep, 0]), int(meta["cam_y"][ep, 0])
        mem.player_vx = (x0 - cx0) // 4
        mem.player_vy = (y0 - cy0 - 16) // 4

        hist = [
            torch.from_numpy(latents[ep, 2]).unsqueeze(0).to(device, dtype=torch.bfloat16),
            torch.from_numpy(latents[ep, 1]).unsqueeze(0).to(device, dtype=torch.bfloat16),
            torch.from_numpy(latents[ep, 0]).unsqueeze(0).to(device, dtype=torch.bfloat16),
        ]
        for s in range(3):
            if s > 0:
                dcx = (int(meta["cam_x"][ep, s]) - int(meta["cam_x"][ep, s - 1])) // 4
                dcy = (int(meta["cam_y"][ep, s]) - int(meta["cam_y"][ep, s - 1])) // 4
                dpx = (int(meta["x"][ep, s]) - int(meta["x"][ep, s - 1])) // 4
                dpy = (int(meta["y"][ep, s]) - int(meta["y"][ep, s - 1])) // 4
                mem.advance_pose(dcx, dcy, dpx, dpy)
            mem.write_observation(torch.from_numpy(latents[ep, s]).unsqueeze(0).to(device, dtype=torch.bfloat16))

        pred_lats, gt_lats = [], []
        for t in range(3, 3 + roll_len):
            dcx = (int(meta["cam_x"][ep, t]) - int(meta["cam_x"][ep, t - 1])) // 4
            dcy = (int(meta["cam_y"][ep, t]) - int(meta["cam_y"][ep, t - 1])) // 4
            dpx = (int(meta["x"][ep, t]) - int(meta["x"][ep, t - 1])) // 4
            dpy = (int(meta["y"][ep, t]) - int(meta["y"][ep, t - 1])) // 4
            mem.advance_pose(dcx, dcy, dpx, dpy)
            # PURE WorldMem Cross-Attention (z_mem=0, m_mem=0, ZERO RePaint!)
            mem_z, mem_em, mem_xy, mem_v = mem.query_memory_units(max_k=model.max_mem_k)
            shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)

            z_pred = model.sample_frame(
                hist_z=torch.cat(hist, dim=1),
                z_mem=z_zero,
                m_mem=m_zero,
                action=int(meta["actions"][ep, t]),
                shift_cls=shift_cls,
                num_steps=4,
                generator=gen,
                theme_clip_emb=th_e,
                mem_z=mem_z,
                mem_edit_mask=mem_em,
                mem_rel_xy=mem_xy,
                mem_valid=mem_v,
            )
            mem.write_observation(z_pred, ema_alpha=0.1)
            hist = [z_pred, hist[0], hist[1]]
            pred_lats.append(z_pred)
            gt_lats.append(torch.from_numpy(latents[ep, t]).unsqueeze(0).to(device, dtype=torch.bfloat16))

        pred_stack = torch.cat(pred_lats, dim=0)
        gt_stack = torch.cat(gt_lats, dim=0)
        pred_imgs = decode_latents_to_uint8(vae, pred_stack, scaling_factor)
        gt_imgs = decode_latents_to_uint8(vae, gt_stack, scaling_factor)
        rgb_mse = float(np.mean((pred_imgs.astype(np.float32) - gt_imgs.astype(np.float32)) ** 2))
        psnr = float(10.0 * math.log10(255.0 ** 2 / max(rgb_mse, 1e-6)))
        metrics[f"{label}_psnr"] = round(psnr, 2)
        psnr_list.append(psnr)

        if label in ("original_paper", "medieval_paper", "medieval_cotton", "medieval_aug", "edo_paper", "cyberpunk_paper"):
            side = [np.concatenate([gt_imgs[k], pred_imgs[k]], axis=1) for k in [0, 19, 39, 59]]
            Image.fromarray(np.concatenate(side, axis=0)).save(
                os.path.join(out_dir, f"step_{step_num:05d}_strip_{label}.png")
            )

    metrics["avg_rollout60_psnr"] = round(float(np.mean(psnr_list)), 2)
    model.train()
    return metrics


def main() -> None:
    t_start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    data_dir = os.environ.get("WORLD_DATA_DIR", project_path("data/multitheme_world_dataset"))
    ckpt_dir = project_path("checkpoints/world_model")
    out_dir = os.environ.get("WORLD_MODEL_OUT_DIR", project_path("outputs/worldmem_v2_eval"))
    init_ckpt = os.environ.get(
        "WORLD_MODEL_INIT_CKPT", project_path("checkpoints/world_model/world_model_3zone_repaint_v1.pt")
    )
    save_name = os.environ.get("WORLD_SAVE_NAME", "world_model_worldmem_v2.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(data_dir, "dataset_info.json")) as f:
        ds_info = json.load(f)
    scaling_factor = float(ds_info["scaling_factor"])
    theme_names: List[str] = ds_info["theme_names"]
    theme_prompts: Dict[str, str] = ds_info["theme_prompts"]
    snap = pretrained_snapshot("sd2")

    # Precompute & cache frozen SD2 OpenCLIP theme text embeddings!
    theme_embs = compute_sd2_theme_embeddings(snap, theme_prompts, theme_names)
    torch.save({"theme_names": theme_names, "theme_prompts": theme_prompts, "embeddings": theme_embs}, os.path.join(ckpt_dir, "theme_clip_cache.pt"))
    print(f"Encoded {len(theme_names)} frozen SD2 OpenCLIP theme embeddings: {tuple(theme_embs.shape)}")

    latents = np.load(os.path.join(data_dir, "latents.npy"))
    cross_lats = np.load(os.path.join(data_dir, "cross_theme_latents.npy"))
    meta = dict(np.load(os.path.join(data_dir, "meta.npz")))
    E = latents.shape[0]
    val_eps = set(ds_info["val_eps"])
    train_eps = [e for e in range(E) if e not in val_eps]
    # Pick 6 representative held-out eval rollouts spanning all 4 themes + Cotton Town + Aug edits!
    raw_eval = ds_info["eval_rollout_eps"]
    eval_rollout_eps = {
        k: raw_eval[k]
        for k in ["original_paper", "medieval_paper", "edo_paper", "cyberpunk_paper", "medieval_cotton", "original_aug", "medieval_aug"]
        if k in raw_eval
    }
    print(f"Loaded latents {latents.shape} ({latents.nbytes/1e6:.1f} MB) + cross_lats {cross_lats.shape}. Train eps={len(train_eps)}, Val={len(val_eps)}")

    device = torch.device("cuda")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=True, max_mem_k=3)
    if init_ckpt and os.path.exists(init_ckpt):
        model.load_checkpoint(init_ckpt, map_location="cpu")
        print(f"Warm-started WorldEdit v2 (WorldMem Cross-Attn + Multi-Theme) from {init_ckpt}!")
    model = model.to(device)
    model.unet.enable_gradient_checkpointing()

    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=torch.bfloat16).eval()
    ft_dec_path = project_path("checkpoints/vae_decoder_pixelart/decoder_fp16.pt")
    if os.path.exists(ft_dec_path):
        ft_state = torch.load(ft_dec_path, map_location="cpu", weights_only=False)
        vae.decoder.load_state_dict(ft_state["decoder"])
        vae.post_quant_conv.load_state_dict(ft_state["post_quant_conv"])
        vae = vae.to(dtype=torch.bfloat16).eval()

    total_steps = int(os.environ.get("WORLD_MODEL_STEPS", "9000"))
    batch_size = int(os.environ.get("WORLD_MODEL_BS", "12"))
    grad_accum = int(os.environ.get("WORLD_MODEL_ACCUM", "3"))
    lr = float(os.environ.get("WORLD_MODEL_LR", "1.0e-4"))
    eval_every = int(os.environ.get("WORLD_MODEL_EVAL_EVERY", "1000"))

    dataset = MultiThemeWorldMemDataset(
        latents, cross_lats, meta, theme_embs, train_eps,
        eps_per_theme=ds_info["eps_per_theme"],
        length=total_steps * batch_size * grad_accum + 2000,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=4,
        pin_memory=True, persistent_workers=True, drop_last=True,
    )

    # Slightly higher LR (3x) for newly added ThemeConditioner & StateAwareMemoryTokenizer so they ramp quickly!
    new_params = list(model.theme_cond.parameters()) + list(model.mem_tokenizer.parameters())
    base_params = list(model.unet.parameters()) + list(model.cond_embedder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr},
            {"params": new_params, "lr": lr * 3.0},
        ],
        betas=(0.9, 0.999),
        weight_decay=1e-4,
        foreach=False,
    )
    warmup_steps = 250
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # CPU EMA shadow weights (zero extra VRAM!)
    ema_sd = {
        "unet": {k: v.detach().cpu().float().clone() for k, v in model.unet.state_dict().items()},
        "cond_embedder": {k: v.detach().cpu().float().clone() for k, v in model.cond_embedder.state_dict().items()},
        "theme_cond": {k: v.detach().cpu().float().clone() for k, v in model.theme_cond.state_dict().items()},
        "mem_tokenizer": {k: v.detach().cpu().float().clone() for k, v in model.mem_tokenizer.state_dict().items()},
    }

    ema_decay = 0.995
    ema_every = 10
    log_interval = 100
    running_loss = 0.0
    step_t0 = time.perf_counter()
    best_score = -1.0
    history_log = []

    print(
        f"Starting WorldEdit v2 training: {total_steps} steps, bs={batch_size}x{grad_accum}={batch_size*grad_accum}, "
        f"lr={lr} (new modules 3x), bf16...",
        flush=True,
    )
    model.train()
    data_iter = iter(loader)

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            (
                z0, hist_z, z_mem, m_mem,
                action, noise_bucket, shift_cls, has_mem,
                th_emb, mem_z, mem_em, mem_xy, mem_v, is_aug,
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
            is_aug = is_aug.to(device, non_blocking=True)

            B = z0.shape[0]
            t_cont = torch.sigmoid(torch.randn((B,), device=device))
            grid_vals = torch.tensor([0.25, 0.50, 0.75, 1.0], device=device)
            t_grid = grid_vals[torch.randint(0, 4, (B,), device=device)]
            t_float = torch.where(torch.rand((B,), device=device) < 0.25, t_grid, t_cont).clamp(0.001, 1.0)

            eps = torch.randn_like(z0)
            t_view = t_float.view(B, 1, 1, 1)
            noisy_z = (1.0 - t_view) * z0 + t_view * eps
            v_target = eps - z0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(
                    noisy_z=noisy_z, t_float=t_float, hist_z=hist_z,
                    z_mem=z_mem, m_mem=m_mem, action=action,
                    noise_bucket=noise_bucket, shift_cls=shift_cls, has_mem=has_mem,
                    theme_clip_emb=th_emb, mem_z=mem_z, mem_edit_mask=mem_em,
                    mem_rel_xy=mem_xy, mem_valid=mem_v,
                )
                per_elem = (v_pred.float() - v_target.float()) ** 2
                weight = 1.0 + 0.6 * is_aug.view(B, 1, 1, 1)
                loss = (per_elem * weight).mean() / grad_accum

            loss.backward()
            step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % ema_every == 0 or step == total_steps:
            eff_decay = min(ema_decay ** ema_every, (1 + step) / (10 + step))
            with torch.no_grad():
                for mod_name, mod in [
                    ("unet", model.unet),
                    ("cond_embedder", model.cond_embedder),
                    ("theme_cond", model.theme_cond),
                    ("mem_tokenizer", model.mem_tokenizer),
                ]:
                    for k, v in mod.state_dict().items():
                        ema_sd[mod_name][k].lerp_(v.detach().cpu().float(), 1.0 - eff_decay)

        running_loss += step_loss
        if step % log_interval == 0 or step == 1:
            dt = time.perf_counter() - step_t0
            eff_bs = batch_size * grad_accum
            sps = (log_interval * eff_bs) / max(dt, 1e-6) if step > 1 else eff_bs / max(dt, 1e-6)
            avg_loss = running_loss / (log_interval if step > 1 else 1)
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"Step {step:5d}/{total_steps} | loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"mem_g={model.mem_tokenizer.mem_scale.item():.3f} th_g={model.theme_cond.scale.item():.3f} | "
                f"{sps:.1f} samp/s | peak={mem_gb:.2f}GB | elapsed={time.perf_counter()-t_start:.0f}s",
                flush=True,
            )
            running_loss = 0.0
            step_t0 = time.perf_counter()

        if step % eval_every == 0 or step == total_steps:
            orig_sd = {
                "unet": {k: v.detach().cpu().clone() for k, v in model.unet.state_dict().items()},
                "cond_embedder": {k: v.detach().cpu().clone() for k, v in model.cond_embedder.state_dict().items()},
                "theme_cond": {k: v.detach().cpu().clone() for k, v in model.theme_cond.state_dict().items()},
                "mem_tokenizer": {k: v.detach().cpu().clone() for k, v in model.mem_tokenizer.state_dict().items()},
            }
            model.unet.load_state_dict({k: v.to(device) for k, v in ema_sd["unet"].items()})
            model.cond_embedder.load_state_dict({k: v.to(device) for k, v in ema_sd["cond_embedder"].items()})
            model.theme_cond.load_state_dict({k: v.to(device) for k, v in ema_sd["theme_cond"].items()})
            model.mem_tokenizer.load_state_dict({k: v.to(device) for k, v in ema_sd["mem_tokenizer"].items()})
            vae.to(device)
            torch.cuda.empty_cache()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eval_m = evaluate_worldmem_multitheme(
                    model, vae, latents, cross_lats, meta, theme_embs, theme_names,
                    eval_rollout_eps, scaling_factor, step, out_dir, device,
                )

            vae.to("cpu")
            score = 0.8 * eval_m["avg_rollout60_psnr"] + 0.2 * eval_m["switch_theme_psnr"]
            eval_m["step"] = step
            eval_m["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
            history_log.append(eval_m)
            print(f"[EVAL step {step}] {json.dumps(eval_m)}", flush=True)

            if score >= best_score:
                best_score = score
                tmp_p = os.path.join(ckpt_dir, save_name + ".tmp")
                fin_p = os.path.join(ckpt_dir, save_name)
                model.save_checkpoint(tmp_p, extra=eval_m)
                os.replace(tmp_p, fin_p)
                print(f"  -> Saved new best {save_name} (avg_rollout={eval_m['avg_rollout60_psnr']:.2f} dB, switch={eval_m['switch_theme_psnr']:.2f} dB)", flush=True)

            model.unet.load_state_dict({k: v.to(device) for k, v in orig_sd["unet"].items()})
            model.cond_embedder.load_state_dict({k: v.to(device) for k, v in orig_sd["cond_embedder"].items()})
            model.theme_cond.load_state_dict({k: v.to(device) for k, v in orig_sd["theme_cond"].items()})
            model.mem_tokenizer.load_state_dict({k: v.to(device) for k, v in orig_sd["mem_tokenizer"].items()})
            del orig_sd
            torch.cuda.empty_cache()

            with open(os.path.join(ckpt_dir, "train_log_worldmem_v2.json"), "w") as f:
                json.dump(history_log, f, indent=2)

    print("WORLDEDIT V2 TRAINING COMPLETE! Best composite score:", round(best_score, 2))


if __name__ == "__main__":
    main()
