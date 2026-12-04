"""Evaluate Stage 1 canonical Paper Town rollouts with four odometry-free controls."""

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from scripts.train_world_model import decode_latents_to_uint8
from src.odometry import DELTA_TO_CLASS, LatentOdometryNet
from src.paths import pretrained_snapshot
from src.spatial_memory import SpatialMemoryBank
from src.world_model import EditableWorldModel


EPISODES = (92, 93, 94, 95)
TIMES = range(3, 63)
STRIP_TIMES = (3, 18, 38, 62)
SCALE = 0.18215
DTYPE = torch.bfloat16
PT = "world_model_papertown_v1.pt"
THREE_ZONE = "world_model_3zone_repaint_v1.pt"
MODES = {
    "A_pt_v1_no_odom_shift5": (PT, "unknown", "Paper Town / shift 5"),
    "B_3zone_v1_no_odom_shift5": (THREE_ZONE, "unknown", "3-zone / shift 5"),
    "C_pt_v1_action_shift_no_mem": (PT, "action", "Paper Town / action shift"),
    "D_3zone_v1_action_shift_no_mem": (THREE_ZONE, "action", "3-zone / action shift"),
    "E_ref_with_odom_mem": (THREE_ZONE, "odometry", "3-zone / odometry + memory"),
}
OUTPUT = ROOT / "outputs/strategy_c"
CHECKPOINTS = ROOT / "checkpoints"


def seed_memory(seed, actions, meta, ep, odom):
    mem = SpatialMemoryBank(32, 48, device=seed.device, dtype=DTYPE)
    mem.player_vx = (int(meta["x"][ep, 0]) - int(meta["cam_x"][ep, 0])) // 4
    mem.player_vy = (int(meta["y"][ep, 0]) - int(meta["cam_y"][ep, 0]) - 16) // 4
    for s in range(3):
        if s:
            prev = seed[s - 1:s]
            older = seed[max(s - 2, 0)].unsqueeze(0)
            mem.advance_pose(*odom.predict_deltas(prev, older, int(actions[s])))
        mem.write_observation(seed[s:s + 1])
    return mem


def rollout(model, policy, odom, seed, meta, ep, times=TIMES):
    actions = meta["actions"][ep]
    hist = [seed[i:i + 1] for i in (2, 1, 0)]
    mem = seed_memory(seed, actions, meta, ep, odom) if policy == "odometry" else None
    z_mem = torch.zeros_like(hist[0])
    m_mem = torch.zeros_like(hist[0][:, :1])
    gen = torch.Generator("cuda").manual_seed(42)
    predictions = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for t in times:
        action = int(actions[t])
        if mem is None:
            shift_cls = action if policy == "action" else 5
        else:
            dcx, dcy, dpx, dpy = odom.predict_deltas(hist[0], hist[1], action)
            mem.advance_pose(dcx, dcy, dpx, dpy)
            z_mem, m_mem = mem.query(mask_player=True)
            shift_cls = DELTA_TO_CLASS.get((dcx, dcy), 0)
        z_pred = model.sample_frame(
            hist_z=torch.cat(hist, dim=1), z_mem=z_mem, m_mem=m_mem,
            action=action, shift_cls=shift_cls, num_steps=4, generator=gen,
        )
        if mem is not None:
            mem.write_observation(z_pred, ema_alpha=0.1)
        predictions.append(z_pred)
        hist = [z_pred, hist[0], hist[1]]
    torch.cuda.synchronize()
    ms_per_frame = 1000 * (time.perf_counter() - start) / len(times)
    return torch.cat(predictions), ms_per_frame


def decode(vae, latents):
    rgb = decode_latents_to_uint8(vae, latents, SCALE)
    if rgb.shape != (len(TIMES), 256, 384, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected RGB output: {rgb.shape}, {rgb.dtype}")
    return rgb


def strip_frames(frames, times=STRIP_TIMES):
    return [frames[t - TIMES.start].copy() for t in times]


def save_strip(columns):
    width, height = 384, 256
    gutter, header, spacing = 84, 84, 4
    canvas = Image.new("RGB", (gutter + 6 * (width + spacing),
                               header + 4 * (height + spacing)), "#18212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    draw.text((12, 8), "Paper Town   |   Stage 1   |   Episode 92", font=bold, fill="white")
    labels = ["GT   Ground truth"] + [f"{k[0]}   {v[2]}" for k, v in MODES.items()]
    for col, (name, label) in enumerate(zip(["GT", *MODES], labels)):
        x = gutter + col * (width + spacing)
        draw.text((x + width // 2, 60), label, font=font, fill="white", anchor="mm")
        for row, frame in enumerate(columns[name]):
            y = header + row * (height + spacing)
            canvas.paste(Image.fromarray(frame), (x, y))
            if col == 0:
                draw.text((gutter // 2, y + height // 2), f"t={STRIP_TIMES[row]}",
                          font=font, fill="white", anchor="mm")
    canvas.save(OUTPUT / "stage1_no_odom_strip.png")


@torch.inference_mode()
def main():
    dataset = ROOT / "data/papertown_dataset"
    latents = np.load(dataset / "latents.npy", mmap_mode="r")
    with np.load(dataset / "meta.npz") as archive:
        meta = dict(archive)
    if latents.shape != (160, 300, 4, 32, 48) or latents.dtype != np.float16:
        raise ValueError(f"Unexpected latents: {latents.shape}, {latents.dtype}")
    if meta["is_augmented"][list(EPISODES)].any():
        raise ValueError("Expected clean evaluation episodes")
    if not np.isin(meta["actions"][list(EPISODES), :TIMES.stop], range(5)).all():
        raise ValueError("Action outside the supported range")

    snap = pretrained_snapshot("sd2")
    vae = AutoencoderKL.from_pretrained(snap, subfolder="vae", torch_dtype=DTYPE)
    decoder = torch.load(CHECKPOINTS / "vae_decoder_pixelart/decoder_fp16_papertown_only.pt",
                         map_location="cpu", weights_only=False)
    vae.decoder.load_state_dict(decoder["decoder"])
    vae.post_quant_conv.load_state_dict(decoder["post_quant_conv"])
    del decoder
    vae.to("cuda").eval()

    # Preserve the stored fp16 targets for float32 latent MSE. Decode with the
    # same bf16 VAE and uint8 conversion on both sides of the RGB comparison.
    targets, gt_rgb = {}, {}
    for ep in EPISODES:
        targets[ep] = torch.from_numpy(latents[ep, :TIMES.stop].copy()).to("cuda")
        gt_rgb[ep] = decode(vae, targets[ep][TIMES.start:])
    columns = {"GT": strip_frames(gt_rgb[92])}
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False).to("cuda", DTYPE).eval()
    results = {}
    for checkpoint in (PT, THREE_ZONE):
        model.load_checkpoint(str(CHECKPOINTS / "world_model" / checkpoint))
        for mode, (weights, policy, _) in MODES.items():
            if weights != checkpoint:
                continue
            odom = None
            if policy == "odometry":
                odom = LatentOdometryNet()
                odom.load_state_dict(torch.load(CHECKPOINTS / "odometry/odometry_3zone_v1.pt",
                                                map_location="cpu", weights_only=True))
                odom.to("cuda", DTYPE).eval()
            # Warm up with a disposable rollout. Measured runs reset all state.
            rollout(model, policy, odom, targets[92][:3].to(DTYPE), meta, 92, range(3, 4))
            per_episode = {}
            for ep in EPISODES:
                gt = targets[ep]
                pred, ms = rollout(model, policy, odom, gt[:3].to(DTYPE), meta, ep)
                latent_mse = (pred.float() - gt[TIMES.start:].float()).square().mean().item()
                rgb = decode(vae, pred)
                diff = np.subtract(rgb, gt_rgb[ep], dtype=np.float32)
                rgb_mse = np.square(diff, out=diff).mean(dtype=np.float64)
                psnr = 10.0 * math.log10(255.0 ** 2 / max(rgb_mse, 1e-6))
                per_episode[ep] = {"rgb_psnr_db": psnr, "latent_mse": latent_mse, "ms_per_frame": ms}
                if ep == 92:
                    columns[mode] = strip_frames(rgb)
                print(f"{mode}  episode {ep}  {psnr:.3f} dB  MSE {latent_mse:.5f}  "
                      f"{ms:.2f} ms/frame", flush=True)
            means = {k: float(np.mean([r[k] for r in per_episode.values()]))
                     for k in per_episode[92]}
            results[mode] = {"per_episode": per_episode, "mean": means}

    report = {
        "episodes": EPISODES, "t_first": TIMES.start, "t_last": TIMES.stop - 1,
        "frames_per_episode": len(TIMES), "sample_steps": 4, "seed_per_rollout": 42,
        "gpu": torch.cuda.get_device_name(), "dtype": "bfloat16", "scaling_factor": SCALE,
        "psnr_aggregation": "Pooled uint8 RGB MSE over 60 frames per episode, then mean episode dB",
        "timing": "Synchronized rollout wall time including history and active odometry/memory, excluding seed setup, VAE decode and metrics",
        "modes": {mode: results[mode] for mode in MODES},
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_strip(columns)
    (OUTPUT / "stage1_odometry_free_ablation.json").write_text(encoded + "\n")
    print(encoded, flush=True)


if __name__ == "__main__":
    main()
