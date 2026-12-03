"""Train Option 1: Information-Bottleneck Dynamics ControlNet on Frozen SD2 Prior.

Trains ONLY `ControlNetModel` (with SD2 UNet, VAE, and OpenCLIP 100% frozen!) on paired
`(cond_orig, text_prompt[k], z0_theme[k])` from `data/multitheme_world_dataset/cross_theme_latents.npy`.
Because `cond_orig` ONLY ever sees the color-stripped 3-ch structural bottleneck of `original`
Paper Town/Route 1/Cotton Town while the target `z0` spans all 4 diverse architectural styles,
the ControlNet CANNOT cheat by copying Tuxemon colors — it can ONLY route spatial layout and
architecture footprints to Frozen SD2's open-vocabulary cross-attention!
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler
from PIL import Image

from src.dynamics_controlnet import FrozenSD2ControlWorld, extract_structure_bottleneck
from src.paths import pretrained_snapshot, project_path

THEME_TRAIN_CAPTIONS: List[str] = [
    "top-down overhead 16-bit RPG village map with modern houses, trees, signs, grass, and cobblestone paths, colorful pixel art",
    "top-down overhead RPG medieval Gothic stone castle kingdom with grey stone turrets, battlements, arched oak gates, and cobblestone plaza",
    "top-down overhead RPG ancient Japanese Edo castle town with curved dark-slate pagoda roofs, crimson pillars, cherry blossom trees, and wooden inns",
    "top-down overhead RPG futuristic sci-fi cyberpunk megacity with glowing cyan and magenta neon steel towers, rain-slick metal roads, and holographic billboards",
]


@torch.no_grad()
def precompute_original_bottleneck_conds(
    orig_latents_fp16: np.ndarray,
    vae_ckpt: str,
    sd2_snapshot: str,
    device: torch.device,
) -> torch.Tensor:
    """Decode 480 original latents using our crisp Pixel-Art VAE Decoder -> extract (480, 3, 256, 384) bottleneck tensors."""
    vae = AutoencoderKL.from_pretrained(sd2_snapshot, subfolder="vae", torch_dtype=torch.float16).to(device).eval()
    if os.path.exists(vae_ckpt):
        ft = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
        vae.decoder.load_state_dict(ft["decoder"])
        vae.post_quant_conv.load_state_dict(ft["post_quant_conv"])
    sf = float(vae.config.scaling_factor)

    conds = []
    n = orig_latents_fp16.shape[0]
    for i in range(0, n, 32):
        zb = torch.from_numpy(orig_latents_fp16[i : i + 32].astype(np.float16)).to(device)
        imgs = vae.decode(zb / sf).sample.float().clamp(-1.0, 1.0)
        imgs_u8 = ((imgs.permute(0, 2, 3, 1).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        for im in imgs_u8:
            conds.append(extract_structure_bottleneck(im).half())

    del vae
    torch.cuda.empty_cache()
    return torch.stack(conds, dim=0)  # (480, 3, 256, 384) fp16 on CPU


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    torch.cuda.reset_peak_memory_stats()

    out_dir = project_path("checkpoints/option1_controlnet")
    os.makedirs(out_dir, exist_ok=True)
    sd2_snap = pretrained_snapshot("sd2")

    print("Loading 480 cross-theme anchor poses & extracting color-free 3-ch structural bottlenecks...")
    t0 = time.perf_counter()
    cl = np.load(project_path("data/multitheme_world_dataset/cross_theme_latents.npy"))  # (480, 4, 4, 32, 48) fp16
    cond_cpu = precompute_original_bottleneck_conds(
        cl[:, 0],
        vae_ckpt=project_path("checkpoints/vae_decoder_pixelart/decoder_fp16.pt"),
        sd2_snapshot=sd2_snap,
        device=device,
    )
    z_all = torch.from_numpy(cl.copy()).half()  # (480, 4, 4, 32, 48) CPU fp16
    print(f"Precomputed cond_cpu {tuple(cond_cpu.shape)} in {time.perf_counter() - t0:.1f}s")

    print("Initializing Frozen SD2 Prior + Trainable ControlNet...")
    model = FrozenSD2ControlWorld(sd2_snapshot=sd2_snap, torch_dtype=torch.bfloat16).to(device)
    model.controlnet = model.controlnet.float()  # keep master trainable weights fp32 under bf16 autocast
    model.controlnet.enable_gradient_checkpointing()
    model.controlnet.train()

    with torch.no_grad():
        txt_embs = torch.cat(
            [model.encode_prompt(cap, device, dtype=torch.bfloat16) for cap in THEME_TRAIN_CAPTIONS]
            + [model.encode_prompt("", device, dtype=torch.bfloat16)],
            dim=0,
        )  # (5, 77, 1024), index 4 = empty CFG null token

    # Pre-train validation visualization index
    unseen_emb = model.encode_prompt(
        "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, and sunlit oasis, top-down RPG game art",
        device,
        dtype=torch.bfloat16,
    )
    uncond_emb = txt_embs[4:5]

    opt = torch.optim.AdamW(model.controlnet.parameters(), lr=5e-5, weight_decay=1e-4, fused=True)
    total_opt_steps = int(os.environ.get("OPT1_STEPS", "1000"))
    bs = 8
    grad_accum = 2
    warmup = 60

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, total_opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    noise_sched = model.scheduler
    num_train_ts = int(noise_sched.config.num_train_timesteps)

    n_poses, n_themes = z_all.shape[0], z_all.shape[1]
    loss_log = []
    t_train0 = time.perf_counter()

    for opt_step in range(1, total_opt_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            p_idx = rng.integers(0, n_poses, size=bs)
            k_idx = rng.integers(0, n_themes, size=bs)

            z0 = z_all[p_idx, k_idx].to(device=device, dtype=torch.bfloat16)
            cond = cond_cpu[p_idx].to(device=device, dtype=torch.bfloat16)

            # Spatial flip & mild structural contrast jitter so bottleneck stays strict!
            if rng.random() < 0.5:
                z0 = torch.flip(z0, dims=[-1])
                cond = torch.flip(cond, dims=[-1])
            if rng.random() < 0.5:
                gain = float(rng.uniform(0.85, 1.15))
                bias = float(rng.uniform(-0.06, 0.06))
                cond = (cond * gain + bias).clamp(0.0, 1.0)

            txt_ids = torch.where(
                torch.tensor(rng.random(bs) < 0.10, device=device),
                torch.full((bs,), 4, device=device, dtype=torch.long),
                torch.from_numpy(k_idx).to(device=device, dtype=torch.long),
            )
            txt = txt_embs[txt_ids]

            ts = torch.randint(0, num_train_ts, (bs,), device=device, dtype=torch.long)
            eps = torch.randn_like(z0)
            zt = noise_sched.add_noise(z0, eps, ts)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                down_res, mid_res = model.controlnet(
                    zt, ts, encoder_hidden_states=txt, controlnet_cond=cond, return_dict=False
                )
                eps_pred = model.unet(
                    zt,
                    ts,
                    encoder_hidden_states=txt,
                    down_block_additional_residuals=down_res,
                    mid_block_additional_residual=mid_res,
                ).sample
                loss = F.mse_loss(eps_pred.float(), eps.float()) / float(grad_accum)

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.controlnet.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_log.append(step_loss)

        if opt_step % 200 == 0 or opt_step == 1:
            avg_l = float(np.mean(loss_log[-100:]))
            elapsed = time.perf_counter() - t_train0
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[Step {opt_step:4d}/{total_opt_steps}] mse_loss={avg_l:.5f} | elapsed={elapsed:.1f}s | peak_vram={vram_gb:.2f} GB")

        if opt_step in (500, total_opt_steps):
            # Quick unseen-prompt sample preview with base SD2 VAE Decoder
            model.controlnet.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dpm = DPMSolverMultistepScheduler.from_config(
                    model.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True, solver_order=2
                )
                dpm.set_timesteps(16, device=device)
                g = torch.Generator(device=device).manual_seed(42)
                lat = torch.randn((1, 4, 32, 48), device=device, dtype=torch.bfloat16, generator=g)
                c_val = cond_cpu[0:1].to(device=device, dtype=torch.bfloat16)
                txt_cfg = torch.cat([uncond_emb, unseen_emb], dim=0)
                c_cfg = torch.cat([c_val, c_val], dim=0)
                for t_val in dpm.timesteps:
                    lat_in = dpm.scale_model_input(torch.cat([lat, lat], dim=0), t_val)
                    dr, mr = model.controlnet(lat_in, t_val, encoder_hidden_states=txt_cfg, controlnet_cond=c_cfg, return_dict=False)
                    eu, ec = model.unet(
                        lat_in, t_val, encoder_hidden_states=txt_cfg,
                        down_block_additional_residuals=dr, mid_block_additional_residual=mr,
                    ).sample.chunk(2)
                    lat = dpm.step(eu + 7.5 * (ec - eu), t_val, lat).prev_sample
                rec = model.vae.decode(lat / model.scaling_factor).sample.float().clamp(-1.0, 1.0)
                vis = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
                Image.fromarray(vis).save(os.path.join(out_dir, f"val_egypt_step{opt_step}.png"))
            model.controlnet.train()

    ckpt_path = os.path.join(out_dir, "controlnet_fp16.pt")
    torch.save({k: v.detach().half().cpu() for k, v in model.controlnet.state_dict().items()}, ckpt_path)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    with open(os.path.join(out_dir, "train_metrics.json"), "w") as f:
        json.dump(
            {
                "steps": total_opt_steps,
                "final_loss_100": round(float(np.mean(loss_log[-100:])), 5),
                "train_sec": round(time.perf_counter() - t_train0, 1),
                "peak_vram_gb": round(peak_gb, 2),
                "ckpt_path": ckpt_path,
            },
            f,
            indent=2,
        )
    print(f"Saved Option 1 ControlNet to {ckpt_path} (Peak VRAM={peak_gb:.2f} GB)")


if __name__ == "__main__":
    main()
