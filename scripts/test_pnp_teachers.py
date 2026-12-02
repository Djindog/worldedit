"""A/B test Plug-and-Play (PnP) Structure-Locked High-Strength SDXL Teachers (100% Pure Base SDXL).

Compares:
  Col 1: Canonical Paper Town + Edited Medieval Fortress (384x256 -> 768x512)
  Col 2: PnP Structure-Locked SDXL (strength=0.76, micro-texture pre-cond)
  Col 3: PnP Structure-Locked SDXL (strength=0.82, micro-texture pre-cond)
across Clay Diorama, Watercolor, Cyberpunk Neon Night, and Studio Ghibli Fantasy.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline
from diffusers.models.attention_processor import AttnProcessor2_0
from PIL import Image, ImageDraw

from src.paths import project_path, pretrained_snapshot


class PnPAttnProcessor:
    """Zero-extra-weight Plug-and-Play Self-Attention Q/K Structure Injection for Base SDXL."""

    def __init__(self, state: Dict[str, float]) -> None:
        self.state = state

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_self = encoder_hidden_states is None
        if is_self:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # PnP Self-Attention Q/K injection from batch[0] (canonical structure branch) -> batch[1:] (styled uncond+cond)
        alpha_qk = self.state.get("alpha_qk", 0.0)
        if is_self and alpha_qk > 0.0 and batch_size == 3:
            query = torch.cat([query[:1], (1.0 - alpha_qk) * query[1:] + alpha_qk * query[:1]], dim=0)
            key = torch.cat([key[:1], (1.0 - alpha_qk) * key[1:] + alpha_qk * key[:1]], dim=0)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def add_organic_microtexture(img_f32: np.ndarray, strength: float, seed: int = 0) -> np.ndarray:
    """Inject subtle two-scale organic texture to break up Paper Town's completely flat uniform tiles."""
    H, W = img_f32.shape[:2]
    rng = np.random.default_rng(seed)
    n_coarse = cv2.resize(rng.normal(0.0, 1.0, (H // 16, W // 16, 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    n_fine = cv2.resize(rng.normal(0.0, 1.0, (H // 4, W // 4, 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    tex = (0.65 * n_coarse + 0.35 * n_fine)[..., None]
    return img_f32 + tex * strength


def precondition_rich(canon_rgb: np.ndarray, style_tag: str, out_w: int = 1152, out_h: int = 768) -> Tuple[np.ndarray, np.ndarray]:
    """Return (struct_rgb_1152, styled_init_rgb_1152)."""
    # Clean smoothed canonical reference (keeps crisp building/road geometry without 2x pixel staircases)
    smooth = cv2.bilateralFilter(canon_rgb, d=5, sigmaColor=45, sigmaSpace=5)
    struct_up = cv2.resize(smooth, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    pre = struct_up.astype(np.float32)
    if style_tag == "clay":
        # Soften black outlines strongly so SDXL sculpts rich 3D tactile clay & miniature turf
        s_clay = cv2.bilateralFilter(canon_rgb, d=7, sigmaColor=65, sigmaSpace=7)
        pre = cv2.resize(s_clay, (out_w, out_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        pre = pre * np.array([1.06, 1.00, 0.90], dtype=np.float32) + np.array([10.0, 5.0, 0.0], dtype=np.float32)
        pre = add_organic_microtexture(pre, strength=10.0, seed=11)
    elif style_tag == "watercolor":
        pre = pre * np.array([0.74, 0.74, 0.72], dtype=np.float32) + np.array([72.0, 70.0, 62.0], dtype=np.float32)
        pre = add_organic_microtexture(pre, strength=11.0, seed=22)
    elif style_tag == "cyberpunk":
        # Rich dark rain-slicked night shadows + high contrast accents so neon signage & puddles pop dramatically!
        pre = pre * np.array([0.28, 0.25, 0.46], dtype=np.float32) + np.array([4.0, 4.0, 18.0], dtype=np.float32)
        pre = add_organic_microtexture(pre, strength=13.0, seed=33)
    elif style_tag == "fantasy":
        pre = pre * np.array([1.05, 1.01, 0.89], dtype=np.float32) + np.array([8.0, 4.0, 0.0], dtype=np.float32)
        pre = add_organic_microtexture(pre, strength=10.0, seed=44)

    return struct_up, np.clip(pre, 0, 255).astype(np.uint8)


@torch.no_grad()
def run_pnp_sdxl(
    pipe: StableDiffusionXLImg2ImgPipeline,
    struct_up: np.ndarray,
    init_up: np.ndarray,
    pos_prompt: str,
    neg_prompt: str,
    strength: float = 0.78,
    num_steps: int = 24,
    guidance_scale: float = 9.0,
    pnp_frac: float = 0.42,
    alpha_qk_max: float = 0.65,
    alpha_feat_max: float = 0.40,
    seed: int = 42,
) -> np.ndarray:
    device = pipe.device
    dtype = torch.float16
    H, W = struct_up.shape[:2]

    if pipe.vae.dtype != torch.float32:
        pipe.vae.to(torch.float32)

    def enc(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 127.5 - 1.0
        return (pipe.vae.encode(t).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype=dtype)

    z_struct = enc(struct_up)
    z_init = enc(init_up)

    # Encode prompts: [ref_neutral, neg_style, pos_style]
    ref_prompt = "top-down overhead RPG village scene with buildings roads grass trees and adventurer"
    p_ref, _, pool_ref, _ = pipe.encode_prompt(
        prompt=ref_prompt, prompt_2=ref_prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=False
    )
    p_pos, p_neg, pool_pos, pool_neg = pipe.encode_prompt(
        prompt=pos_prompt,
        prompt_2=pos_prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=neg_prompt,
        negative_prompt_2=neg_prompt,
    )
    cat_embeds_3 = torch.cat([p_ref, p_neg, p_pos], dim=0).to(dtype=dtype)
    cat_pooled_3 = torch.cat([pool_ref, pool_neg, pool_pos], dim=0).to(dtype=dtype)
    add_time_3 = torch.tensor([[H, W, 0, 0, H, W]], device=device, dtype=dtype).repeat(3, 1)

    cat_embeds_2 = torch.cat([p_neg, p_pos], dim=0).to(dtype=dtype)
    cat_pooled_2 = torch.cat([pool_neg, pool_pos], dim=0).to(dtype=dtype)
    add_time_2 = torch.tensor([[H, W, 0, 0, H, W]], device=device, dtype=dtype).repeat(2, 1)

    # Install PnP attention processors on up_blocks.0 and up_blocks.1 self-attention + ResNet feature hook
    pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
    orig_procs = dict(pipe.unet.attn_processors)
    new_procs = {}
    for name, proc in orig_procs.items():
        if ("up_blocks.0." in name or "up_blocks.1." in name) and "attn1.processor" in name:
            new_procs[name] = PnPAttnProcessor(pnp_state)
        else:
            new_procs[name] = proc
    pipe.unet.set_attn_processor(new_procs)

    def res_hook(module, inp, out):
        af = pnp_state["alpha_feat"]
        if af > 0.0 and out.shape[0] == 3:
            return torch.cat([out[:1], (1.0 - af) * out[1:] + af * out[:1]], dim=0)
        return out

    hooks = [
        pipe.unet.up_blocks[0].resnets[1].register_forward_hook(res_hook),
        pipe.unet.up_blocks[1].resnets[0].register_forward_hook(res_hook),
    ]

    try:
        sched = pipe.scheduler
        sched.set_timesteps(num_steps, device=device)
        init_timestep = min(int(num_steps * strength), num_steps)
        t_start = max(num_steps - init_timestep, 0)
        timesteps = sched.timesteps[t_start:]
        n_active = len(timesteps)
        pnp_steps = int(round(n_active * pnp_frac))

        gen = torch.Generator(device=device).manual_seed(seed)
        eps = torch.randn(z_init.shape, device=device, dtype=dtype, generator=gen)
        z = sched.add_noise(z_init, eps, timesteps[0:1])

        for i, t in enumerate(timesteps):
            if i < pnp_steps:
                # Linearly decay structure injection over first pnp_frac of steps -> locks exact layout, then frees textures!
                decay = 1.0 - (i / max(1, pnp_steps))
                pnp_state["alpha_qk"] = alpha_qk_max * (0.4 + 0.6 * decay)
                pnp_state["alpha_feat"] = alpha_feat_max * decay
                z_ref_t = sched.add_noise(z_struct, eps, t.unsqueeze(0))
                lat_in = torch.cat([z_ref_t, z, z], dim=0)
                lat_in = sched.scale_model_input(lat_in, t)
                pred = pipe.unet(
                    lat_in,
                    t,
                    encoder_hidden_states=cat_embeds_3,
                    added_cond_kwargs={"text_embeds": cat_pooled_3, "time_ids": add_time_3},
                ).sample
                _, eu, ec = pred.chunk(3)
            else:
                pnp_state["alpha_qk"] = 0.0
                pnp_state["alpha_feat"] = 0.0
                lat_in = torch.cat([z, z], dim=0)
                lat_in = sched.scale_model_input(lat_in, t)
                pred = pipe.unet(
                    lat_in,
                    t,
                    encoder_hidden_states=cat_embeds_2,
                    added_cond_kwargs={"text_embeds": cat_pooled_2, "time_ids": add_time_2},
                ).sample
                eu, ec = pred.chunk(2)

            noise_pred = eu + guidance_scale * (ec - eu)
            z = sched.step(noise_pred, t, z).prev_sample

        rec = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1.0, 1.0)
        return ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    finally:
        for h in hooks:
            h.remove()
        pipe.unet.set_attn_processor(orig_procs)


def main() -> None:
    out_dir = project_path('outputs/verify_pnp_teachers')
    os.makedirs(out_dir, exist_ok=True)

    # Use our exact canonical frame with edited medieval fortress from outputs/demo/03_after_edit1_fortress.png
    canon_rgb = np.array(Image.open(project_path('outputs/demo/03_after_edit1_fortress.png')).convert("RGB"))

    snapshot = pretrained_snapshot("sdxl")
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(snapshot, torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.vae.to(torch.float32)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    styles = [
        (
            "clay",
            "exquisite handcrafted Nintendo Link's Awakening 3d clay diorama miniature village, sculpted polymer clay medieval stone fortress with red clay towers, lush miniature moss grass tufts, sandy pebbled path, cute clay adventurer figurine with blue cap, tactile matte plasticine fingerprints, soft warm tilt-shift macro studio lighting, ultra detailed",
            "2d drawing, flat vector, black outlines, ink lines, dark borders, cartoon outline, pixel art, 8-bit, 16-bit, flat green, empty, blurry, muddy, text, watermark",
        ),
        (
            "watercolor",
            "masterpiece Studio Ghibli hand-painted watercolor RPG village illustration on textured cold-press cotton paper, charming medieval stone fortress with red turrets, lush painted wildflower meadow grass, sunlit dirt road, cute watercolor adventurer with blue cap, delicate ink linework, rich luminous layered pigment washes, crisp detailed",
            "pixel art, 8-bit, 16-bit, blocky, flat digital fill, empty plain color, blurry, muddy, 3d render, plastic, text, watermark",
        ),
        (
            "cyberpunk",
            "breathtaking futuristic cyberpunk neon city street at rainy midnight, glowing cyan and hot magenta neon signs and holographic storefront billboards, sleek neon-lit fortified cyberpunk citadel, wet rain-slicked dark asphalt road reflecting neon lights, glowing sci-fi tech panels, cute cyberpunk adventurer wearing blue cap, razor sharp high contrast cinematic lighting",
            "daylight, bright green grass, flat purple tint, foggy, muddy, blurry, pixel art, 8-bit, 16-bit, empty, low contrast, text, watermark",
        ),
        (
            "fantasy",
            "breathtaking hand-drawn Studio Ghibli medieval fantasy RPG town storybook illustration, ornate stone castle fortress with red banners, lush detailed painted grass blades and cobblestone path, cozy wooden timber shop, cute fantasy adventurer with blue cap, golden afternoon sunlight, crisp fine pen ink and rich gouache painting",
            "pixel art, 8-bit, 16-bit, blocky, flat plain color, blurry, smeared, muddy, 3d render, photo, text, watermark",
        ),
    ]

    for tag, pos, neg in styles:
        struct_up, init_up = precondition_rich(canon_rgb, tag, out_w=1152, out_h=768)
        t0 = time.perf_counter()
        out_76 = run_pnp_sdxl(pipe, struct_up, init_up, pos, neg, strength=0.76, num_steps=24, guidance_scale=9.0, pnp_frac=0.45, alpha_qk_max=0.65, alpha_feat_max=0.42, seed=42)
        t1 = time.perf_counter() - t0
        out_84 = run_pnp_sdxl(pipe, struct_up, init_up, pos, neg, strength=0.84, num_steps=24, guidance_scale=9.2, pnp_frac=0.48, alpha_qk_max=0.70, alpha_feat_max=0.48, seed=42)
        t2 = time.perf_counter() - t0 - t1

        # Save HD 768x512 side-by-side strip (Canon | PnP s=0.76 | PnP s=0.84)
        c_hd = cv2.resize(canon_rgb, (768, 512), interpolation=cv2.INTER_NEAREST)
        a_hd = cv2.resize(out_76, (768, 512), interpolation=cv2.INTER_AREA)
        b_hd = cv2.resize(out_84, (768, 512), interpolation=cv2.INTER_AREA)

        strip = Image.new("RGB", (768 * 3 + 16, 512 + 30), (16, 18, 24))
        draw = ImageDraw.Draw(strip)
        draw.text((8, 7), f"[{tag.upper()}] Canon (2x nearest) | PnP-SDXL s=0.76 ({t1:.1f}s) | PnP-SDXL s=0.84 ({t2:.1f}s) — Native HD 768x512", fill=(235, 240, 248))
        strip.paste(Image.fromarray(c_hd), (4, 28))
        strip.paste(Image.fromarray(a_hd), (776, 28))
        strip.paste(Image.fromarray(b_hd), (1548, 28))
        out_p = os.path.join(out_dir, f"pnp_{tag}.png")
        strip.save(out_p)
        print(f"Saved {out_p} (s0.76={t1:.1f}s, s0.84={t2:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
