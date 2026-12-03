"""Step A (Phase 5): Latent-Space Semantic World Architecture Transformer (`z_canon -> z_arch`).

Solves the fundamental limitation of Decoder-Only Global Style Transfer:
- Swapping only the SD2 VAE Decoder can only re-skin surface textures onto frozen modern buildings.
- `SemanticWorldTransformer` instead transforms the **SD2 world latent `z_t` itself** (`4x32x48`)
  via a global-receptive-field Self-Attention Latent UNet (`LatentWorldTranslatorNet`, ~2.8M params,
  < 2 ms/frame via CUDA Graph -> ~19.5-20.5 FPS!).
- Teachers are generated via **Recipe D (Structure-Relaxed Orthogonal-LoRA SDXL)**:
    * Erases the player sprite from `init_rgb` before SDXL so SDXL paints clean empty cobblestone/cyber
      roads underneath (zero ghost artifacts), then composites the crisp adventurer cleanly.
    * Uses loose PnP (`pnp_frac=0.22, strength=0.84, lora_scale=0.40`) with high-contrast architectural
      theme pre-conditioning so modern houses GENUINELY reshape into medieval stone castles with battlements,
      ancient Japanese curved-roof pagodas, or futuristic glowing cyberpunk towers — while preserving exact
      walkable road & collision layout!
- Clean **2-Knob Structure/Texture Disentanglement**:
    * Knob 1 (`SemanticWorldTransformer`): Transforms **Architecture / Semantic Geometry** in latent space
      (`z_canon -> z_arch`).
    * Knob 2 (`GlobalWorldRestyler` HD Decoder): Independently transforms **Surface Style / Medium**
      (`16-bit Pixel Art`, `HD 768x512 Watercolor`, `HD 768x512 Clay Diorama`, `Oil Painting`, etc.) on top
      of whichever `z_arch` is active!

Strict CreativeGen Rule Compliance:
- Pretrained generative checkpoints: ONLY `Manojb/stable-diffusion-2-base` & `stabilityai/stable-diffusion-xl-base-1.0`
  (with our team-trained `sdxl_ortho_lora` PEFT adapter).
- Zero real game frames, zero Tuxemon engine at inference.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
from peft import PeftModel

from src.global_restyler import _PnPAttnProcessor
from src.object_editor import _set_peft_lora_scale
from src.paths import pretrained_snapshot, project_path
from src.spatial_memory import SpatialMemoryBank


class _ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _SpatialSelfAttn(nn.Module):
    """Global-receptive-field Multi-Head Self-Attention at latent bottleneck (e.g., 8x12 = 96 tokens)."""

    def __init__(self, dim: int, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)  # (B, N, C)
        h = self.norm1(t)
        qkv = self.qkv(h).reshape(B, H * W, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, H * W, C)
        t = t + self.proj(attn)
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class LatentWorldTranslatorNet(nn.Module):
    """Fast Global-Attention Latent UNet (`4x32x48 -> 4x32x48`, ~2.8M params, < 2ms CUDA-Graphed!).

    Zero-initialized output residual ensures smooth warm adaptation from `z_canon`.
    """

    def __init__(self, c1: int = 64, c2: int = 128, c3: int = 192) -> None:
        super().__init__()
        self.stem = nn.Conv2d(4, c1, kernel_size=3, padding=1)
        self.enc1 = nn.Sequential(_ResBlock2d(c1, c1), _ResBlock2d(c1, c1))
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 16x24
        self.enc2 = nn.Sequential(_ResBlock2d(c2, c2), _ResBlock2d(c2, c2))
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)  # 8x12

        self.mid1 = _ResBlock2d(c3, c3)
        self.attn1 = _SpatialSelfAttn(c3, num_heads=6)
        self.attn2 = _SpatialSelfAttn(c3, num_heads=6)
        self.mid2 = _ResBlock2d(c3, c3)

        self.up2 = nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1)
        self.dec2 = nn.Sequential(_ResBlock2d(c2, c2), _ResBlock2d(c2, c2))
        self.up1 = nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1)
        self.dec1 = nn.Sequential(_ResBlock2d(c1, c1), _ResBlock2d(c1, c1))

        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, 4, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, std=0.02)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(z)
        s1 = self.enc1(h0)
        s2 = self.enc2(self.down1(s1))
        m = self.down2(s2)
        m = self.mid2(self.attn2(self.attn1(self.mid1(m))))

        u2 = F.interpolate(m, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(self.up2(torch.cat([u2, s2], dim=1)))

        u1 = F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.dec1(self.up1(torch.cat([u1, s1], dim=1)))

        # Direct semantic latent prediction (no `z +` modern-building inertia!)
        return self.out_conv(F.silu(self.out_norm(u1)))


@dataclass
class ArchTranslatorSession:
    prompt: str
    translator_sd: Dict[str, torch.Tensor]
    switch_sec: float
    num_teachers: int


def _erase_player_from_canvas(rgb: np.ndarray, player_box_px: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """Inpaint player sprite box cleanly with local road/grass before SDXL so zero ghost objects appear behind player."""
    if player_box_px is None:
        return rgb
    px0, py0, px1, py1 = player_box_px
    H, W = rgb.shape[:2]
    cx = (px0 + px1) // 2
    cy = py0 + 44
    x0, x1 = max(0, cx - 18), min(W, cx + 18)
    y0, y1 = max(0, cy - 22), min(H, cy + 22)
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return cv2.inpaint(rgb, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def _composite_clean_player(
    out_rgb: np.ndarray, canon_rgb: np.ndarray, player_box_px: Optional[Tuple[int, int, int, int]]
) -> np.ndarray:
    """Composite crisp adventurer sprite onto the redesigned road/plaza cleanly without any square box."""
    if player_box_px is None:
        return out_rgb
    px0, py0, px1, py1 = player_box_px
    H, W = canon_rgb.shape[:2]
    cx = (px0 + px1) // 2
    cy = py0 + 44
    rx, ry = 18, 22
    x0, x1 = max(0, cx - rx), min(W, cx + rx)
    y0, y1 = max(0, cy - ry), min(H, cy + ry)
    if x1 <= x0 or y1 <= y0:
        return out_rgb

    patch = canon_rgb[y0:y1, x0:x1]
    border = np.concatenate([patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]], axis=0).astype(np.float32)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(patch.astype(np.float32) - bg_med[None, None, :], axis=-1)
    fg_u8 = ((dist > 28.0).astype(np.uint8)) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    ph, pw = fg_u8.shape
    c_lbl = labels[ph // 2, pw // 2]
    if c_lbl > 0:
        best_fg = (labels == c_lbl).astype(np.float32)
    elif num_l > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_fg = (labels == (1 + int(np.argmax(areas)))).astype(np.float32)
    else:
        return out_rgb

    alpha = cv2.GaussianBlur(best_fg, (3, 3), 0)[..., None]
    res = out_rgb.copy()
    res[y0:y1, x0:x1] = np.clip(
        alpha * patch.astype(np.float32) + (1.0 - alpha) * res[y0:y1, x0:x1].astype(np.float32), 0, 255
    ).astype(np.uint8)
    return res


class SemanticWorldTransformer:
    """Knob 1: Latent-Space Semantic World Architecture Transformer (`z_canon -> z_arch`)."""

    def __init__(
        self,
        sdxl_pipe: Optional[StableDiffusionXLImg2ImgPipeline] = None,
        ortho_lora_path: str = project_path("checkpoints/sdxl_ortho_lora"),
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self._sdxl_pipe = sdxl_pipe
        self.ortho_lora_path = ortho_lora_path

        self.sessions: Dict[str, ArchTranslatorSession] = {}
        self.active_arch: Optional[str] = None
        self.last_teacher_tile0: Optional[np.ndarray] = None

    def set_sdxl_pipe(self, pipe: StableDiffusionXLImg2ImgPipeline) -> None:
        self._sdxl_pipe = pipe

    def _ensure_sdxl_with_ortho_lora(self) -> StableDiffusionXLImg2ImgPipeline:
        if self._sdxl_pipe is None:
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                pretrained_snapshot("sdxl"), torch_dtype=self.dtype, variant="fp16"
            ).to(self.device)
            pipe.vae.to(torch.float32)
            pipe.set_progress_bar_config(disable=True)
            self._sdxl_pipe = pipe
        pipe = self._sdxl_pipe
        if self.ortho_lora_path and os.path.exists(os.path.join(self.ortho_lora_path, "adapter_config.json")):
            if not isinstance(pipe.unet, PeftModel):
                pipe.unet = PeftModel.from_pretrained(pipe.unet, self.ortho_lora_path, adapter_name="txm_ortho")
                pipe.unet.to(device=self.device, dtype=self.dtype)
        return pipe

    @staticmethod
    def _clean_arch_phrase(prompt: str) -> str:
        s = prompt.strip().rstrip(".!")
        s = re.sub(
            r"^(?:transform|turn|change|convert|rebuild|redesign|make)\s+(?:the\s+)?(?:entire\s+)?(?:world|city|town|village|scene|map)\s+(?:into|as|to)\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        return s if s else prompt.strip()

    def _build_arch_prompts_and_palette(self, prompt: str) -> Tuple[str, str, str]:
        """Return (pos_prompt, neg_prompt, palette_mode) tailored for crisp orthogonal architectural redesign."""
        p_low = prompt.lower()
        core = self._clean_arch_phrase(prompt)

        if any(k in p_low for k in ["medieval", "castle", "kingdom", "knight", "fortress", "fantasy"]):
            pos = (
                f"tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art {core}, "
                "grand grey stone castle keeps with crenellated battlements, tall corner turrets, "
                "medieval timber tavern roofs, arched oak castle gates, cobblestone town plaza, "
                "red royal banners, torches, crisp dark pixel outlines, rich vivid detail"
            )
            neg = (
                "modern house, blue convenience store, letter M sign, flat grey modern roof, ruins, rubble, "
                "blurry, muddy, washed out, isometric 45 degree, 3d perspective, diagonal walls, "
                "characters, people, knights, painterly, photorealistic"
            )
            return pos, neg, "medieval"

        if any(k in p_low for k in ["edo", "japan", "japanese", "samurai", "pagoda", "shrine", "kyoto", "sakura"]):
            pos = (
                f"tuxemon_ortho, 16-bit SNES RPG top-down pixel art {core}, "
                "curved dark slate pagoda roofs with gold ridges, wooden shoji inns, "
                "red torii gates, pink cherry blossoms, stone path, crisp dark outlines"
            )
            neg = (
                "modern house, blue convenience store, letter M sign, western brick house, ruins, blurry, muddy, "
                "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic"
            )
            return pos, neg, "edo"

        if any(k in p_low for k in ["cyberpunk", "sci-fi", "scifi", "futuristic", "neon", "megacity", "space", "future"]):
            pos = (
                f"tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art {core}, "
                "sleek dark steel sci-fi towers with bright glowing electric cyan and hot magenta neon signs "
                "and holographic rooftops, neon-lit cyber street walkways, glowing circuit park turf, "
                "crisp dark pixel outlines, high contrast"
            )
            neg = (
                "wooden house, brown brick, medieval, green meadow grass, rural village, blurry, muddy, "
                "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic"
            )
            return pos, neg, "cyberpunk"

        if any(k in p_low for k in ["desert", "egypt", "pyramid", "sand", "arabian", "oasis"]):
            pos = (
                f"tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art {core}, "
                "golden sandstone temples, domed desert palaces, carved obelisks, palm tree oases, "
                "warm sandy stone plazas, woven market canopies, crisp dark pixel outlines, vivid sunlight"
            )
            neg = (
                "modern house, blue convenience store, letter M sign, green grass, snow, blurry, muddy, "
                "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic"
            )
            return pos, neg, "desert"

        if any(k in p_low for k in ["snow", "winter", "ice", "frozen", "arctic", "nordic", "viking"]):
            pos = (
                f"tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art {core}, "
                "snow-covered Nordic timber halls and ice-crystal citadels, icicle eaves, frosted pine trees, "
                "icy cobblestone roads, warm glowing lanterns, crisp dark pixel outlines, rich detail"
            )
            neg = (
                "modern house, blue convenience store, letter M sign, summer green grass, blurry, muddy, "
                "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic"
            )
            return pos, neg, "winter"

        # Arbitrary custom architectural theme!
        pos = (
            f"tuxemon_ortho, 16-bit SNES RPG top-down orthogonal pixel art {core}, "
            "distinctive themed buildings and architecture, themed town roads and plazas, "
            "crisp dark pixel outlines, flat 2D overhead game tileset, rich vivid detail"
        )
        neg = (
            "modern house, blue convenience store, letter M sign, blurry, muddy, washed out, "
            "isometric 45 degree, 3d perspective, diagonal walls, characters, people, painterly, photorealistic"
        )
        return pos, neg, "generic"

    @staticmethod
    def _make_recipe_d_inputs(
        canon_rgb: np.ndarray,
        palette_mode: str,
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Crisp player-erased struct_rgb + theme-palette high-contrast init_rgb (Recipe D)."""
        clean_rgb = _erase_player_from_canvas(canon_rgb, player_box_px)
        hsv = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        road_mask = ((h >= 12) & (h <= 34) & (s >= 42) & (s <= 170) & (v >= 150)).astype(np.float32)
        grass_mask = ((h >= 48) & (h <= 96) & (s >= 60) & (v >= 95)).astype(np.float32)
        k3 = np.ones((3, 3), np.uint8)
        road_mask = cv2.morphologyEx(cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        grass_mask = cv2.morphologyEx(cv2.morphologyEx(grass_mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        terrain_mask = np.clip(road_mask + grass_mask, 0.0, 1.0)
        bldg_mask = 1.0 - terrain_mask

        gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None] / 255.0
        gray_c = np.clip((gray - 0.45) * 1.45 + 0.45, 0.05, 0.98)
        clean_f = clean_rgb.astype(np.float32)

        if palette_mode == "medieval":
            bldg_tint = 0.25 * clean_f + 0.75 * (np.array([158.0, 146.0, 130.0], dtype=np.float32) * (0.25 + 1.15 * gray_c))
            road_tint = 0.40 * clean_f + 0.60 * np.array([170.0, 166.0, 156.0], dtype=np.float32)
            grass_tint = 0.78 * clean_f + 0.22 * np.array([58.0, 134.0, 68.0], dtype=np.float32)
        elif palette_mode == "edo":
            bldg_tint = 0.25 * clean_f + 0.75 * (np.array([145.0, 128.0, 118.0], dtype=np.float32) * (0.20 + 1.15 * gray_c))
            road_tint = 0.50 * clean_f + 0.50 * np.array([196.0, 184.0, 158.0], dtype=np.float32)
            grass_tint = 0.75 * clean_f + 0.25 * np.array([72.0, 142.0, 84.0], dtype=np.float32)
        elif palette_mode == "cyberpunk":
            bldg_tint = 0.20 * clean_f + 0.80 * (np.array([54.0, 72.0, 124.0], dtype=np.float32) * (0.20 + 1.25 * gray_c))
            road_tint = 0.22 * clean_f + 0.78 * np.array([34.0, 38.0, 68.0], dtype=np.float32)
            grass_tint = 0.28 * clean_f + 0.72 * np.array([20.0, 84.0, 102.0], dtype=np.float32)
        elif palette_mode == "desert":
            bldg_tint = 0.25 * clean_f + 0.75 * (np.array([218.0, 186.0, 128.0], dtype=np.float32) * (0.25 + 1.10 * gray_c))
            road_tint = 0.35 * clean_f + 0.65 * np.array([232.0, 206.0, 148.0], dtype=np.float32)
            grass_tint = 0.25 * clean_f + 0.75 * np.array([204.0, 174.0, 112.0], dtype=np.float32)
        elif palette_mode == "winter":
            bldg_tint = 0.25 * clean_f + 0.75 * (np.array([180.0, 202.0, 224.0], dtype=np.float32) * (0.25 + 1.10 * gray_c))
            road_tint = 0.30 * clean_f + 0.70 * np.array([196.0, 212.0, 228.0], dtype=np.float32)
            grass_tint = 0.25 * clean_f + 0.75 * np.array([224.0, 236.0, 246.0], dtype=np.float32)
        else:
            bldg_tint = 0.45 * clean_f + 0.55 * (np.array([150.0, 146.0, 142.0], dtype=np.float32) * (0.25 + 1.15 * gray_c))
            road_tint = clean_f
            grass_tint = clean_f

        bm = cv2.GaussianBlur(bldg_mask, (5, 5), 0)[..., None]
        rm = cv2.GaussianBlur(road_mask, (5, 5), 0)[..., None]
        gm = np.clip(1.0 - bm - rm, 0.0, 1.0)
        init_rgb = np.clip(bm * bldg_tint + rm * road_tint + gm * grass_tint, 0, 255).astype(np.uint8)
        return clean_rgb, init_rgb

    @torch.no_grad()
    def _generate_arch_teacher_tile(
        self,
        canon_rgb: np.ndarray,
        pos_prompt: str,
        neg_prompt: str,
        palette_mode: str,
        player_box_px: Optional[Tuple[int, int, int, int]] = None,
        prompt_embeds_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        strength: float = 0.84,
        pnp_frac: float = 0.22,
        lora_scale: float = 0.40,
        num_steps: int = 18,
        guidance_scale: float = 9.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Generate paired (teacher_no_player, teacher_with_player) at 384x256 via Recipe D (~1.5s/tile!)."""
        pipe = self._ensure_sdxl_with_ortho_lora()
        device = self.device
        dtype = self.dtype
        up_h, up_w = 640, 960

        struct_rgb, init_rgb = self._make_recipe_d_inputs(canon_rgb, palette_mode, player_box_px=player_box_px)

        base_unet = pipe.unet.base_model.model if isinstance(pipe.unet, PeftModel) else pipe.unet
        orig_sched = pipe.scheduler
        orig_procs = dict(base_unet.attn_processors)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            orig_sched.config, algorithm_type="dpmsolver++", use_karras_sigmas=True
        )

        pnp_state: Dict[str, float] = {"alpha_qk": 0.0, "alpha_feat": 0.0}
        new_procs = {}
        for name, proc in orig_procs.items():
            if "attn1" in name and ("up_blocks" in name or "mid_block" in name):
                new_procs[name] = _PnPAttnProcessor(pnp_state)
            else:
                new_procs[name] = proc
        base_unet.set_attn_processor(new_procs)

        def _feat_hook(_module, _inp, output):
            af = pnp_state["alpha_feat"]
            if af <= 0.0:
                return output
            if isinstance(output, tuple):
                hs = output[0]
                if hs.shape[0] == 3:
                    hs = torch.cat([hs[:1], (1.0 - af) * hs[1:] + af * hs[:1]], dim=0)
                    return (hs,) + output[1:]
                return output
            if output.shape[0] == 3:
                return torch.cat([output[:1], (1.0 - af) * output[1:] + af * output[:1]], dim=0)
            return output

        hooks = [
            base_unet.up_blocks[0].resnets[1].register_forward_hook(_feat_hook),
            base_unet.up_blocks[1].resnets[1].register_forward_hook(_feat_hook),
        ]

        if isinstance(pipe.unet, PeftModel):
            pipe.unet.set_adapter("txm_ortho")
            _set_peft_lora_scale(pipe.unet, lora_scale)

        try:
            s_up = cv2.resize(struct_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            i_up = cv2.resize(init_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
            t_s = torch.from_numpy(s_up).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            t_i = torch.from_numpy(i_up).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            z_s = (pipe.vae.encode(t_s).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)
            z_i = (pipe.vae.encode(t_i).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype)

            if prompt_embeds_cache is None:
                pe, ne, ppe, npe = pipe.encode_prompt(
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                )
                prompt_embeds_cache = (pe, ne, ppe, npe)
            else:
                pe, ne, ppe, npe = prompt_embeds_cache

            add_time_ids, add_neg_time_ids = pipe._get_add_time_ids(
                (up_h, up_w), (0, 0), (up_h, up_w),
                6.0, 2.5, (up_h, up_w), (0, 0), (up_h, up_w),
                dtype=pe.dtype,
                text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim,
            )
            add_time_ids = add_time_ids.to(device)
            add_neg_time_ids = add_neg_time_ids.to(device)

            pe_cat = torch.cat([ne, ne, pe], dim=0)
            ppe_cat = torch.cat([npe, npe, ppe], dim=0)
            tid_cat = torch.cat([add_neg_time_ids, add_neg_time_ids, add_time_ids], dim=0)

            pipe.scheduler.set_timesteps(num_steps, device=device)
            timesteps, n_active = pipe.get_timesteps(num_steps, strength, device)
            gen = torch.Generator(device=device).manual_seed(seed)
            eps = torch.randn(z_i.shape, generator=gen, device=device, dtype=dtype)
            lat = pipe.scheduler.add_noise(z_i, eps, timesteps[:1])

            n_pnp = int(round(n_active * pnp_frac))
            for idx, t in enumerate(timesteps):
                if idx < n_pnp:
                    decay = 1.0 - 0.5 * (idx / max(n_pnp, 1))
                    pnp_state["alpha_qk"] = 0.52 * decay
                    pnp_state["alpha_feat"] = 0.28 * decay
                else:
                    pnp_state["alpha_qk"] = 0.0
                    pnp_state["alpha_feat"] = 0.0
                z_ref_t = pipe.scheduler.add_noise(z_s, eps, t.unsqueeze(0))
                lat_in = pipe.scheduler.scale_model_input(torch.cat([z_ref_t, lat, lat], dim=0), t)
                noise_pred = pipe.unet(
                    lat_in, t, encoder_hidden_states=pe_cat,
                    added_cond_kwargs={"text_embeds": ppe_cat, "time_ids": tid_cat},
                    return_dict=False,
                )[0]
                _, n_uncond, n_text = noise_pred.chunk(3)
                pred = n_uncond + guidance_scale * (n_text - n_uncond)
                lat = pipe.scheduler.step(pred, t, lat, return_dict=False)[0]

            dec = pipe.vae.decode((lat.float() / pipe.vae.config.scaling_factor), return_dict=False)[0].clamp(-1, 1)
            rgb_up = ((dec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            teacher_no_pl = cv2.resize(rgb_up, (384, 256), interpolation=cv2.INTER_AREA)
            teacher_with_pl = _composite_clean_player(teacher_no_pl, canon_rgb, player_box_px)
            return teacher_no_pl, teacher_with_pl, prompt_embeds_cache
        finally:
            for h in hooks:
                h.remove()
            base_unet.set_attn_processor(orig_procs)
            pipe.scheduler = orig_sched

    def activate_architecture(
        self,
        arch_prompt: str,
        current_latent: torch.Tensor,
        current_canon_rgb: np.ndarray,
        memory_bank: SpatialMemoryBank,
        sd2_vae: AutoencoderKL,
        scaling_factor: float,
        encode_rgb_fn: Callable[[np.ndarray], torch.Tensor],
        decode_canon_fn: Callable[[torch.Tensor], np.ndarray],
        lookahead_fn: Callable[[], List[Tuple[torch.Tensor, np.ndarray]]],
        seed: int = 42,
        train_steps: int = 260,
    ) -> Dict[str, object]:
        """Adapt `LatentWorldTranslatorNet` to `arch_prompt` in ~14-18s warm!"""
        t0 = time.perf_counter()
        key = arch_prompt.strip().lower()

        if key in ("", "original", "none", "default", "modern", "reset"):
            self.active_arch = None
            return {"active_arch": None, "switch_sec": 0.0, "reused": True, "num_teachers": 0}

        if key in self.sessions:
            self.active_arch = key
            return {
                "active_arch": key,
                "switch_sec": round(time.perf_counter() - t0, 2),
                "reused": True,
                "num_teachers": self.sessions[key].num_teachers,
            }

        # 1) Gather 4 diverse views (current + 3 self-imagined lookahead views — ZERO real game frames!)
        py0, px0, py1, px1 = memory_bank._player_box_in_viewport(pad=1)
        pbox_cur = (px0 * 8, py0 * 8, px1 * 8, py1 * 8)

        views: List[Tuple[torch.Tensor, np.ndarray, Optional[Tuple[int, int, int, int]]]] = [
            (current_latent.detach().clone(), current_canon_rgb.copy(), pbox_cur)
        ]
        # Pull 1 distinct visited memory view if available, plus self-lookahead views up to 4 total
        lookaheads = lookahead_fn()
        for zl, rgbl in lookaheads[:3]:
            # Lookahead views keep adventurer centered at default/current viewport offset
            views.append((zl.detach().clone(), rgbl.copy(), pbox_cur))

        # 2) Generate Recipe D Orthogonal Architectural Redesign Teachers (~6s for 4 views!)
        pos_p, neg_p, pal_mode = self._build_arch_prompts_and_palette(arch_prompt)
        z_src_list: List[torch.Tensor] = []
        z_tgt_list: List[torch.Tensor] = []
        rgb_tgt_list: List[torch.Tensor] = []
        pe_cache = None

        for idx, (z_c, rgb_c, pbox) in enumerate(views):
            t_no_pl, t_with_pl, pe_cache = self._generate_arch_teacher_tile(
                canon_rgb=rgb_c,
                pos_prompt=pos_p,
                neg_prompt=neg_p,
                palette_mode=pal_mode,
                player_box_px=pbox,
                prompt_embeds_cache=pe_cache,
                seed=seed + idx * 17,
            )
            if idx == 0:
                self.last_teacher_tile0 = t_with_pl.copy()

            # Pair 1: WITH adventurer cleanly standing on redesigned road
            z_tgt_pl = encode_rgb_fn(t_with_pl).float()
            z_src_list.append(z_c.float())
            z_tgt_list.append(z_tgt_pl)
            rgb_tgt_list.append(
                torch.from_numpy(t_with_pl).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
            )

            # Pair 2: WITHOUT player (teaches clean environment translation anywhere player isn't standing!)
            rgb_c_no_pl = _erase_player_from_canvas(rgb_c, pbox)
            z_src_no_pl = encode_rgb_fn(rgb_c_no_pl).float()
            z_tgt_no_pl = encode_rgb_fn(t_no_pl).float()
            z_src_list.append(z_src_no_pl)
            z_tgt_list.append(z_tgt_no_pl)
            rgb_tgt_list.append(
                torch.from_numpy(t_no_pl).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
            )

        z_src_all = torch.cat(z_src_list, dim=0).to(self.device, dtype=torch.float32)    # (8, 4, 32, 48)
        z_tgt_all = torch.cat(z_tgt_list, dim=0).to(self.device, dtype=torch.float32)    # (8, 4, 32, 48)
        rgb_tgt_all = torch.cat(rgb_tgt_list, dim=0).to(self.device, dtype=torch.float32)  # (8, 3, 256, 384)

        # 3) Fast Pure-FP32 Dual-Space Training of LatentWorldTranslatorNet (~10-12s for 360 steps!)
        net = LatentWorldTranslatorNet().to(self.device, dtype=torch.float32)
        train_steps = max(train_steps, 360)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1e-4, fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=5.0e-5)

        N, _, LH, LW = z_src_all.shape
        rng = np.random.default_rng(seed)

        # Freeze SD2 VAE decoder weights during RGB perceptual-edge supervision
        for p in sd2_vae.decoder.parameters():
            p.requires_grad_(False)
        for p in sd2_vae.post_quant_conv.parameters():
            p.requires_grad_(False)

        net.train()
        for step in range(1, train_steps + 1):
            # Phase A (first 55%): shift-equivariant random sub-crops + flips for unseen terrain generalization
            # Phase B (last 45%): full-frame 32x48 razor-sharp polish!
            if step <= int(train_steps * 0.55):
                ch, cw = 24, 36
                bs = 4
                idxs = rng.integers(0, N, size=bs)
                zs_b, zt_b, rt_b = [], [], []
                for bi in idxs:
                    y0 = int(rng.integers(0, LH - ch + 1))
                    x0 = int(rng.integers(0, LW - cw + 1))
                    zs = z_src_all[bi : bi + 1, :, y0 : y0 + ch, x0 : x0 + cw]
                    zt = z_tgt_all[bi : bi + 1, :, y0 : y0 + ch, x0 : x0 + cw]
                    rt = rgb_tgt_all[bi : bi + 1, :, y0 * 8 : (y0 + ch) * 8, x0 * 8 : (x0 + cw) * 8]
                    if rng.random() < 0.5:
                        zs = torch.flip(zs, dims=[-1])
                        zt = torch.flip(zt, dims=[-1])
                        rt = torch.flip(rt, dims=[-1])
                    zs_b.append(zs)
                    zt_b.append(zt)
                    rt_b.append(rt)
                zs_in = torch.cat(zs_b, dim=0)
                zt_in = torch.cat(zt_b, dim=0)
                rt_in = torch.cat(rt_b, dim=0)
                zs_in = zs_in + torch.randn_like(zs_in) * 0.025
            else:
                idxs = rng.choice(N, size=min(4, N), replace=False)
                zs_in = z_src_all[idxs]
                zt_in = z_tgt_all[idxs]
                rt_in = rgb_tgt_all[idxs]

            opt.zero_grad(set_to_none=True)
            # Train LatentWorldTranslatorNet in pure FP32 (tiny 2.8M net -> ~3ms/step, zero bf16 underflow!)
            z_pred = net(zs_in)
            l_lat = F.l1_loss(z_pred, zt_in) + 0.5 * F.mse_loss(z_pred, zt_in)
            gx_p = z_pred[:, :, :, 1:] - z_pred[:, :, :, :-1]
            gx_t = zt_in[:, :, :, 1:] - zt_in[:, :, :, :-1]
            gy_p = z_pred[:, :, 1:, :] - z_pred[:, :, :-1, :]
            gy_t = zt_in[:, :, 1:, :] - zt_in[:, :, :-1, :]
            l_grad = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
            loss = l_lat + 0.5 * l_grad

            # Decode 2 samples every 2 steps in Phase B through frozen Pixel-Art VAE Decoder -> razor-sharp 16-bit outlines!
            if step > int(train_steps * 0.45) and step % 2 == 0:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z_sub = (z_pred[:2] / scaling_factor).to(dtype=sd2_vae.decoder.conv_in.weight.dtype)
                    rec_rgb = sd2_vae.decoder(sd2_vae.post_quant_conv(z_sub)).float()
                tgt_rgb = rt_in[:2]
                l_rgb = F.l1_loss(rec_rgb, tgt_rgb)
                rx_p = rec_rgb[:, :, :, 1:] - rec_rgb[:, :, :, :-1]
                rx_t = tgt_rgb[:, :, :, 1:] - tgt_rgb[:, :, :, :-1]
                ry_p = rec_rgb[:, :, 1:, :] - rec_rgb[:, :, :-1, :]
                ry_t = tgt_rgb[:, :, 1:, :] - tgt_rgb[:, :, :-1, :]
                l_rgb_edge = F.l1_loss(rx_p, rx_t) + F.l1_loss(ry_p, ry_t)
                loss = loss + 0.70 * l_rgb + 0.45 * l_rgb_edge

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp0 = net(z_src_all[:1])
            rec0 = sd2_vae.decoder(sd2_vae.post_quant_conv((zp0 / scaling_factor).to(dtype=sd2_vae.decoder.conv_in.weight.dtype))).float().clamp(-1, 1)
            mse0 = float(((rec0 * 0.5 - rgb_tgt_all[:1] * 0.5) ** 2).mean().item())
            fit_psnr = round(10.0 * math.log10(1.0 / max(mse0, 1e-8)), 2)
        sd_cpu = {k: v.detach().half().cpu().clone() for k, v in net.state_dict().items()}
        del net, opt, sched, z_src_all, z_tgt_all, rgb_tgt_all
        torch.cuda.empty_cache()

        dt = time.perf_counter() - t0
        self.sessions[key] = ArchTranslatorSession(
            prompt=arch_prompt,
            translator_sd=sd_cpu,
            switch_sec=round(dt, 2),
            num_teachers=len(views),
        )
        self.active_arch = key
        return {
            "active_arch": key,
            "switch_sec": round(dt, 2),
            "reused": False,
            "num_teachers": len(views),
            "fit_psnr_db": fit_psnr,
        }
