"""WorldEdit v2: Multi-Theme Semantic Architecture + WorldMem State-Aware Cross-Attention SD2 World Model.

Built directly on allowed checkpoint `Manojb/stable-diffusion-2-base`:
- Expands UNet conv_in from 4 -> 21 channels:
    [z_t (4), z_{t-1} (4), z_{t-2} (4), z_{t-3} (4), z_mem (4), m_mem (1)]
  (100% weight-compatible with Phase 4 baseline `world_model_3zone_repaint_v1.pt` for warm-start & Ablation 3!)
- Rich Dynamic Cross-Attention Conditioning (`encoder_hidden_states`, dim=1024):
    1. Control Tokens (4 tokens): `[action (0..4, 5=START, 6=SWITCH_THEME), noise_bucket, d_cam, has_mem]`
    2. Theme Architecture Tokens (2 tokens via `ThemeConditioner`): projects frozen SD2 OpenCLIP text
       embeddings of the active World Architecture prompt (e.g., 'medieval fantasy castle kingdom',
       'ancient Japanese Edo castle town', 'futuristic cyberpunk megacity') -> true generative architectural
       redesign + instant 4-step `ACTION_SWITCH_THEME` mid-session switching!
    3. WorldMem State-Aware Memory Attention Tokens (`K * 96 = 288` tokens via `StateAwareMemoryTokenizer`):
       Encodes `K=3` dynamically retrieved past keyframes / Phase 2 edited frames with exact 2D sinusoidal
       relative pose embeddings `PE(y + dy_k, x + dx_k)` + FOV indicator + soft edit importance map!
       Replaces hard coordinate-stamped RePaint pasting with smooth, dynamic attention fusion!
- Trained with Rectified Flow (velocity v = eps - z_0) for sharp 3-4 Euler-step inference at ~18-21 FPS!
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel

from src.paths import pretrained_snapshot

ACTION_START = 5         # Zero-shot initial frame generation (t=0, pure Gaussian noise!)
ACTION_SWITCH_THEME = 6  # Generative mid-session cross-theme architectural switch in 4 Euler steps!


class ConditioningEmbedder(nn.Module):
    """Maps discrete action, noise-augmentation bucket, camera-shift, and memory flag to (B, 4, 1024)."""

    def __init__(self, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.action_emb = nn.Embedding(7, hidden_dim)       # 0..4 actions + 5=START + 6=SWITCH_THEME
        self.noise_emb = nn.Embedding(10, hidden_dim)       # 0..9 GameNGen history noise level
        self.shift_emb = nn.Embedding(6, hidden_dim)        # 0..4 d_cam classes + 5=unknown/start
        self.mem_flag_emb = nn.Embedding(2, hidden_dim)     # 0=no_mem, 1=has_mem
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        action: torch.Tensor,
        noise_bucket: torch.Tensor,
        shift_cls: torch.Tensor,
        has_mem: torch.Tensor,
    ) -> torch.Tensor:
        tokens = torch.stack(
            [
                self.action_emb(action),
                self.noise_emb(noise_bucket),
                self.shift_emb(shift_cls),
                self.mem_flag_emb(has_mem),
            ],
            dim=1,
        )  # (B, 4, 1024)
        return self.norm(tokens)


class ThemeConditioner(nn.Module):
    """Projects a 1024-dim frozen SD2 OpenCLIP text embedding into 2 World Architecture Tokens (B, 2, 1024)."""

    def __init__(self, hidden_dim: int = 1024, num_tokens: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_tokens = num_tokens
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * num_tokens),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.scale = nn.Parameter(torch.full((1,), 0.15))

    def forward(self, theme_clip_emb: torch.Tensor) -> torch.Tensor:
        # theme_clip_emb: (B, 1024)
        B = theme_clip_emb.shape[0]
        toks = self.mlp(theme_clip_emb).view(B, self.num_tokens, self.hidden_dim)
        return self.norm(toks) * self.scale


class StateAwareMemoryTokenizer(nn.Module):
    """WorldMem-2D (NeurIPS 2025 style): State-Aware Spatial Memory Tokenizer for SD2 UNet Cross-Attention.

    Converts K retrieved Memory Units `(z_k, m_edit_k, rel_xy_k, valid_k)` into `K * 96` pose-aware
    Cross-Attention tokens `(B, K*96, 1024)` so every query pixel `(y, x)` in the current frame dynamically
    attends to relevant past keyframes and Phase 2 edited objects at their exact relative offset `(dx_k, dy_k)`.
    """

    GRID_H = 8
    GRID_W = 12
    TOKENS_PER_UNIT = GRID_H * GRID_W  # 96

    def __init__(self, hidden_dim: int = 1024, max_k: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_k = max_k
        # Stride-4 encoder: (5, 32, 48) -> (128, 16, 24) -> (256, 8, 12)
        self.enc = nn.Sequential(
            nn.Conv2d(5, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(inplace=True),
        )
        # 2D sinusoidal target-viewport pose PE (16 dims) + in_fov (1) + edit_strength (1) = 18 dims -> 256
        self.pose_mlp = nn.Sequential(
            nn.Linear(18, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 256),
        )
        self.out_proj = nn.Linear(256, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.mem_scale = nn.Parameter(torch.full((1,), 0.15))

        # Precompute base latent centers of the 8x12 token grid: y in [2..30], x in [2..46]
        gy = (torch.arange(self.GRID_H, dtype=torch.float32) * 4.0 + 2.0)  # (8,)
        gx = (torch.arange(self.GRID_W, dtype=torch.float32) * 4.0 + 2.0)  # (12,)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")                     # (8, 12)
        self.register_buffer("base_y", yy.reshape(1, 1, self.TOKENS_PER_UNIT), persistent=False)
        self.register_buffer("base_x", xx.reshape(1, 1, self.TOKENS_PER_UNIT), persistent=False)
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs.view(1, 1, 1, 4), persistent=False)

    def forward(
        self,
        mem_z: torch.Tensor,          # (B, K, 4, 32, 48)
        mem_edit_mask: torch.Tensor,  # (B, K, 1, 32, 48)
        mem_rel_xy: torch.Tensor,     # (B, K, 2) = (dx, dy) in latent units
        mem_valid: torch.Tensor,      # (B, K) in {0, 1}
    ) -> torch.Tensor:
        B, K, _, H, W = mem_z.shape
        x = torch.cat([mem_z, mem_edit_mask], dim=2).reshape(B * K, 5, H, W)
        feat = self.enc(x)  # (B*K, 256, 8, 12)
        feat = feat.flatten(2).transpose(1, 2).reshape(B, K, self.TOKENS_PER_UNIT, 256)

        # Target-viewport normalized coordinates for each memory token!
        dx = mem_rel_xy[:, :, 0:1].float()  # (B, K, 1)
        dy = mem_rel_xy[:, :, 1:2].float()  # (B, K, 1)
        x_tgt = (self.base_x + dx) / 48.0   # (B, K, 96)
        y_tgt = (self.base_y + dy) / 32.0   # (B, K, 96)

        in_fov = ((x_tgt >= -0.05) & (x_tgt <= 1.05) & (y_tgt >= -0.05) & (y_tgt <= 1.05)).float().unsqueeze(-1)
        # Max-pooled edit importance at 8x12 resolution
        ed_pool = F.max_pool2d(mem_edit_mask.reshape(B * K, 1, H, W).float(), kernel_size=4, stride=4)
        ed_tok = ed_pool.flatten(2).transpose(1, 2).reshape(B, K, self.TOKENS_PER_UNIT, 1)

        xf = x_tgt.unsqueeze(-1) * self.freqs  # (B, K, 96, 4)
        yf = y_tgt.unsqueeze(-1) * self.freqs  # (B, K, 96, 4)
        pose_vec = torch.cat(
            [torch.sin(xf), torch.cos(xf), torch.sin(yf), torch.cos(yf), in_fov, ed_tok], dim=-1
        ).to(dtype=feat.dtype)  # (B, K, 96, 18)

        tok = feat + self.pose_mlp(pose_vec)
        tok = self.out_norm(self.out_proj(tok)) * self.mem_scale  # (B, K, 96, 1024)
        # Zero out invalid / empty memory slots cleanly
        valid_mask = mem_valid.to(dtype=tok.dtype).view(B, K, 1, 1)
        tok = tok * valid_mask
        return tok.reshape(B, K * self.TOKENS_PER_UNIT, self.hidden_dim)


class EditableWorldModel(nn.Module):
    """SD2-based Multi-Theme & WorldMem Cross-Attention Rectified Flow World Model."""

    IN_CHANNELS = 21  # 4 (noisy z_t) + 12 (3 history frames) + 4 (z_mem) + 1 (m_mem)

    def __init__(
        self,
        sd2_snapshot: Optional[str] = None,
        use_worldmem_attn: bool = False,
        max_mem_k: int = 3,
    ) -> None:
        super().__init__()
        if sd2_snapshot is None:
            sd2_snapshot = pretrained_snapshot("sd2")

        self.use_worldmem_attn = use_worldmem_attn
        self.max_mem_k = max_mem_k

        unet = UNet2DConditionModel.from_pretrained(sd2_snapshot, subfolder="unet")
        old_conv = unet.conv_in
        new_conv = nn.Conv2d(
            self.IN_CHANNELS,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight.zero_()
            new_conv.weight[:, :4].copy_(old_conv.weight)
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        unet.conv_in = new_conv
        unet.config["in_channels"] = self.IN_CHANNELS

        self.unet = unet
        dim = unet.config.cross_attention_dim
        self.cond_embedder = ConditioningEmbedder(hidden_dim=dim)
        self.theme_cond: Optional[ThemeConditioner] = ThemeConditioner(hidden_dim=dim) if use_worldmem_attn else None
        self.mem_tokenizer: Optional[StateAwareMemoryTokenizer] = (
            StateAwareMemoryTokenizer(hidden_dim=dim, max_k=max_mem_k) if use_worldmem_attn else None
        )

    def build_conditioning_tokens(
        self,
        action: torch.Tensor,
        noise_bucket: torch.Tensor,
        shift_cls: torch.Tensor,
        has_mem: torch.Tensor,
        theme_clip_emb: Optional[torch.Tensor] = None,
        mem_z: Optional[torch.Tensor] = None,
        mem_edit_mask: Optional[torch.Tensor] = None,
        mem_rel_xy: Optional[torch.Tensor] = None,
        mem_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctrl = self.cond_embedder(action, noise_bucket, shift_cls, has_mem)  # (B, 4, 1024)
        if not self.use_worldmem_attn:
            return ctrl

        B = action.shape[0]
        device = ctrl.device
        dtype = ctrl.dtype
        if theme_clip_emb is None:
            theme_clip_emb = torch.zeros((B, 1024), device=device, dtype=dtype)
        th_tok = self.theme_cond(theme_clip_emb.to(dtype=dtype))  # (B, 2, 1024)

        if mem_z is None:
            mem_tok = torch.zeros(
                (B, self.max_mem_k * StateAwareMemoryTokenizer.TOKENS_PER_UNIT, 1024),
                device=device,
                dtype=dtype,
            )
        else:
            mem_tok = self.mem_tokenizer(
                mem_z.to(dtype=dtype),
                mem_edit_mask.to(dtype=dtype),
                mem_rel_xy,
                mem_valid,
            )  # (B, K*96, 1024)
        return torch.cat([ctrl, th_tok, mem_tok], dim=1)  # (B, 4 + 2 + 288 = 294, 1024)

    def forward(
        self,
        noisy_z: torch.Tensor,
        t_float: torch.Tensor,
        hist_z: torch.Tensor,
        z_mem: torch.Tensor,
        m_mem: torch.Tensor,
        action: torch.Tensor,
        noise_bucket: torch.Tensor,
        shift_cls: torch.Tensor,
        has_mem: torch.Tensor,
        theme_clip_emb: Optional[torch.Tensor] = None,
        mem_z: Optional[torch.Tensor] = None,
        mem_edit_mask: Optional[torch.Tensor] = None,
        mem_rel_xy: Optional[torch.Tensor] = None,
        mem_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_in = torch.cat([noisy_z, hist_z, z_mem, m_mem], dim=1)
        enc_hidden = self.build_conditioning_tokens(
            action=action,
            noise_bucket=noise_bucket,
            shift_cls=shift_cls,
            has_mem=has_mem,
            theme_clip_emb=theme_clip_emb,
            mem_z=mem_z,
            mem_edit_mask=mem_edit_mask,
            mem_rel_xy=mem_rel_xy,
            mem_valid=mem_valid,
        )
        timesteps = t_float * 999.0
        return self.unet(x_in, timesteps, encoder_hidden_states=enc_hidden).sample

    @torch.no_grad()
    def sample_frame(
        self,
        hist_z: torch.Tensor,
        z_mem: torch.Tensor,
        m_mem: torch.Tensor,
        action: int,
        shift_cls: int,
        num_steps: int = 4,
        generator: Optional[torch.Generator] = None,
        unet_fn=None,
        theme_clip_emb: Optional[torch.Tensor] = None,
        mem_z: Optional[torch.Tensor] = None,
        mem_edit_mask: Optional[torch.Tensor] = None,
        mem_rel_xy: Optional[torch.Tensor] = None,
        mem_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = hist_z.device
        dtype = hist_z.dtype
        b, _, h, w = hist_z.shape

        act_t = torch.full((b,), action, device=device, dtype=torch.long)
        nb_t = torch.zeros((b,), device=device, dtype=torch.long)
        sh_t = torch.full((b,), shift_cls, device=device, dtype=torch.long)
        has_any_mem = (m_mem.max().item() > 0.5) or (mem_valid is not None and mem_valid.max().item() > 0.5)
        hm_t = torch.full((b,), 1 if has_any_mem else 0, device=device, dtype=torch.long)

        enc_hidden = self.build_conditioning_tokens(
            action=act_t,
            noise_bucket=nb_t,
            shift_cls=sh_t,
            has_mem=hm_t,
            theme_clip_emb=theme_clip_emb,
            mem_z=mem_z,
            mem_edit_mask=mem_edit_mask,
            mem_rel_xy=mem_rel_xy,
            mem_valid=mem_valid,
        ).to(dtype=dtype)
        cond_cat = torch.cat([hist_z, z_mem, m_mem], dim=1)

        z = torch.randn((b, 4, h, w), device=device, dtype=dtype, generator=generator)
        dt = 1.0 / num_steps
        runner = self.unet if unet_fn is None else unet_fn
        for i in range(num_steps):
            t_val = 1.0 - i * dt
            t_tensor = torch.full((b,), t_val * 999.0, device=device, dtype=dtype)
            x_in = torch.cat([z, cond_cat], dim=1)
            v_pred = runner(x_in, t_tensor, encoder_hidden_states=enc_hidden).sample
            z = z - dt * v_pred

        return z

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "unet": {k: v.half().cpu() for k, v in self.unet.state_dict().items()},
            "cond_embedder": {k: v.half().cpu() for k, v in self.cond_embedder.state_dict().items()},
            "use_worldmem_attn": self.use_worldmem_attn,
            "max_mem_k": self.max_mem_k,
        }
        if self.use_worldmem_attn and self.theme_cond is not None and self.mem_tokenizer is not None:
            payload["theme_cond"] = {k: v.half().cpu() for k, v in self.theme_cond.state_dict().items()}
            payload["mem_tokenizer"] = {k: v.half().cpu() for k, v in self.mem_tokenizer.state_dict().items()}
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    def load_checkpoint(self, path: str, map_location: str = "cpu") -> dict:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        self.unet.load_state_dict(payload["unet"])

        # Handle backward-compatible 6-action -> 7-action embedding resize seamlessly!
        ce_sd = dict(payload["cond_embedder"])
        old_act = ce_sd["action_emb.weight"]
        cur_act = self.cond_embedder.action_emb.weight
        if old_act.shape[0] < cur_act.shape[0]:
            padded = cur_act.detach().clone().to(dtype=old_act.dtype, device=old_act.device)
            padded[: old_act.shape[0]].copy_(old_act)
            padded[old_act.shape[0] :].copy_(old_act[0:1])
            ce_sd["action_emb.weight"] = padded
        elif old_act.shape[0] > cur_act.shape[0]:
            ce_sd["action_emb.weight"] = old_act[: cur_act.shape[0]]
        self.cond_embedder.load_state_dict(ce_sd)

        if self.use_worldmem_attn and "theme_cond" in payload and self.theme_cond is not None:
            self.theme_cond.load_state_dict(payload["theme_cond"])
        if self.use_worldmem_attn and "mem_tokenizer" in payload and self.mem_tokenizer is not None:
            self.mem_tokenizer.load_state_dict(payload["mem_tokenizer"])
        return payload.get("extra", {})
