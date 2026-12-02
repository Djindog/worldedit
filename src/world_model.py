"""Action- & Memory-Conditioned SD2 Rectified Flow World Model (Phases 1 & 2 Unified).

Built directly on allowed checkpoint `Manojb/stable-diffusion-2-base`:
- Expands UNet conv_in from 4 -> 21 channels:
    [z_t (4), z_{t-1} (4), z_{t-2} (4), z_{t-3} (4), z_mem (4), m_mem (1)]
  Channels 0:4 preserve pretrained SD2 weights; channels 4:21 are zero-initialized.
- Cross-attention receives 4 compact learned conditioning tokens (B, 4, 1024):
    [action_token (0..4 + 5=START), noise_aug_bucket (0..9), d_cam_token (0..4), has_mem_token (0..1)]
- Trained with Rectified Flow (velocity v = eps - z_0, x_t = (1-t)*z_0 + t*eps) for sharp
  2-4 Euler-step inference at 30+ FPS on a single A100-20C GPU!
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel

from src.paths import pretrained_snapshot

ACTION_START = 5  # Special token for zero-shot initial frame generation (t=0, zero real frames!)


class ConditioningEmbedder(nn.Module):
    """Maps discrete action, noise-augmentation bucket, camera-shift, and memory flag to (B, 4, 1024)."""

    def __init__(self, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.action_emb = nn.Embedding(6, hidden_dim)       # 0..4 actions + 5=START_FRAME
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


class EditableWorldModel(nn.Module):
    """SD2-based Action- & Spatial-Memory-Conditioned Rectified Flow World Model."""

    IN_CHANNELS = 21  # 4 (noisy z_t) + 12 (3 history frames) + 4 (z_mem) + 1 (m_mem)

    def __init__(self, sd2_snapshot: Optional[str] = None) -> None:
        super().__init__()
        if sd2_snapshot is None:
            snapshot = pretrained_snapshot("sd2")
            sd2_snapshot = snapshot

        unet = UNet2DConditionModel.from_pretrained(sd2_snapshot, subfolder="unet")
        # Expand conv_in from 4 to 21 channels with zero-init for conditioning channels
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
        self.cond_embedder = ConditioningEmbedder(hidden_dim=unet.config.cross_attention_dim)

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
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity v = eps - z_0.

        Args:
            noisy_z: (B, 4, H, W) interpolated latent x_t = (1-t)*z_0 + t*eps
            t_float: (B,) continuous time in [0, 1]
            hist_z:  (B, 12, H, W) concatenated [z_{t-1}, z_{t-2}, z_{t-3}]
            z_mem:   (B, 4, H, W) spatially-aligned memory latent
            m_mem:   (B, 1, H, W) binary memory validity mask
        """
        x_in = torch.cat([noisy_z, hist_z, z_mem, m_mem], dim=1)
        enc_hidden = self.cond_embedder(action, noise_bucket, shift_cls, has_mem)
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
    ) -> torch.Tensor:
        """Sample next latent frame z_0 using fast Euler Rectified Flow integration.

        Supports optional compiled `unet_fn` for 30+ FPS real-time execution.
        """
        device = hist_z.device
        dtype = hist_z.dtype
        b, _, h, w = hist_z.shape

        act_t = torch.full((b,), action, device=device, dtype=torch.long)
        nb_t = torch.zeros((b,), device=device, dtype=torch.long)  # clean inference history (bucket 0)
        sh_t = torch.full((b,), shift_cls, device=device, dtype=torch.long)
        hm_t = torch.full((b,), 1 if (m_mem.max().item() > 0.5) else 0, device=device, dtype=torch.long)

        enc_hidden = self.cond_embedder(act_t, nb_t, sh_t, hm_t).to(dtype=dtype)
        cond_cat = torch.cat([hist_z, z_mem, m_mem], dim=1)

        # Start from pure Gaussian noise at t = 1.0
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
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    def load_checkpoint(self, path: str, map_location: str = "cpu") -> dict:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        self.unet.load_state_dict(payload["unet"])
        self.cond_embedder.load_state_dict(payload["cond_embedder"])
        return payload.get("extra", {})
