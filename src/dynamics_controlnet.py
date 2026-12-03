"""Option 1: 100% Frozen SD2 UNet Prior + Information-Bottleneck Dynamics ControlNet.

Architectural Principle:
- Base Stable Diffusion 2 UNet, OpenCLIP text encoder, and VAE remain 100% FROZEN to preserve
  SD2's full open-vocabulary generative text prior.
- Only a `ControlNetModel` (initialized from SD2 UNet weights) is trained on a strict 3-channel
  color-free Structural Information Bottleneck:
    Ch 0: Soft structural Sobel edge magnitude (building silhouettes, paths, trees — zero pixel grid)
    Ch 1: Coarse macro luminance layout (open roads vs dense foliage/buildings — zero fine texture)
    Ch 2: Mid-scale structural contrast (clean doorway/rooftop separation — zero color leakage)
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from src.paths import pretrained_snapshot


def extract_structure_bottleneck(rgb_u8: np.ndarray) -> torch.Tensor:
    """Convert an RGB viewport frame (256x384x3 uint8) into a 3-ch color-stripped structural tensor (3, 256, 384) in [0, 1]."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Ch 0: Soft structural edges (suppress high-freq 2x pixel-art grid before Sobel)
    g_soft = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_soft, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_soft, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ch0 = np.clip(mag * 2.5, 0.0, 1.0)

    # Ch 1: Coarse macro luminance layout
    ch1 = cv2.GaussianBlur(gray, (21, 21), 6.0)

    # Ch 2: Mid-scale structural contrast
    g_mid = cv2.GaussianBlur(gray, (7, 7), 1.5)
    ch2 = 0.5 + 0.5 * np.tanh(4.0 * (g_mid - ch1))

    out = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    return torch.from_numpy(np.clip(out, 0.0, 1.0))


class FrozenSD2ControlWorld(nn.Module):
    """Frozen SD2 Open-Vocabulary Generator + Trainable Dynamics/Structure ControlNet."""

    def __init__(self, sd2_snapshot: Optional[str] = None, torch_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        if sd2_snapshot is None:
            sd2_snapshot = pretrained_snapshot("sd2")
        self.sd2_snapshot = sd2_snapshot

        self.tokenizer = CLIPTokenizer.from_pretrained(sd2_snapshot, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            sd2_snapshot, subfolder="text_encoder", torch_dtype=torch_dtype
        ).eval()
        self.vae = AutoencoderKL.from_pretrained(sd2_snapshot, subfolder="vae", torch_dtype=torch_dtype).eval()
        self.unet = UNet2DConditionModel.from_pretrained(sd2_snapshot, subfolder="unet", torch_dtype=torch_dtype).eval()
        self.scheduler = DDPMScheduler.from_pretrained(sd2_snapshot, subfolder="scheduler")
        self.scaling_factor = float(self.vae.config.scaling_factor)

        # Strictly freeze ALL pretrained SD2 prior parameters!
        for mod in (self.text_encoder, self.vae, self.unet):
            for p in mod.parameters():
                p.requires_grad_(False)

        # Trainable ControlNet initialized from frozen UNet
        self.controlnet = ControlNetModel.from_unet(self.unet)

    @torch.no_grad()
    def encode_prompt(self, prompt: str, device: torch.device, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        inp = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        return self.text_encoder(inp.input_ids)[0].to(dtype=dtype)

    def load_controlnet(self, ckpt_path: str, map_location: str = "cpu") -> None:
        if os.path.exists(ckpt_path):
            sd = torch.load(ckpt_path, map_location=map_location, weights_only=False)
            self.controlnet.load_state_dict(sd)
