"""SD2 rectified-flow pixel translator with aligned structural inputs."""
import json
import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel

from src.paths import pretrained_snapshot


class TranslatorControlEmbedder(nn.Module):
    def __init__(self, hidden_dim=1024):
        super().__init__()
        self.action_emb = nn.Embedding(6, hidden_dim)
        self.has_prev_emb = nn.Embedding(2, hidden_dim)
        self.noise_emb = nn.Embedding(10, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.scale = nn.Parameter(torch.full((1,), 0.05))

    def forward(self, action, has_prev, prev_noise_bucket):
        tokens = torch.stack((self.action_emb(action), self.has_prev_emb(has_prev),
                              self.noise_emb(prev_noise_bucket)), dim=1)
        return self.norm(tokens) * self.scale


class OpenVocabPixelTranslator(nn.Module):
    def __init__(self, sd2_snapshot=None, load_pretrained=True):
        super().__init__()
        snapshot = sd2_snapshot or pretrained_snapshot("sd2")
        if load_pretrained:
            self.unet = UNet2DConditionModel.from_pretrained(snapshot, subfolder="unet")
        else:
            config = UNet2DConditionModel.load_config(snapshot, subfolder="unet")
            self.unet = UNet2DConditionModel.from_config(config)
        old = self.unet.conv_in
        if old.in_channels != 4:
            raise ValueError("Expected a clean four-channel SD2 UNet")
        conv = nn.Conv2d(12, old.out_channels, old.kernel_size, old.stride, old.padding,
                         bias=old.bias is not None, device=old.weight.device, dtype=old.weight.dtype)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, :4].copy_(old.weight)
            if old.bias is not None:
                conv.bias.copy_(old.bias)
        self.unet.conv_in = conv
        self.unet.register_to_config(in_channels=12)
        self.ctrl_embedder = TranslatorControlEmbedder()

    def forward(self, noisy_z, t_float, z_canon, z_prev, clip_77, action, has_prev, prev_noise_bucket):
        x_in = torch.cat((noisy_z, z_canon, z_prev), dim=1)
        ctrl = self.ctrl_embedder(action, has_prev, prev_noise_bucket)
        context = torch.cat((clip_77.to(ctrl.dtype), ctrl), dim=1)
        return self.unet(x_in, t_float * 999.0, encoder_hidden_states=context).sample

    def parameter_groups(self, base_lr=1e-4, kv_lr_mult=0.1, weight_decay=1e-2):
        main, kv = [], []
        for name, param in self.named_parameters():
            if param.requires_grad:
                language = "attn2" in name and (".to_k." in name or ".to_v." in name)
                (kv if language else main).append(param)
        assert main and kv
        return [dict(params=params, lr=lr, weight_decay=weight_decay)
                for params, lr in ((main, base_lr), (kv, base_lr * kv_lr_mult))]

    def _sampling_constants(self, z, num_steps):
        cache = getattr(self, "_const_cache", None)
        if cache is None:
            self._const_cache = cache = {}
        # Timesteps follow torch.full's default float precision, even for fp16 latents.
        time_dtype = torch.get_default_dtype()
        key = (z.device, z.dtype, time_dtype)
        if key not in cache:
            cache[key] = (dict(enumerate(torch.arange(6, device=z.device).unbind())), {})
        indices, schedules = cache[key]
        if num_steps not in schedules:
            values = [1 - i / num_steps for i in range(num_steps)]
            times = torch.tensor(values, device=z.device, dtype=time_dtype) * 999.0
            schedules[num_steps] = times.unbind()
        return indices, schedules[num_steps]

    @torch.no_grad()
    def sample_step(self, z_canon, z_prev, clip_77, empty_clip_77=None, action=5,
                    has_prev=0, num_steps=2, cfg_scale=1.0, generator=None, unet_step=None, *,
                    z_pinned: Optional[torch.Tensor] = None, m_pinned: Optional[torch.Tensor] = None):
        if num_steps < 1 or cfg_scale < 1 or (cfg_scale > 1 and empty_clip_77 is None):
            raise ValueError("Expected positive steps, CFG >= 1 and an empty prompt for guidance")
        b = len(z_canon)
        device = z_canon.device
        z = torch.randn(z_canon.shape, dtype=z_canon.dtype, device=device, generator=generator)
        m_core = None
        if z_pinned is not None and m_pinned is not None and float(m_pinned.max().item()) > 0.5:
            eps = z
            z_pinned = torch.broadcast_to(z_pinned.to(z), z.shape)
            m_core = torch.broadcast_to(m_pinned.to(z), z[:, :1].shape).clamp(0.0, 1.0)
            m_soft = F.avg_pool2d(m_core.float(), 3, stride=1, padding=1).to(z.dtype)
            w_final = torch.maximum(m_core * 0.92, m_soft)
        indices, times = self._sampling_constants(z, num_steps) if hasattr(self, "unet") else ({}, None)
        act, prev = [
            (indices[v] if isinstance(v, int) and v in indices else
             torch.as_tensor(v, device=device, dtype=torch.long)).expand(b)
            for v in (action, has_prev)
        ]
        clip_77 = clip_77.expand(b, -1, -1)
        guided = cfg_scale > 1
        if guided:
            clip_77 = torch.cat((empty_clip_77.expand_as(clip_77), clip_77))
            z_canon, z_prev, act, prev = [torch.cat((v, v)) for v in (z_canon, z_prev, act, prev)]
        bucket = indices[0].expand_as(act) if indices else torch.zeros_like(act)
        ctrl = self.ctrl_embedder(act, prev, bucket)
        context = torch.cat((clip_77.to(ctrl.dtype), ctrl), dim=1)
        for i in range(num_steps):
            t = (times[i].expand_as(act) if times is not None else
                 torch.full(act.shape, 1 - i / num_steps, device=device) * 999.0)
            inputs = torch.cat((torch.cat((z, z)) if guided else z, z_canon, z_prev), dim=1)
            if unet_step is None:
                v = self.unet(inputs, t, encoder_hidden_states=context).sample
            else:
                v = unet_step(inputs, t, context)
            if guided:
                empty, cond = v.chunk(2)
                v = empty + cfg_scale * (cond - empty)
            z = z - v / num_steps
            if m_core is not None:
                if i < num_steps - 1:
                    t_next = max(0.0, 1.0 - (i + 1) / num_steps)
                    z_pin_t = (1.0 - t_next) * z_pinned + t_next * eps
                    z = z * (1.0 - m_core) + z_pin_t * m_core
                else:
                    z = z * (1.0 - w_final) + z_pinned * w_final
        return z

    def save_checkpoint(self, path, extra=None):
        path = Path(path)
        extra = {} if extra is None else extra
        json.dumps(extra, allow_nan=False)  # Restrict metadata to plain values.
        payload = {"extra": extra}
        for name in ("unet", "ctrl_embedder"):
            payload[name] = {k: v.to(device="cpu", dtype=torch.float16)
                             for k, v in getattr(self, name).state_dict().items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        # A single training writer reuses this name after an interrupted save.
        staged = path.with_suffix(path.suffix + ".partial")
        try:
            torch.save(payload, staged)
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

    def load_checkpoint(self, path, map_location="cpu"):
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if set(payload) != {"unet", "ctrl_embedder", "extra"}:
            raise ValueError("Unexpected checkpoint format")
        for name in ("unet", "ctrl_embedder"):
            if any(v.dtype != torch.float16 for v in payload[name].values()):
                raise ValueError(f"Expected fp16 {name} weights")
            getattr(self, name).load_state_dict(payload[name])
        return payload["extra"]
