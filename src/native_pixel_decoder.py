"""Direct SD2 decoding on the native pixel grid, with exact nearest-neighbor display scaling."""
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


NATIVE_128_FORMAT = "native_128_grid_v1"


class _ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class NativePixelGridHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(131, 64, 3, padding=1), nn.SiLU())
        self.res1 = _ResBlock(64)
        self.res2 = _ResBlock(64)
        self.out_proj = nn.Conv2d(64, 5, 3, padding=1)
        nn.init.zeros_(self.out_proj.weight)
        with torch.no_grad():
            self.out_proj.bias.copy_(torch.tensor([0., 0., 0., 0., -1.7]))

    def forward(self, feat_nat, rgb_nat) -> torch.Tensor:
        proj = self.out_proj(self.res2(self.res1(self.stem(torch.cat([feat_nat, rgb_nat], dim=1)))))
        delta_rgb = proj[:, :3]
        sigma = 0.04 + 0.36 * torch.sigmoid(proj[:, 3:4])
        gate = torch.sigmoid(proj[:, 4:5])
        c = rgb_nat + delta_rgb
        h, w = c.shape[-2:]
        inv_two_sigma2 = 1.0 / (2.0 * sigma.float().square().clamp_min(1e-8))
        for _ in range(2):
            c_f = c.float()
            padded = F.pad(c_f, (1, 1, 1, 1), mode="replicate")
            acc_num = torch.zeros_like(c_f)
            acc_den = torch.zeros_like(inv_two_sigma2)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    w_s = 1.0 if dy == dx == 0 else (0.65 if abs(dy) + abs(dx) == 1 else 0.35)
                    nb = padded[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                    dist2 = (nb - c_f).square().mean(dim=1, keepdim=True)
                    weight = w_s * torch.exp(-dist2 * inv_two_sigma2)
                    acc_num = acc_num + weight * nb
                    acc_den = acc_den + weight
            c_snap = (acc_num / acc_den.clamp_min(1e-6)).to(c.dtype)
            c = c + gate * (c_snap - c)
        return c

    def forward_with_2x(self, feat_nat, rgb_nat) -> torch.Tensor:
        return F.interpolate(self(feat_nat, rgb_nat), scale_factor=2, mode="nearest")


def is_native_128_checkpoint(state: dict) -> bool:
    return bool(isinstance(state, dict) and state.get("format") == NATIVE_128_FORMAT
                and "native_grid_head" in state)


def decode_sd2_native_128_features(vae, z_unscaled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Skip the last spatial upsample to preserve four native pixels per latent pixel on each axis."""
    dec = vae.decoder
    h = vae.post_quant_conv(z_unscaled)
    h = dec.conv_in(h)
    h = dec.mid_block(h)
    h = dec.up_blocks[0](h)
    h = dec.up_blocks[1](h)
    for resnet in dec.up_blocks[2].resnets:
        h = resnet(h, None)
    h = dec.up_blocks[3](h)
    h = dec.conv_norm_out(h)
    feat = dec.conv_act(h)
    return feat, dec.conv_out(feat)


def decode_pixelart_native_128(vae, z_unscaled, native_head) -> torch.Tensor:
    return native_head(*decode_sd2_native_128_features(vae, z_unscaled))


def decode_pixelart(vae, z_unscaled, native_head=None) -> torch.Tensor:
    head = native_head if native_head is not None else getattr(vae, "_native_pixel_head", None)
    if head is not None:
        return F.interpolate(decode_pixelart_native_128(vae, z_unscaled, head), scale_factor=2, mode="nearest")
    return vae.decoder(vae.post_quant_conv(z_unscaled))


def load_pixelart_decoder(vae, ckpt_path, *, device=None, dtype=None) -> Optional[NativePixelGridHead]:
    weights = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    vae.decoder.load_state_dict(weights["decoder"])
    vae.post_quant_conv.load_state_dict(weights["post_quant_conv"])
    head = None
    if is_native_128_checkpoint(weights):
        head = NativePixelGridHead()
        head.load_state_dict(weights["native_grid_head"])
        head.to(device=device, dtype=dtype).eval().requires_grad_(False)
    vae._native_pixel_head = head
    return head


def trainable_native_128_params(vae, native_head, *, warmup_only=False) -> list[nn.Parameter]:
    dec = vae.decoder
    dec.eval().requires_grad_(False)
    vae.post_quant_conv.eval().requires_grad_(False)
    modules = [] if warmup_only else [
        vae.post_quant_conv, dec.conv_in, dec.mid_block, dec.up_blocks[0], dec.up_blocks[1],
        dec.up_blocks[2].resnets,
    ]
    modules.extend([dec.up_blocks[3], dec.conv_norm_out, dec.conv_out, native_head])
    for module in modules:
        module.train().requires_grad_(True)
    return list(dict.fromkeys(p for module in modules for p in module.parameters()))
