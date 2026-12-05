"""CPU tests for native-grid decoding, checkpoint dispatch and phase selection."""
import warnings

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.native_pixel_decoder import (
    NATIVE_128_FORMAT, NativePixelGridHead, decode_pixelart, decode_pixelart_native_128,
    decode_sd2_native_128_features, is_native_128_checkpoint, load_pixelart_decoder,
    trainable_native_128_params,
)
from src.pixel_art_metrics import compute_frame_metrics
from src.world_engine import WorldEditEngine


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TinyResnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 1)

    def forward(self, h, temb):
        assert temb is None
        return h + self.conv(h)


class TinyUpBlock(nn.Module):
    def __init__(self, upsample):
        super().__init__()
        self.resnets = nn.ModuleList([TinyResnet(), TinyResnet()])
        self.upsamplers = nn.ModuleList([nn.ConvTranspose2d(4, 4, 2, stride=2)] if upsample else [])

    def forward(self, h):
        for resnet in self.resnets:
            h = resnet(h, None)
        for upsample in self.upsamplers:
            h = upsample(h)
        return h


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 4, 1)
        self.mid_block = nn.Conv2d(4, 4, 1)
        self.up_blocks = nn.ModuleList([TinyUpBlock(i < 3) for i in range(4)])
        self.conv_norm_out = nn.Sequential(nn.Conv2d(4, 128, 1), nn.GroupNorm(8, 128))
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(128, 3, 1)

    def forward(self, h):
        h = self.mid_block(self.conv_in(h))
        for block in self.up_blocks:
            h = block(h)
        return self.conv_out(self.conv_act(self.conv_norm_out(h)))


class TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = TinyDecoder()
        self.post_quant_conv = nn.Conv2d(4, 4, 1)


@torch.no_grad()
def test_head_initialization_and_grid_purity():
    head = NativePixelGridHead()
    assert head.out_proj.weight.count_nonzero() == 0
    torch.testing.assert_close(head.out_proj.bias, torch.tensor([0., 0., 0., 0., -1.7]))
    feat = torch.randn(2, 128, 8, 13)
    rgb = torch.rand(2, 3, 8, 13, generator=torch.Generator().manual_seed(9)) * 2 - 1
    native = head(feat, rgb)
    assert native.shape == rgb.shape
    assert (native - rgb).abs().mean() < 0.025
    expanded = head.forward_with_2x(feat, rgb)
    assert expanded.shape == (2, 3, 16, 26)
    assert torch.equal(expanded, native.repeat_interleave(2, -2).repeat_interleave(2, -1))
    frame = ((expanded[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    metrics = compute_frame_metrics(frame)
    assert metrics["grid_purity_norm"] == 1.0 and metrics["intra_block_mae"] == 0.0


def test_bilateral_snap_reduces_ripple_and_preserves_sharp_edge():
    head = NativePixelGridHead()
    with torch.no_grad():
        head.out_proj.bias[3:] = torch.tensor([-20., 20.])  # Narrowest color kernel, fully open gate.
    rgb = torch.full((1, 3, 9, 16), -0.8)
    rgb[..., 8:] = 0.8
    rgb[..., 2:4] += 0.02
    rgb.requires_grad_()
    out = head(torch.zeros(1, 128, 9, 16), rgb)
    assert out[..., :7].var() < rgb[..., :7].var() * 0.65
    torch.testing.assert_close(out[..., 7:9], rgb[..., 7:9], rtol=0, atol=1e-6)
    out.square().mean().backward()
    assert rgb.grad.isfinite().all() and rgb.grad.abs().sum() > 0
    assert head.out_proj.weight.grad.isfinite().all()


@torch.no_grad()
def test_native_features_skip_only_third_upsampler():
    vae = TinyVAE()
    visited = []
    modules = [(name, m) for name, m in vae.decoder.named_modules() if isinstance(m, (TinyResnet, nn.ConvTranspose2d))]
    hooks = [m.register_forward_hook(lambda *_, name=name: visited.append(name)) for name, m in modules]
    try:
        feat, rgb = decode_sd2_native_128_features(vae, torch.randn(1, 4, 32, 48))
    finally:
        for hook in hooks:
            hook.remove()
    assert feat.shape == (1, 128, 128, 192) and rgb.shape == (1, 3, 128, 192)
    assert visited == [name for name, _ in modules if name != "up_blocks.2.upsamplers.0"]


@torch.no_grad()
def test_load_and_dispatch_legacy_and_native_checkpoints(tmp_path):
    source, vae = TinyVAE(), TinyVAE()
    head = NativePixelGridHead()
    head.out_proj.bias[:3] += 0.5
    z = torch.randn(2, 4, 3, 5)
    parts = {k: getattr(source, k).state_dict() for k in ("decoder", "post_quant_conv")}
    legacy = tmp_path / "legacy.pt"
    torch.save(parts, legacy)
    native = tmp_path / "native.pt"
    weights = dict(parts, format=NATIVE_128_FORMAT, native_grid_head=head.state_dict())
    torch.save(weights, native)
    assert is_native_128_checkpoint(weights)
    for other in (None, parts, {"format": NATIVE_128_FORMAT}, dict(weights, format="other")):
        assert not is_native_128_checkpoint(other)

    loaded = load_pixelart_decoder(vae, native, device="cpu", dtype=torch.float64)
    assert loaded is vae._native_pixel_head and not loaded.training
    assert all(p.dtype == torch.float64 and not p.requires_grad for p in loaded.parameters())
    loaded.float()
    expected = F.interpolate(decode_pixelart_native_128(source, z, head), scale_factor=2, mode="nearest")
    assert expected.shape == (2, 3, 24, 40) and torch.equal(decode_pixelart(vae, z), expected)
    override = NativePixelGridHead()
    assert torch.equal(decode_pixelart(vae, z, override),
                       override.forward_with_2x(*decode_sd2_native_128_features(source, z)))
    assert not torch.equal(decode_pixelart(vae, z, override), expected)

    assert load_pixelart_decoder(vae, legacy) is None and vae._native_pixel_head is None
    assert torch.equal(decode_pixelart(vae, z), source.decoder(source.post_quant_conv(z)))


def test_frozen_native_decoder_propagates_channels_last_latent_gradient():
    vae = TinyVAE().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    head = NativePixelGridHead().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    z = torch.randn(1, 4, 3, 5).contiguous(memory_format=torch.channels_last).requires_grad_(True)

    decode_pixelart(vae, z, native_head=head).square().mean().backward()

    assert z.grad is not None
    assert z.grad.isfinite().all() and z.grad.count_nonzero() > 0


@torch.no_grad()
def test_native_decoder_survives_inplace_style_swap(monkeypatch):
    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.device = torch.device("cpu")
    engine.vae = vae = TinyVAE()
    engine._pixelart_native_head = NativePixelGridHead().eval().requires_grad_(False)
    engine._loaded_decoder_tag = None
    engine._pixelart_dec_sd = {k: v.clone() for k, v in vae.decoder.state_dict().items()}
    engine._pixelart_pq_sd = {k: v.clone() for k, v in vae.post_quant_conv.state_dict().items()}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    alternate = TinyVAE()
    pointers = {k: p.data_ptr() for k, p in vae.decoder.named_parameters()}
    assert "up_blocks.2.upsamplers.0.weight" in pointers

    z = torch.randn(1, 4, 32, 48)
    pixelart = engine.decode_pixelart_tensor(z)
    assert pixelart.shape == (1, 3, 256, 384)
    assert torch.equal(pixelart, F.interpolate(pixelart[..., ::2, ::2], scale_factor=2, mode="nearest"))

    engine._swap_vae_decoder_inplace(alternate.decoder.state_dict(), alternate.post_quant_conv.state_dict(), tag="hd")
    standard = vae.decoder(vae.post_quant_conv(z))
    assert standard.shape == pixelart.shape
    torch.testing.assert_close(standard, alternate.decoder(alternate.post_quant_conv(z)))
    assert not torch.equal(standard, F.interpolate(standard[..., ::2, ::2], scale_factor=2, mode="nearest"))

    engine._activate_pixelart_decoder()
    assert {k: p.data_ptr() for k, p in vae.decoder.named_parameters()} == pointers
    torch.testing.assert_close(vae.decoder.state_dict(), engine._pixelart_dec_sd)
    torch.testing.assert_close(engine.decode_pixelart_tensor(z), pixelart)


def test_phase_parameters_and_modes():
    vae, head = TinyVAE(), NativePixelGridHead()
    tail = ("decoder.up_blocks.3.", "decoder.conv_norm_out.", "decoder.conv_out.")
    full = tail + ("post_quant_conv.", "decoder.conv_in.", "decoder.mid_block.",
                   "decoder.up_blocks.0.", "decoder.up_blocks.1.", "decoder.up_blocks.2.resnets.")
    for warmup, prefixes in [(True, tail), (False, full), (True, tail)]:
        params = trainable_native_128_params(vae, head, warmup_only=warmup)
        expected = [p for name, p in vae.named_parameters() if name.startswith(prefixes)]
        expected.extend(head.parameters())
        assert len(params) == len(expected) and set(params) == set(expected)
        assert params == trainable_native_128_params(vae, head, warmup_only=warmup)
        assert {p for p in vae.parameters() if p.requires_grad} == set(expected) - set(head.parameters())
        assert head.training and all(p.requires_grad for p in head.parameters())
        for name, module in vae.named_modules():
            if list(module.parameters(recurse=False)):
                assert module.training == (name + ".").startswith(prefixes)
        assert all(not p.requires_grad for p in vae.decoder.up_blocks[2].upsamplers.parameters())


@torch.no_grad()
def test_native_head_traces_without_tensor_dependent_control_flow():
    head = NativePixelGridHead().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("error", torch.jit.TracerWarning)
        traced = torch.jit.trace(head, (torch.randn(1, 128, 7, 9), torch.randn(1, 3, 7, 9)))
    feat, rgb = torch.randn(2, 128, 5, 11), torch.randn(2, 3, 5, 11)
    torch.testing.assert_close(traced(feat, rgb), head(feat, rgb))
