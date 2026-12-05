from unittest.mock import Mock

import pytest
import torch

from src.world_engine import WorldEditEngine
from src.world_model import ConditioningEmbedder, EditableWorldModel


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@torch.no_grad()
def test_fast_sample_reuses_bit_exact_conditioning(device):
    # Exercise the real token builder without loading UNet weights.
    model = EditableWorldModel.__new__(EditableWorldModel)
    torch.nn.Module.__init__(model)
    model.use_worldmem_attn = False
    model.cond_embedder = ConditioningEmbedder(hidden_dim=32).to(device)
    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.device = torch.device(device)
    engine.dtype = torch.float16 if device == "cuda" else torch.float32
    engine.world_model = model.to(dtype=engine.dtype).eval()
    engine._active_theme_emb = torch.zeros(1, 1024, device=device, dtype=engine.dtype)
    engine.use_worldmem_attn = engine.use_strategy_c = False
    engine._unet_graph = None
    engine._gen = torch.Generator(device=device)
    engine.latent_h = engine.latent_w = 2
    engine.memory_mode = "hard_repaint"
    z = torch.zeros(1, 4, 2, 2, device=device, dtype=engine.dtype)
    engine._run_unet_step = Mock(return_value=z)
    build = model.build_conditioning_tokens
    model.build_conditioning_tokens = Mock(wraps=build)
    inputs = z.repeat(1, 3, 1, 1), z, z[:, :1]

    for action, shift, flag in [(4, 5, 0), (4, 5, 1), (4, 2, 1), (6, 2, 1)]:
        indices = [torch.tensor([v], device=device) for v in (action, 0, shift, flag)]
        expected = build(*indices, theme_clip_emb=engine._active_theme_emb)
        calls = model.build_conditioning_tokens.call_count
        for _ in range(2):
            engine._fast_sample(*inputs, action, shift, flag, steps=3)
            actual = engine._run_unet_step.call_args.args[2]
            assert torch.equal(actual, expected)
        assert model.build_conditioning_tokens.call_count == calls + 1

    calls = model.build_conditioning_tokens.call_count
    engine._active_theme_emb = engine._active_theme_emb.clone()
    engine._fast_sample(*inputs, action, shift, flag, steps=1)
    engine._fast_sample(*inputs, action, shift, flag, steps=1, theme_clip_emb=engine._active_theme_emb)
    assert model.build_conditioning_tokens.call_count == calls + 2


def test_style_cache_separates_settings_and_reuses_matching_decoder():
    from types import SimpleNamespace

    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.hist = [torch.zeros(1)]
    engine._z_trans_prev = None
    engine.active_arch = "original"
    engine.memory = Mock()
    engine._decode_active = engine._decode_canonical = Mock(return_value=None)
    engine._composite_original_fallback_pin = Mock(return_value=engine.hist[0])
    engine._activate_active_style_decoder = engine._ensure_shared_sdxl = Mock()
    restyler = engine.restyler = SimpleNamespace(sessions={}, active_style=None)

    def build(style_prompt, **kwargs):
        restyler.sessions[style_prompt] = object()
        return {"switch_sec": 1, "reused": False}

    restyler.activate_style = Mock(side_effect=build)
    keys = []
    for arch, strength, seed, reused in [
        ("original", .66, 42, False), ("original", .74, 42, False),
        ("original", .74, 11, False), ("edo_sakura", .66, 42, False),
        ("original", .66, 42, True),
    ]:
        engine.active_arch = arch
        result = engine.set_global_style("Watercolor", seed, strength)
        assert result["reused"] is reused and result["active_style"] == "watercolor"
        keys.append(restyler.active_style)
    assert len(set(keys[:4])) == 4 and keys[0] == keys[-1]
    assert restyler.activate_style.call_count == 4
