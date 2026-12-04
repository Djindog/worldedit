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
