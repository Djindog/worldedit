import torch
import pytest

from src.pixel_translator import OpenVocabPixelTranslator


class StubTranslator:
    sample_step = OpenVocabPixelTranslator.sample_step

    def ctrl_embedder(self, action, prev, bucket):
        return torch.zeros(len(action), 3, 8)


def sample(**kwargs):
    z = torch.zeros(2, 4, 9, 9)
    clip = torch.zeros(1, 77, 8)
    return StubTranslator().sample_step(
        z, z, clip, clip, generator=torch.Generator().manual_seed(91),
        unet_step=lambda x, t, ctx: torch.ones_like(x[:, :4]), **kwargs)


@pytest.mark.parametrize("cfg_scale", [1., 1.8])
def test_no_visible_pin_is_bit_identical(cfg_scale):
    legacy = sample(cfg_scale=cfg_scale)
    assert torch.equal(legacy, sample(cfg_scale=cfg_scale, z_pinned=None, m_pinned=None))
    assert torch.equal(legacy, sample(cfg_scale=cfg_scale, z_pinned=torch.ones(1),
                                      m_pinned=torch.zeros(2, 1, 9, 9)))


def test_core_uses_original_noise_and_boundary_feathers():
    eps = torch.randn((2, 4, 9, 9), generator=torch.Generator().manual_seed(91))
    pin = torch.full((1, 4, 9, 9), 3., dtype=torch.float64)
    mask = torch.zeros(1, 1, 9, 9)
    mask[..., 2:7, 2:7] = 1
    actual = sample(num_steps=2, cfg_scale=1.8, z_pinned=pin, m_pinned=mask)
    assert (actual[..., 3:6, 3:6] == 3).all()
    # Last Euler update starts from the half-noise, half-data pinned trajectory.
    edge = .5 * eps[..., 2, 4] + 1.5 - .5
    torch.testing.assert_close(actual[..., 2, 4], .08 * edge + .92 * 3)
    baseline = sample()
    torch.testing.assert_close(actual[..., 1, 4], (2/3) * baseline[..., 1, 4] + 1.)
    torch.testing.assert_close(actual[..., 1, 1], (8/9) * baseline[..., 1, 1] + 1/3)
    assert torch.equal(actual[..., 0, :], baseline[..., 0, :])


def test_viewport_pins_follow_memory_toggle_pose_and_exclude_sprite():
    from src.spatial_memory import SpatialMemoryBank
    from src.world_engine import WorldEditEngine

    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.memory = bank = SpatialMemoryBank(canvas_h=128, canvas_w=96, device="cpu",
                                              dtype=torch.float32)
    engine.translator = StubTranslator()
    engine.active_arch = "chinese_imperial"
    engine.device = torch.device("cpu")
    engine._active_seq = engine._empty_seq = torch.zeros(1, 77, 8)
    engine._trans_gen = torch.Generator()
    engine._trans_unet_step = lambda x, t, ctx: torch.zeros_like(x[:, :4])
    engine.use_memory = True
    z = torch.full((1, 4, 32, 48), 3.)
    mask = torch.zeros(32, 48)
    mask[8:20, 18:30] = 1
    bank.write_edit(z, mask, "pumpkin", "shop")

    def render():
        pin, visible = engine._visible_edit_pins()
        engine._trans_gen.manual_seed(42)
        return engine._translate(z, z_pinned=pin, m_pinned=visible)

    edited = render()
    engine.use_memory = False
    baseline = render()
    y0, x0, y1, x1 = bank._player_box_in_viewport(pad=0)
    assert torch.equal(edited[..., y0:y1, x0:x1], baseline[..., y0:y1, x0:x1])
    assert not torch.equal(edited, baseline)
    engine.use_memory = True
    bank.advance_pose(0, -32, 0, -32)
    assert torch.equal(render(), baseline)
    bank.advance_pose(0, 32, 0, 32)
    assert torch.equal(render(), edited)
