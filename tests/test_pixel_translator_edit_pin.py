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


def test_arch_pins_prefer_native_cells_and_reset_with_the_bank():
    from src.spatial_memory import SpatialMemoryBank

    bank = SpatialMemoryBank(canvas_h=64, canvas_w=64, device="cpu", dtype=torch.float32)
    z = torch.full((4, 32, 48), 3.)
    mask = torch.zeros(32, 48)
    mask[1, 2:4] = 1
    rec = bank.write_arch_edit("edo", z, mask, "shop", "pumpkin")
    assert bank.edits == [rec]
    assert (rec.y0, rec.x0, rec.y1, rec.x1) == (bank.cam_y+1, bank.cam_x+2, bank.cam_y+2, bank.cam_x+4)
    for key in ("original", "winter", "edo"):
        pins, visible = bank.query_display_pinned(key)
        torch.testing.assert_close(visible[0, 0], mask)
        torch.testing.assert_close(pins[0], z * mask)

    overlap = torch.zeros_like(mask)
    overlap[1, 3] = 1
    bank.write_arch_edit("winter", (z+1).unsqueeze(0), overlap, "shop", "fortress")
    assert torch.all(bank.query_display_pinned("edo")[0][..., 1, 3] == 3)
    assert torch.all(bank.query_display_pinned("original")[0][..., 1, 3] == 4)
    assert not bank.canvas.any() and not bank.pinned.any()
    assert not bank.valid.any() and not bank.memory_units

    bank.reset()
    assert not bank.arch_edit_canvas and not bank.arch_edit_pinned
    assert not bank.fallback_edit_canvas.any() and not bank.fallback_edit_pinned.any()


def test_canonical_display_pins_transfer_and_exclude_exact_player_box():
    from src.spatial_memory import SpatialMemoryBank

    bank = SpatialMemoryBank(canvas_h=64, canvas_w=64, device="cpu", dtype=torch.float32)
    z = torch.ones(1, 4, 32, 48)
    mask = torch.ones(32, 48)
    bank.write_edit(z, mask, "shop", "pumpkin")
    y0, x0, y1, x1 = bank._player_box_in_viewport(pad=0)
    expected = mask.clone()
    expected[y0:y1, x0:x1] = 0
    for key in ("original", "edo"):
        pins, visible = bank.query_display_pinned(key)
        torch.testing.assert_close(visible[0, 0], expected)
        torch.testing.assert_close(pins, z * expected)
        assert bank.query_display_pinned(key, mask_player=False)[1].all()

    bank.write_arch_edit("winter", 2*z, mask, "shop", "fortress")
    assert torch.equal(bank.query_display_pinned("original", False)[0], z)
    assert torch.equal(bank.query_display_pinned("edo", False)[0], 2*z)


def test_arch_only_pin_composites_original_display_without_mutating_history(monkeypatch):
    from types import SimpleNamespace
    from src.spatial_memory import SpatialMemoryBank
    from src.world_engine import WorldEditEngine

    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.memory = bank = SpatialMemoryBank(canvas_h=96, canvas_w=96, device="cpu", dtype=torch.float32)
    engine.use_strategy_c = engine.use_memory = True
    engine.use_worldmem_attn = False
    engine.stage1_mode = "ncc_no_odom"
    engine.step_count = 0
    engine.restyler = SimpleNamespace(active_style=None)
    engine._seq_cache = {}
    canon = torch.zeros(1, 4, 32, 48)
    engine.hist = [canon]
    engine._decode_canonical = engine._decode_active = lambda z: z.clone()
    engine._advance_canonical = lambda action: (canon, False, None, None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    mask = torch.zeros(32, 48)
    mask[2:5, 2:5] = 1
    bank.write_arch_edit("winter", torch.ones_like(canon), mask, "shop", "pumpkin")
    switched = engine.set_world_architecture("original")
    stepped = engine.step(3, return_canon=True)
    for result in (switched, stepped):
        assert torch.all(result["frame"][..., 3, 3] == 1)
        torch.testing.assert_close(result["frame"][..., 2, 2], torch.full((1, 4), .92))
        assert not result["canon_frame"].any()
    assert not canon.any() and not bank.canvas.any() and not bank.pinned.any()


def test_original_edit_keeps_other_theme_cells_visible_and_owns_its_overlap():
    from types import SimpleNamespace
    from src.spatial_memory import SpatialMemoryBank
    from src.world_engine import WorldEditEngine, _commit_surface_edit

    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.memory = bank = SpatialMemoryBank(canvas_h=96, canvas_w=96, device="cpu", dtype=torch.float32)
    engine.use_strategy_c = engine.use_memory = True
    engine.active_arch = "original"
    engine.restyler = SimpleNamespace(active_style=None)
    engine._z_trans_prev = None
    engine._decode_active = engine._decode_canonical = lambda z: z.clone()
    engine._activate_pixelart_decoder = lambda: None
    raw = torch.ones(1, 4, 32, 48)
    engine.hist = [raw]
    theme = torch.zeros(32, 48)
    theme[2:9, 2:9] = 1
    y0, x0, y1, x1 = bank._player_box_in_viewport(pad=0)
    theme[y0-1:y1+1, x0-1:x1+1] = 1
    bank.write_arch_edit("edo", 4*raw, theme, "car", "car")
    local = torch.zeros_like(theme)
    local[6:11, 6:11] = 1
    merged = raw + local
    result = _commit_surface_edit(engine, False, merged, local, merged, "crate",
                                  SimpleNamespace(target_desc="crate", source_query="road"), 42)
    for display in (result["frame"], engine.set_global_style("pixel art")["frame"]):
        assert (display[..., 4, 4] == 4).all()
        assert torch.equal(display[..., local.bool()], merged[..., local.bool()])
        assert torch.equal(display[..., y0:y1, x0:x1], raw[..., y0:y1, x0:x1])
        assert torch.equal(display[..., theme == 0], merged[..., theme == 0])
    assert torch.equal(engine.hist[0], raw + local)
    assert torch.equal(result["canon_frame"], merged)
    engine.use_memory = False
    assert engine._composite_original_fallback_pin(merged) is merged


def test_region_commit_uses_translated_surface_once_and_preserves_canonical_history():
    from src.region_edit import capture_region_view, finish_region_edit
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.spatial_memory import SpatialMemoryBank
    from src.world_engine import WorldEditEngine

    engine = WorldEditEngine.__new__(WorldEditEngine)
    engine.use_strategy_c = True
    engine.active_arch = "edo"
    engine.dtype = torch.float32
    engine.device = torch.device("cpu")
    engine.restyler = SimpleNamespace(active_style=None)
    engine.memory = SpatialMemoryBank(canvas_h=64, canvas_w=64, device="cpu", dtype=engine.dtype)
    engine._ensure_shared_sdxl = lambda: None
    engine._encode_rgb = engine._decode_canonical = engine._decode_active = lambda z: z.clone()
    canonical = torch.ones(1, 4, 32, 48)
    translated = 2 * canonical
    engine.use_memory = True
    engine._trans_gen = torch.Generator(device=engine.device)
    harmonized = 4 * canonical
    engine._translate = Mock(return_value=harmonized)
    engine.hist = [canonical]
    engine._z_trans_prev = translated
    mask = torch.zeros(32, 48)
    mask[2:5, 2:5] = 1
    engine.step_count = 0
    view = capture_region_view(engine)
    assert torch.equal(view.rgb, translated)
    edited = 3 * canonical
    parsed = SimpleNamespace(source_query="shop", target_desc="pumpkin")
    result = finish_region_edit(engine, view, (edited, mask, edited, parsed, {}), "pumpkin", 42)
    engine._translate.assert_called_once()
    assert engine._translate.call_args.args[0] is canonical
    pins = engine._translate.call_args.kwargs
    assert torch.equal(pins["m_pinned"].squeeze(), mask)
    assert torch.all(pins["z_pinned"][..., mask.bool()] == 3)
    assert engine._trans_gen.initial_seed() == 42
    assert engine._z_trans_prev is harmonized and torch.equal(result["frame"], harmonized)
    assert torch.equal(result["edited_arch_rgb"], edited)
    assert engine.hist[0] is canonical and torch.equal(result["canon_frame"], torch.ones_like(canonical))
    assert not engine.memory.canvas.any() and not engine.memory.pinned.any()
