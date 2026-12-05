"""CPU tests for region geometry, latent refinement, commit routing and UI requests."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import src.region_edit as region
from src.world_engine import WorldEditEngine
from ui import server


@pytest.fixture
def engine():
    """Use the real engine entry points with deterministic stand-ins for model inference."""
    e = WorldEditEngine.__new__(WorldEditEngine)
    e.dtype, e.device = torch.float32, torch.device("cpu")
    e.hist = [torch.ones(1, 4, 8, 12)]
    e._z_trans_prev = None
    e.use_strategy_c = True
    e.active_arch = "original"
    e.restyler = SimpleNamespace(active_style="original::ink")
    e.memory = Mock()
    e.memory._player_box_in_viewport.return_value = (3, 4, 5, 6)
    e.memory.write_edit.return_value.edit_id = 9
    e.memory.write_arch_edit.return_value.edit_id = 10
    e._ensure_shared_sdxl = Mock()
    e._decode_canonical = Mock(side_effect=lambda z: np.full((64, 96, 3), int(z.flatten()[0]), np.uint8))
    e._decode_active = Mock(return_value=np.full((128, 192, 3), 99, np.uint8))
    e._encode_rgb = Mock(return_value=torch.full_like(e.hist[0], 11))
    e._trans_gen = torch.Generator()
    e._visible_edit_pins = Mock(return_value=(torch.ones(1), torch.ones(1)))
    e._translate = Mock(return_value=torch.full_like(e.hist[0], 5))
    e.editor = Mock()
    e.editor._sdxl_blended_inpaint_candidates.side_effect = (
        lambda context_rgb, num_candidates, **kw: [np.full_like(context_rgb, 200) for _ in range(num_candidates)]
    )
    e.editor._select_best_candidate.side_effect = lambda c, m, t: (c[0], 0, 1)
    e.editor._harmonize_luminance_to_surround.side_effect = lambda rgb, ctx, mask: rgb
    return e


def test_mix_uses_ordered_pixels_or_linear_color():
    a = np.full((7, 9, 3), (220, 130, 40), np.uint8)
    b = np.full_like(a, (20, 30, 0))
    weights = np.full((7, 9), 0.25, np.float32)
    expected = b.copy()
    expected[::2, ::2] = a[::2, ::2]
    np.testing.assert_array_equal(region._mix(a, b, weights, "dither"), expected)
    np.testing.assert_array_equal(region._mix(a, b, weights, "linear"), np.full_like(a, (70, 55, 10)))


@pytest.mark.parametrize("width,height,expected", [
    (27, 20, "wide"), (26, 20, "square"), (20, 27, "tall"), (20, 26, "square"), (20, 20, "square"),
    (243, 180, "wide"), (180, 243, "tall"),
])
def test_orientation(width, height, expected):
    assert region._orientation(width, height) == expected


def test_rounded_rect_mask_clamps_radius_and_preserves_straight_sides():
    mask = np.empty((12, 30), np.uint8)
    region._rounded_rect_mask(mask, 99)
    assert mask[4:-4].all() and mask[:, 4:-4].all()
    assert mask[0, 0] == 0 and mask[0, 4] == 1
    np.testing.assert_array_equal(mask, mask[::-1])
    np.testing.assert_array_equal(mask, mask[:, ::-1])
    tiny = np.zeros((5, 30), np.uint8)
    region._rounded_rect_mask(tiny, 8)
    assert tiny.all()


@pytest.mark.parametrize("width,height,shape,expected", [
    (56, 32, "auto", "rounded"), (32, 56, "auto", "rounded"), (32, 32, "auto", "ellipse"),
    (56, 32, "rect", "rect"), (76, 32, "auto", "rect"),
])
def test_place_footprint_shape(engine, width, height, shape, expected):
    canon = np.zeros((64, 96, 3), np.uint8)
    box = (3, 2, 3 + width, 2 + height)
    core, bounds, _, _ = region._footprint(engine.editor, canon, box, "place", shape, np.s_[60:64, 90:96])
    selection = core[2:2 + height, 3:3 + width]
    assert bounds == box
    ellipse = np.zeros_like(selection)
    cv2.ellipse(ellipse, (width // 2, height // 2), (width // 2, height // 2), 0, 0, 360, 1, -1)
    if expected == "ellipse":
        np.testing.assert_array_equal(selection, ellipse)
    elif expected == "rounded":
        assert selection.sum() > ellipse.sum() and selection[0, 0] == 0
        r = min(width, height) // 6
        assert selection[:, r:-r].all() and selection[r:-r].all()
    else:
        assert selection.all()


@pytest.mark.parametrize("orient,positive", [("wide", "0-degree horizontal side profile"),
                                             ("tall", "north-to-south")])
def test_oriented_prompts(orient, positive):
    pos, neg, cfg = region._prompts("blue van", True, orient)
    assert "blue van" in pos and positive in pos and cfg == 11.5
    assert "3/4 perspective" in neg and "slanted" in neg
    assert region._prompts("house", False, orient) == region._prompts("house", False)
    assert region._prompts("van", True) == region._prompts("van", True, "square")
    assert "3/4 perspective, slanted, angled" in region._prompts("van", True)[1]


@pytest.mark.parametrize("orient", ["wide", "tall"])
def test_axis_score_prefers_matching_stripes_inside_box(orient):
    y, x = np.indices((64, 64))

    def stripe_score(position):
        rgb = np.repeat((255 * ((position // 4) % 2)).astype(np.uint8)[..., None], 3, axis=2)
        return region._axis_ortho_score(rgb, (8, 8, 56, 56), orient)

    axis, perpendicular = (y, x) if orient == "wide" else (x, y)
    hv_ratio, axis_ratio = stripe_score(axis)
    assert hv_ratio == pytest.approx(2 / 3)
    assert axis_ratio == pytest.approx(4 / 3)
    assert axis_ratio > stripe_score(x + y)[1] > stripe_score(perpendicular)[1]


@pytest.mark.parametrize("count,orient,loader_calls", [(1, "wide", 0), (2, "square", 0), (2, "tall", 1)])
def test_candidate_delegation(engine, count, orient, loader_calls):
    ed = engine.editor
    candidates = [np.zeros((8, 8, 3), np.uint8)] * count
    core = np.ones((8, 8), np.float32)
    assert region._select_candidate(ed, candidates, core, "car", orient)[0] is candidates[0]
    ed._select_best_candidate.assert_called_once_with(candidates, core, "car")
    assert ed._ensure_clipseg_cpu.call_count == loader_calls


def test_mocked_selector_takes_precedence_with_loaded_clip(engine):
    ed = engine.editor
    ed._clipseg_model.clip = nn.Identity()
    candidates = [np.zeros((8, 8, 3), np.uint8)] * 2
    core = np.ones((8, 8), np.float32)
    region._select_candidate(ed, candidates, core, "car", "wide")
    ed._select_best_candidate.assert_called_once_with(candidates, core, "car")


@pytest.mark.parametrize("orient,expected,view", [("wide", 1, "flat side view"), ("tall", 0, "upright view")])
def test_oriented_candidate_ranking(orient, expected, view):
    class Clip(nn.Module):
        def forward(self):
            assert not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(image_embeds=torch.tensor([[2., 0.], [2., 0.]]),
                                   text_embeds=torch.tensor([[1., 0.]] * 2 + [[0., 1.]] * 3))

    clip = Clip()
    proc = Mock(return_value=SimpleNamespace(to=lambda device: {}))
    ed = SimpleNamespace(device="cpu", _ensure_clipseg_cpu=Mock(), _clipseg_model=SimpleNamespace(clip=clip),
                         _clipseg_proc=proc)
    mask = np.zeros((32, 64), np.float32)
    mask[:8, 16:32] = 1
    y, x = np.indices((1024, 1024))
    candidates = [np.repeat((255 * ((axis // 4) % 2)).astype(np.uint8)[..., None], 3, axis=2) for axis in (x, y)]
    chosen, idx, score = region._select_candidate(ed, candidates, mask, "car", orient)
    assert idx == expected and chosen is candidates[idx]
    hv, axis = region._axis_ortho_score(chosen, (232, 0, 536, 280), orient)
    assert score == round(1 + 0.14 * hv + 0.12 * axis, 4)
    assert proc.call_args.kwargs["text"][1].endswith(view)
    np.testing.assert_array_equal(np.asarray(proc.call_args.kwargs["images"][0]), candidates[0][:280, 232:536])


def test_swap_uses_final_mask_orientation(engine):
    mask = np.zeros((64, 96), np.uint8)
    mask[1:52, 6:18] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, "sam")
    result = engine.edit_region("statue", (6, 8, 18, 20), mode="swap", invert_steps=0)
    assert result["orientation"] == "tall"
    assert "north-to-south" in engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs["pos_prompt"]


@pytest.mark.parametrize("requested,tag,area,expected", [
    ("auto", "ground_place", 10, "place"),
    ("auto", "sam", 0, "place"),
    ("auto", "sam", 160, "swap"),       # Exactly 2.5 times an 8x8 box.
    ("auto", "sam", 161, "overlap"),
    ("auto", "box_direct", 10, "overlap"),
    ("place", None, 0, "place"),
    ("swap", "sam", 20, "swap"),
    ("overlap", None, 0, "overlap"),
])
def test_modes_and_footprints(engine, requested, tag, area, expected):
    mk = np.zeros((64, 96), np.uint8)
    mk.flat[:area] = 255
    box = (12, 12, 20, 20)
    engine.editor._sam_segment_indicated_object.return_value = (mk, None, tag)
    result = engine.edit_region("pumpkin", box, mode=requested, shape="rect", ring_px=0,
                                harmonize=False, invert_steps=0)
    assert result["region_mode"] == expected
    assert result["loc_method"] == (tag or "skipped")
    assert result["box_px"] == box
    sam = engine.editor._sam_segment_indicated_object
    assert sam.call_count == int(tag is not None)
    if tag:
        assert sam.call_args.args[2] == box
    rgb = result["canon_frame"]
    assert (rgb[16, 16] == 200).all()
    assert (rgb[12, 12, 0] == 200) == (expected == "place")
    assert (rgb[0, 0, 0] == 200) == (expected == "swap")


@pytest.mark.parametrize("box,message", [
    ((8, 8, 8, 20), "too small"), ((8, 8, 14, 11), "too small"),
    ((-8, 0, -1, 10), "too small"), ((101, 70, 108, 80), "too small"),
    ((32, 24, 48, 40), "overlaps the player sprite"),
])
def test_invalid_boxes_before_generation(engine, box, message):
    with pytest.raises(ValueError, match=message):
        engine.edit_region("tree", box)
    engine._ensure_shared_sdxl.assert_not_called()
    engine.memory.write_edit.assert_not_called()


def test_region_requires_initialized_engine_and_known_mode(engine):
    with pytest.raises(ValueError, match="mode"):
        engine.edit_region("tree", (0, 0, 8, 8), mode="typo")
    engine.hist.clear()
    with pytest.raises(AssertionError, match="reset"):
        engine.edit_region("tree", (0, 0, 8, 8))


@pytest.mark.parametrize("seam", ["dither", "linear"])
def test_player_excluded_from_repaint_and_commit(engine, monkeypatch, seam):
    paint = Mock(side_effect=lambda ed, rgb, *args, **kwargs: np.full_like(rgb, 230))
    monkeypatch.setattr(region, "_band_repaint", paint)
    res = engine.edit_region("crystal", (-5, 0, 120, 70), mode="place", seam=seam,
                             harmonize=True, band_strength=0.2, invert_steps=0)
    assert res["box_px"] == (0, 0, 96, 64) and not res["is_small_prop"]
    assert paint.call_args.kwargs == {"strength": 0.2, "steps": 20}
    assert not paint.call_args.args[2][24:40, 32:48].any()
    assert (res["canon_frame"][24:40, 32:48] == 1).all()
    assert (res["canon_frame"][:, [0, 95]] > 1).all()
    _, mask = engine.memory.write_edit.call_args.args
    assert mask.any() and not mask[3:5, 4:6].any()


def test_tiny_footprint_pins_cells_at_player_edge(engine):
    # Only one column crosses the sprite edge, split across two cells (2/64 in each).
    result = engine.edit_region("flower", (45, 30, 49, 34), mode="place", ring_px=0,
                                harmonize=False, invert_steps=0, shape="rect")
    _, mask = engine.memory.write_edit.call_args.args
    expected = torch.zeros_like(mask)
    expected[3:5, 6] = True
    assert torch.equal(mask, expected)
    assert (result["canon_frame"][30:34, 48] == 200).all()


@pytest.mark.parametrize("strategy,has_surface", [(True, True), (True, False), (False, True)])
def test_commit_uses_selected_surface(engine, strategy, has_surface):
    canonical = engine.hist[0]
    engine.use_strategy_c = strategy
    engine._z_trans_prev = torch.full_like(canonical, 2) if has_surface else None
    translated = strategy and has_surface
    surface = engine._z_trans_prev if translated else canonical
    result = engine.edit_region("replace the tree with a shop", (4, 4, 16, 16), mode="place",
                                seed=85, harmonize=False, invert_steps=0)
    assert engine._decode_canonical.call_args_list[0].args[0] is surface
    assert {"frame", "canon_frame", "edit_id", "source_query", "target_desc", "loc_method", "box_px",
            "is_small_prop", "active_arch", "active_style", "total_sec", "gen_sec", "inv_loss",
            "region_mode"} <= result.keys()
    assert result["source_query"] == "tree" and result["target_desc"] == "shop"
    assert result["frame"] is engine._decode_active.return_value
    assert result["canon_frame"] is engine.current_canon_rgb
    assert result["active_style"] == "ink" and result["inv_loss"] is None
    if translated:
        engine.memory.write_edit.assert_not_called()
        arch, merged, mask = engine.memory.write_arch_edit.call_args.args
        assert arch == engine.active_arch and result["edit_id"] == 10
        assert engine.hist[0] is canonical and torch.all(canonical == 1)
        engine._visible_edit_pins.assert_called_once_with()
        z_pin, m_pin = engine._visible_edit_pins.return_value
        engine._translate.assert_called_once_with(canonical, z_pinned=z_pin, m_pinned=m_pin)
        assert engine._trans_gen.initial_seed() == 85
        assert engine._z_trans_prev is engine._translate.return_value
        engine._decode_active.assert_called_once_with(engine._z_trans_prev)
        assert np.all(result["canon_frame"] == 1)
        assert result["edited_arch_rgb"] is engine._encode_rgb.call_args.args[0]
    else:
        engine.memory.write_arch_edit.assert_not_called()
        engine._translate.assert_not_called()
        merged, mask = engine.memory.write_edit.call_args.args
        assert result["edit_id"] == 9 and "edited_arch_rgb" not in result
        assert engine.hist[0] is merged and result["canon_frame"] is engine._encode_rgb.call_args.args[0]
        engine._decode_active.assert_called_once_with(merged)
    assert torch.all(merged[..., mask] == 11)
    assert torch.equal(merged[..., ~mask], surface[..., ~mask])


@pytest.mark.parametrize("failure", [None, "nonfinite", "exception"])
def test_invert_restores_inplace_decoder_and_only_refines_mask(engine, monkeypatch, failure):
    vae = nn.Module()
    vae.encoder = nn.Conv2d(3, 3, 1)
    vae.post_quant_conv = nn.Conv2d(3, 3, 1, bias=False)
    vae.decoder = nn.Sequential(nn.Conv2d(3, 3, 1, bias=False), nn.Upsample(scale_factor=8))
    engine.vae = vae
    engine._pixelart_native_head = None
    engine.scaling_factor = 1.
    engine.hd_head = nn.Identity()
    engine._dec_graph = graph = Mock()
    engine._loaded_decoder_tag = style = engine.restyler.active_style
    with torch.no_grad():
        for param in vae.parameters():
            param.fill_(0.5)
    original = {k: v.clone() for k, v in vae.state_dict().items()}
    pointers = [p.data_ptr() for p in vae.parameters()]
    engine.restyler.sessions = {style: SimpleNamespace(
        decoder_sd={k: v.clone() for k, v in vae.decoder.state_dict().items()},
        post_quant_sd={k: v.clone() for k, v in vae.post_quant_conv.state_dict().items()}, hd_head_sd=None)}
    engine._pixelart_dec_sd = {k: torch.ones_like(v) for k, v in vae.decoder.state_dict().items()}
    engine._pixelart_pq_sd = {k: torch.ones_like(v) for k, v in vae.post_quant_conv.state_dict().items()}
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    def check_decoder(module, inputs, output):
        assert engine._loaded_decoder_tag is None and all(not p.requires_grad for p in vae.parameters())
        if failure == "exception":
            raise RuntimeError("decoder failed")
        return output * float("nan") if failure == "nonfinite" else output

    vae.decoder.register_forward_hook(check_decoder)
    z0 = torch.full((1, 3, 2, 2), 0.03125)
    mask = torch.tensor([[False, True], [False, False]])
    target = np.full((16, 16, 3), 255, np.uint8)
    with torch.no_grad():
        if failure == "exception":
            with pytest.raises(RuntimeError, match="decoder failed"):
                region._invert(engine, z0, target, mask, steps=2)
        else:
            out, loss = region._invert(engine, z0, target, mask, steps=2)
            if failure == "nonfinite":
                assert out is z0 and loss is None
            else:
                assert np.isfinite(loss) and torch.isfinite(out).all()
                assert torch.equal(out[..., ~mask], z0[..., ~mask])
                assert torch.all(out[..., mask] > z0[..., mask])
    assert engine._loaded_decoder_tag == style and synchronize.call_count == 2
    assert engine._dec_graph is graph and not graph.mock_calls
    assert [p.data_ptr() for p in vae.parameters()] == pointers
    assert all(not p.requires_grad and p.grad is None for p in vae.parameters())
    assert all(torch.equal(v, original[k]) for k, v in vae.state_dict().items())


@pytest.mark.parametrize("options", [{}, {"num_steps": 7, "num_candidates": 3}])
def test_engine_delegation_and_default_object_options(engine, options):
    box = (2, 4, 18, 20)
    engine.edit_region = Mock()
    assert engine.edit_object("shop", 17, box, edit_mode="region", **options) is engine.edit_region.return_value
    engine.edit_region.assert_called_once_with(prompt="shop", box_px=box, seed=17, **options)
    with pytest.raises(ValueError, match="box coordinates are required"):
        engine.edit_object("shop", edit_mode="region")
    engine.editor.edit_object.return_value = dict(
        parsed=SimpleNamespace(source_query="tree", target_desc="shop"), edited_rgb=np.zeros((64, 96, 3), np.uint8),
        mask_lat=torch.ones((8, 12)), loc_method="sam", box_px=box, total_sec=0.5,
    )
    result = engine.edit_object("shop", 17, box, **options)
    call = engine.editor.edit_object.call_args.kwargs
    assert call["override_box_px"] == box and call["seed"] == 17
    assert {k: call[k] for k in ("num_steps", "num_candidates") if k in call} == options
    assert result["loc_method"] == "sam" and "region_mode" not in result


BOX = [1, 2, 9, 12]


@pytest.mark.parametrize("prompt,box,mode,expected", [
    (" flower ", BOX, "auto", "region"), ("flower", None, "auto", "object"),
    (" HQ: flower ", BOX, "auto", "object"), ("ObJect:flower", BOX, "region", "object"),
    ("ReGiOn: flower", BOX, "object", "region"), ("flower", BOX, "object", "object"),
    ("flower", BOX, "region", "region"),
])
def test_request_routing(prompt, box, mode, expected):
    assert server.resolve_edit_request(prompt, box, mode) == ("flower", tuple(box) if box else None, expected)


@pytest.mark.parametrize("prompt,box,mode", [
    ("flower", None, "region"), ("region: flower", None, "object"), ("flower", BOX, "typo"),
    ("flower", [1, 2], "auto"), ("hq: ", BOX, "auto"),
])
def test_invalid_request(prompt, box, mode):
    with pytest.raises(ValueError):
        server.resolve_edit_request(prompt, box, mode)


def test_endpoint_returns_bad_request_before_and_during_edit(engine, monkeypatch):
    monkeypatch.setattr(server, "engine", engine)
    for req in (server.EditReq(prompt="region: tree"), server.EditReq(prompt="tree", override_box=[1, 2, 2, 3])):
        response = asyncio.run(server.api_edit(req))
        assert response.status_code == 400 and json.loads(response.body)["error"]
    engine._ensure_shared_sdxl.assert_not_called()


def test_band_repaint_restores_vae_dtype_and_references_unmasked_pixels():
    pipe = Mock()
    pipe.vae.dtype = torch.float16
    pipe.vae.config.scaling_factor = 1
    pipe.vae.to.side_effect = lambda dtype: setattr(pipe.vae, "dtype", dtype)

    def encode(pixels):
        assert pixels.shape == (1, 3, 1024, 1024)
        assert pixels.dtype == pipe.vae.dtype == torch.float32
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: pixels[:, :, ::8, ::8]))

    def decode(z):
        assert z.dtype == pipe.vae.dtype == torch.float32
        return SimpleNamespace(sample=z.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3))

    pipe.vae.encode.side_effect = encode
    pipe.vae.decode.side_effect = decode
    pipe.encode_prompt.return_value = [torch.zeros(1, 1)] * 4
    pipe.scheduler.timesteps = torch.arange(19, -1, -1)
    pipe.scheduler.add_noise.side_effect = lambda z, noise, t: z + noise
    pipe.scheduler.scale_model_input.side_effect = lambda z, t: z
    pipe.unet.side_effect = lambda z, t, **kwargs: SimpleNamespace(sample=torch.zeros_like(z))
    pipe.scheduler.step.side_effect = lambda eps, t, z: SimpleNamespace(prev_sample=torch.ones_like(z))
    ed = SimpleNamespace(device="cpu", dtype=torch.float32, _ensure_sdxl_with_lora=lambda: pipe)
    context = np.zeros((16, 16, 3), np.uint8)
    band = np.zeros((16, 16), np.uint8)
    band[6:10, 6:10] = 1
    result = region._band_repaint(ed, context, band, "positive", "negative", 10, 42)
    assert pipe.vae.dtype == torch.float16
    pipe.scheduler.set_timesteps.assert_called_once_with(20, device="cpu")
    assert pipe.unet.call_count == 7
    assert np.all(result[512, 512] == 255) and np.all(result[0, 0] == 0)
    pipe.vae.decode.side_effect = RuntimeError("VAE decode failed")
    with pytest.raises(RuntimeError, match="VAE decode failed"):
        region._band_repaint(ed, context, band, "positive", "negative", 10, 42)
    assert pipe.vae.dtype == torch.float16


def test_region_refines_before_pinning(engine, monkeypatch):
    refined = torch.full_like(engine.hist[0], 12)
    invert = Mock(return_value=(refined, 0.125))
    monkeypatch.setattr(region, "_invert", invert)
    result = engine.edit_region("shop", (0, 4, 20, 24), mode="place", harmonize=False,
                                invert_steps=5, invert_lr=0.007)
    assert invert.call_args.kwargs == {"steps": 5, "lr": 0.007}
    assert engine.memory.write_edit.call_args.args[0] is refined
    assert invert.call_args.args[3] is engine.memory.write_edit.call_args.args[1]
    assert result["inv_loss"] == 0.125


@pytest.mark.parametrize("tag,box,options,mode,candidates,steps", [
    ("ground_place", (0, 4, 80, 20), {}, "place", 3, 13),
    ("ground_place", (0, 4, 20, 24), {}, "place", 1, 16),
    ("ground_place", (0, 4, 16, 44), {"num_steps": 9}, "place", 3, 9),
    ("ground_place", (0, 4, 80, 20), {"num_steps": 19, "num_candidates": 2}, "place", 2, 19),
    ("box_direct", (0, 4, 80, 20), {}, "overlap", 1, 16),
    ("sam", (0, 4, 40, 20), {}, "swap", 1, 16),
    ("sam", (0, 4, 80, 20), {}, "swap", 2, 14),
    ("sam", (0, 4, 80, 20), {"num_steps": 9, "num_candidates": None}, "swap", 2, 9),
    ("sam", (0, 4, 80, 20), {"num_steps": 19, "num_candidates": 3}, "swap", 3, 19),
    ("sam", (0, 4, 80, 20), {"num_candidates": 1}, "swap", 1, 16),
])
def test_region_generation_defaults(engine, monkeypatch, tag, box, options, mode, candidates, steps):
    x0, y0, x1, y1 = box
    mask = np.zeros((64, 96), np.uint8)
    mask[y0:y1, x0:x1] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, tag)
    paint = Mock()
    invert = Mock(side_effect=lambda engine, z, *args, **kwargs: (z, 0.1))
    monkeypatch.setattr(region, "_band_repaint", paint)
    monkeypatch.setattr(region, "_invert", invert)
    result = engine.edit_object("shop", override_box_px=box, edit_mode="region", **options)
    assert result["region_mode"] == mode
    assert result["orientation"] == region._orientation(x1 - x0, y1 - y0)
    assert result["num_candidates"] == candidates
    generation = engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs
    assert (generation["num_candidates"], generation["num_steps"]) == (candidates, steps)
    assert invert.call_args.kwargs["steps"] == 32
    paint.assert_not_called()


def test_endpoint_returns_region_mode_and_routes_clean_prompt(engine, monkeypatch):
    monkeypatch.setattr(server, "engine", engine)
    engine.memory.edits = []
    engine.edit_object = Mock(return_value=dict(
        frame=np.zeros((8, 8, 3), np.uint8), canon_frame=np.zeros((8, 8, 3), np.uint8), edit_id=1,
        source_query="selected_region", target_desc="shop", loc_method="sam", region_mode="swap",
        box_px=BOX, total_sec=1.25, active_style=None,
    ))
    response = asyncio.run(server.api_edit(server.EditReq(prompt="REGION: shop", override_box=BOX)))
    engine.edit_object.assert_called_once_with("shop", 42, tuple(BOX), edit_mode="region")
    assert response.status_code == 200 and json.loads(response.body)["region_mode"] == "swap"
