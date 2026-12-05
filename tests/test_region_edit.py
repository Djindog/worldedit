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
    e.step_count = 0
    e.use_strategy_c = True
    e.active_arch = "original"
    e.restyler = SimpleNamespace(active_style="original::ink")
    e.memory = Mock()
    e.use_memory = True
    e.memory.arch_edit_pinned = {}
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


@pytest.mark.parametrize("target,mode,width,height,building", [
    ("red car", "place", 80, 36, False), ("red car", "place", 96, 40, False),
    ("red car", "place", 110, 42, False), ("gothic pumpkin house", "place", 108, 78, True),
    ("red car", "swap", 80, 60, False), ("crystal", "swap", 60, 80, True),
    ("crystal", "swap", 79, 60, False), ("crystal", "swap", 80, 59, False),
    ("crystal", "place", 80, 60, False), ("stone HOUSE", "place", 48, 68, True),
    ("stone house", "place", 47, 68, False), ("stone house", "place", 48, 67, False),
])
def test_is_building_edit(target, mode, width, height, building):
    assert region._is_building_edit(target, mode, width, height) == building


@pytest.mark.parametrize("width,height,shape,expected,target", [
    (56, 32, "auto", "rounded", "van"), (32, 56, "auto", "rounded", "tree"),
    (32, 32, "auto", "ellipse", "pumpkin"), (56, 32, "rect", "rect", "van"),
    (76, 32, "auto", "rounded", "car"), (80, 64, "auto", "rect", "stone house"),
])
def test_place_footprint_shape(engine, width, height, shape, expected, target):
    canon = np.zeros((72, 96, 3), np.uint8)
    box = (3, 2, 3 + width, 2 + height)
    core, bounds, _, _ = region._footprint(engine.editor, canon, box, "place", shape, np.s_[60:64, 90:96], target)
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


@pytest.mark.parametrize("orient,positive", [("wide", "pure flat 2d side view profile facing right, perfectly horizontal and level"),
                                             ("tall", "pure flat top-down vertical view facing straight down north-to-south"),
                                             ("square", "flat front-facing orthogonal top-down view")])
def test_oriented_prompts(orient, positive):
    pos, neg, cfg = region._prompts("blue van", True, orient)
    assert "vibrant unmistakable blue van" in pos and positive in pos and cfg == 11.0
    if orient in ("wide", "tall"):
        assert "full object centered with ground margin around it" in pos
        assert "diagonal" not in pos and "3/4" not in pos
        assert "3/4 view, three-quarter view" in neg and "cropped, cut off" in neg
    assert "slanted" in neg
    assert "angled vehicle" not in neg and "plain grey box" in neg and "person, human" in neg
    assert "plain grey box" not in region._prompts("wooden crate", True, orient)[1]
    assert "person, human" not in region._prompts("knight", True, orient)[1]
    assert "person, human" not in region._prompts("knight statue hall", False, orient)[1]
    assert region._prompts("house", False, orient) == region._prompts("house", False)
    assert region._prompts("house", False, orient)[2] == 10.5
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


def test_orientation_fit_measures_foreground_tilt_and_border_clipping():
    ctx = np.full((1024, 1024, 3), 20, np.uint8)
    core = np.zeros(ctx.shape[:2], np.float32)
    core[256:768, 128:896] = 1

    def bar_metrics(angle, center_y=512, orient="wide"):
        candidate = ctx.copy()
        corners = cv2.boxPoints(((512, center_y), (440, 48), angle))
        cv2.fillConvexPoly(candidate, corners.round().astype(np.int32), (220, 220, 220))
        return region._orientation_fit_metrics(candidate, core, orient, ctx)

    axis, asym, tilt, clip = bar_metrics(0)
    assert axis > 1 and asym == pytest.approx(0)
    assert tilt == pytest.approx(0) and clip == 0
    for angle in (-30, 30):
        _, asym, tilt, clip = bar_metrics(angle)
        assert tilt == pytest.approx(30 / 45, abs=0.02) and asym > 0.3
        assert clip == 0
    assert bar_metrics(90, orient="tall")[2] == pytest.approx(0)
    assert bar_metrics(0, center_y=256)[3] > 0.15


@pytest.mark.parametrize("empty", [True, False])
def test_orientation_fit_handles_empty_and_thin_cores(empty):
    y, x = np.indices((128, 128))
    stripes = np.uint8((y // 4 % 2) * 255)
    candidate = cv2.cvtColor(stripes, cv2.COLOR_GRAY2RGB)
    core = np.zeros_like(stripes)
    if not empty:
        core[x == y] = 1  # Erosion removes this diagonal entirely.
    axis, asym, tilt, clip = region._orientation_fit_metrics(candidate, core, "wide")
    assert axis == pytest.approx(4 / 3) and asym == pytest.approx(0)
    assert tilt == 0 and clip == 0


def test_interior_edge_measurements_ignore_surrounding_texture():
    y, x = np.indices((128, 128))
    core = np.ones((128, 128), np.uint8)
    core[(x - 64) ** 2 + (y - 64) ** 2 < 32 ** 2] = 0
    inner = cv2.erode(core, np.ones((9, 9), np.uint8))
    # Diagonal texture covers the surrounding ground and four pixels inside the core.
    stripes = np.where(inner, y // 4, (x + y) // 4) % 2
    candidate = cv2.cvtColor(np.uint8(255 * stripes), cv2.COLOR_GRAY2RGB)
    axis, asym, _, _ = region._orientation_fit_metrics(candidate, core, "wide")
    assert axis == pytest.approx(4 / 3) and asym == pytest.approx(0)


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


@pytest.mark.parametrize("orient,expected,view,target,box_negative", [
    ("wide", 1, "flat side view", "car", True), ("tall", 0, "upright view", "wooden crate", False),
    ("tall", 0, "top-down vertical view", "blue van", True),
])
def test_oriented_candidate_ranking(orient, expected, view, target, box_negative, monkeypatch):
    class Clip(nn.Module):
        def forward(self):
            assert not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(image_embeds=torch.tensor([[2., 0.], [2., 0.]]),
                                   text_embeds=torch.tensor([[1., 0.]] * 2 + [[0., 1.]] * (3 + box_negative)))

    clip = Clip()
    proc = Mock(return_value=SimpleNamespace(to=lambda device: {}))
    ed = SimpleNamespace(device="cpu", _ensure_clipseg_cpu=Mock(), _clipseg_model=SimpleNamespace(clip=clip),
                         _clipseg_proc=proc)
    mask = np.zeros((32, 64), np.float32)
    mask[:8, 16:32] = 1
    y, x = np.indices((1024, 1024))
    candidates = [np.repeat((255 * ((axis // 4) % 2)).astype(np.uint8)[..., None], 3, axis=2) for axis in (x, y)]
    chosen, idx, score = region._select_candidate(ed, candidates, mask, target, orient)
    assert idx == expected and chosen is candidates[idx]
    assert score == round(0.35 + 0.40 + 0.06 * 4 / 3, 4)
    assert ("plain grey rectangular box or blank wall" in proc.call_args.kwargs["text"][2:]) == box_negative
    assert proc.call_args.kwargs["text"][1].endswith(view)
    assert proc.call_args.kwargs["text"][-1] == "angled diagonal 3/4 isometric perspective"
    np.testing.assert_array_equal(np.asarray(proc.call_args.kwargs["images"][0]), candidates[0][:280, 232:536])

    monkeypatch.setattr(region, "_orientation_fit_metrics", Mock(side_effect=[(4., 0.1, 0.1, 0.1), (0., 0., 0., 0.)]))
    _, idx, score = region._select_candidate(ed, candidates, mask, target, orient)
    assert idx == 0 and score == round(0.35 + 0.40 + 0.06 * 1.45 - 0.25 * 0.1 - 0.18 * 0.1 - 0.15 * 0.1, 4)


def test_semantic_gate_and_ranking_prefer_the_unclipped_horizontal_car(monkeypatch):
    # The box has the best view score. Only its semantic score rules it out.
    # The diagonal car has a 0.03 semantic lead over the two horizontal cars.
    class Clip(nn.Module):
        def forward(self):
            sims = torch.tensor([
                [0.05, 0.55, 0.00, 0.00, 0.28, 0.00],
                [0.35, 0.35, 0.04, 0.06, 0.02, 0.08],
                [0.32, 0.32, 0.04, 0.06, 0.02, 0.08],
                [0.32, 0.32, 0.04, 0.06, 0.02, 0.08],
            ])
            # Unit vectors with these cosine similarities to the six text axes.
            remainder = (1 - sims.square().sum(dim=1, keepdim=True)).sqrt()
            return SimpleNamespace(image_embeds=torch.cat((sims, remainder), dim=1), text_embeds=torch.eye(7)[:6])

    ed = SimpleNamespace(device="cpu", _ensure_clipseg_cpu=Mock(), _clipseg_model=SimpleNamespace(clip=Clip()),
                         _clipseg_proc=Mock(return_value=SimpleNamespace(to=lambda device: {})))
    ctx = np.full((64, 64, 3), 25, np.uint8)
    core = np.zeros(ctx.shape[:2], np.float32)
    core[16:48, 8:56] = 1
    background = cv2.resize(ctx, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    box = background.copy()
    box[480:544, 312:712] = 180

    car = background.copy()
    car[480:548, 312:713] = (240, 30, 30)
    car[444:480, 392:633] = (180, 100, 100)
    for x in (384, 640):
        cv2.circle(car, (x, 548), 24, (110, 110, 110), -1)
    rotation = cv2.getRotationMatrix2D((512, 512), 30, 1)
    diagonal = cv2.warpAffine(car, rotation, (1024, 1024), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    clipped = np.roll(car, 240, axis=0)
    clipped[768:] = background[768:]  # Cut the wheels off at the lower border.
    candidates = [box, diagonal, clipped, car]

    measure = Mock(wraps=region._orientation_fit_metrics)
    monkeypatch.setattr(region, "_orientation_fit_metrics", measure)
    chosen, idx, score = region._select_candidate(ed, candidates, core, "red car", "wide", ctx_rgb=ctx)
    assert measure.call_count == 3
    for call, candidate in zip(measure.call_args_list, candidates[1:]):
        assert call.args[0] is candidate
    assert chosen is car and idx == 3
    full_core = cv2.resize(core, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    axis, asym, tilt, clip = measure(car, full_core, "wide", background)
    assert tilt == pytest.approx(0) and clip == 0
    assert measure(box, full_core, "wide", background)[2:] == (0, 0)
    assert measure(clipped, full_core, "wide", background)[3] > 0.1
    expected = 0.35 * (0.32 - 0.65 * 0.04) + 0.40 * (0.32 - 0.70 * 0.08) + 0.06 * min(axis, 1.45) - 0.18 * asym
    assert score == round(expected, 4)


def test_swap_uses_final_mask_orientation(engine, monkeypatch):
    mask = np.zeros((64, 96), np.uint8)
    mask[1:52, 6:18] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, "sam")
    footprint = region._footprint

    def capture_footprint(*args):
        assert args[6:] == ("statue", "tree")
        return footprint(*args)

    monkeypatch.setattr(region, "_footprint", capture_footprint)
    result = engine.edit_region("replace the tree with a statue", (6, 8, 18, 20), mode="swap", invert_steps=0)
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
    ys, xs = np.divmod(np.arange(area), 16)
    mk[16 + ys, 10 + xs] = 255
    if mk[17, 17]:  # Move one pixel to leave a hole while preserving the specified area.
        mk[17, 17] = 0
        mk[15, 16] = 255
    box = (12, 12, 20, 20)
    engine.editor._sam_segment_indicated_object.return_value = (mk, None, tag)
    result = engine.edit_region("replace the building with a pumpkin", box, mode=requested, shape="rect", ring_px=0,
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
    assert (rgb[16, 10, 0] == 200) == (expected == "swap")
    if expected == "swap":
        np.testing.assert_array_equal(rgb[..., 0] == 200, mk != 0)


@pytest.mark.parametrize("texture,mask_box,expected", [
    ("flat", (16, 16, 48, 36), "place"),
    ("striped", (16, 16, 48, 36), "swap"),
    ("striped", (20, 14, 44, 38), "place"),  # Square SAM footprint in a wide selection.
    ("striped", (12, 12, 52, 40), "place"),  # Still wide, but the short side grew by 40%.
    ("sparse", (16, 16, 48, 36), "swap"),
    ("sparse", (0, 16, 52, 36), "place"),  # Moderate edge density and >35% outside.
])
def test_auto_swap_checks_selected_ground_and_mask_shape(engine, texture, mask_box, expected):
    canon = np.zeros((64, 96, 3), np.uint8)
    if texture == "striped":
        canon[:, ::4] = 255
    elif texture == "sparse":
        canon[:, [20, 30, 40]] = 255  # Six of the 32 columns have a strong Sobel response.
    box = (16, 16, 48, 36)
    x0, y0, x1, y1 = mask_box
    mask = np.zeros(canon.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, "sam")
    core, bounds, mode, tag = region._footprint(engine.editor, canon, box, "auto", "auto", np.s_[60:64, 90:96])
    assert mode == expected and tag == "sam"
    if expected == "swap":
        assert bounds == mask_box
        np.testing.assert_array_equal(core, mask)
    else:
        assert bounds == box and core[16, 16] == 0


@pytest.mark.parametrize("curb_spacing,extension", [(10, 0), (4, 12)])
def test_near_square_car_demotes_curb_swap_and_snaps_wide(engine, curb_spacing, extension):
    box = (8, 8, 64, 56)  # 56 x 48
    road = np.full((64, 96, 3), 50, np.uint8)
    road[:, 12::curb_spacing] = 180
    mask = np.zeros(road.shape[:2], np.uint8)
    mask[8:56, 8:64 + extension] = 1
    # The first curb has moderate edge density. The second spills past the selection.
    assert not region._auto_swap_should_place(mask, road, box)
    engine._decode_canonical.side_effect = lambda z: road
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, "sam")
    result = engine.edit_region("red car", box, invert_steps=0)
    assert result["region_mode"] == "place" and result["orientation"] == "wide"
    assert result["num_candidates"] == 4
    assert "side view profile facing right" in engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs["pos_prompt"]


@pytest.mark.parametrize("width,height,target,orient,view", [
    (48, 56, "red car", "tall", "top-down vertical view"),
    (48, 48, "wooden bench", "wide", "side view profile facing right"),
    (32, 56, "street lamp", "tall", "upright vertical alignment"),
    (48, 56, "street lamp", "square", "front-facing orthogonal top-down view"),
])
def test_directional_prop_view(engine, width, height, target, orient, view):
    result = engine.edit_region(target, (0, 4, width, height + 4), mode="place", invert_steps=0)
    assert result["orientation"] == orient
    assert view in engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs["pos_prompt"]


@pytest.mark.parametrize("mode", ["place", "overlap"])
@pytest.mark.parametrize("ring_px", [0, 6])
def test_inpaint_mask_and_full_alpha_margin(engine, monkeypatch, ring_px, mode):
    box = (56, 12, 88, 44)
    mix = Mock(wraps=region._mix)
    snap = Mock(wraps=region._snap)
    select = Mock(wraps=region._select_candidate)
    monkeypatch.setattr(region, "_mix", mix)
    monkeypatch.setattr(region, "_snap", snap)
    monkeypatch.setattr(region, "_select_candidate", select)
    result = engine.edit_region("red car", box, mode=mode, shape="rect", seam="linear", ring_px=ring_px, invert_steps=0)

    generation = engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs
    assert select.call_args.kwargs["ctx_rgb"] is generation["context_rgb"]
    core = select.call_args.args[2].astype(np.uint8)
    sdxl = generation["context_mask"]
    keep = snap.call_args.args[3]
    alpha = mix.call_args.args[2]
    np.testing.assert_array_equal(sdxl, cv2.erode(core, np.ones((3, 3), np.uint8)))
    assert (sdxl <= keep).all() and sdxl.sum() < keep.sum()
    np.testing.assert_array_equal(alpha == 1, keep)
    if ring_px:
        np.testing.assert_array_equal(keep, cv2.dilate(core, np.ones((7, 7), np.uint8)))
        assert ((alpha > 0) & (alpha < 1)).any()
        gen = cv2.dilate(core, np.ones((13, 13), np.uint8))
        assert (alpha[gen == 0] == 0).all()
    else:
        np.testing.assert_array_equal(alpha, core)
        if mode == "place":
            changed = np.zeros((64, 96), bool)
            changed[12:44, 56:88] = True
            np.testing.assert_array_equal(result["canon_frame"][..., 0] == 200, changed)


@pytest.mark.parametrize("mode,target", [
    ("swap", "red car"), ("swap", "stone house"), ("place", "stone house"), ("overlap", "stone house"),
])
def test_swap_and_building_masks_fade_from_core(engine, monkeypatch, mode, target):
    ring_px = 6
    box = (10, 8, 86, 56)  # The square context spans the viewport width.
    mask = np.zeros((64, 96), np.uint8)
    mask[8:56, 10:86] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, "sam")
    snap = Mock(wraps=region._snap)
    mix = Mock(wraps=region._mix)
    monkeypatch.setattr(region, "_snap", snap)
    monkeypatch.setattr(region, "_mix", mix)
    result = engine.edit_region(target, box, mode=mode, ring_px=ring_px, invert_steps=0)
    assert result["region_mode"] == mode
    assert result["is_small_prop"] == (target == "red car")

    core = engine.editor._select_best_candidate.call_args.args[1].astype(np.uint8)
    gen = region._dilate(core, ring_px)
    gen[24:40, 32:48] = 0  # Protected player pixels in the fixture.
    generation = engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs
    np.testing.assert_array_equal(generation["context_mask"], gen)
    np.testing.assert_array_equal(snap.call_args.args[3], gen)

    alpha = mix.call_args.args[2]
    np.testing.assert_array_equal(alpha == 1, core)
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 3)
    np.testing.assert_allclose(alpha, np.clip(1 - distance / ring_px, 0, 1) * gen)
    # Walk out from the straight left edge through all six ring pixels.
    assert np.all(np.diff(alpha[32, 10:2:-1]) < 0)
    assert (alpha[gen == 0] == 0).all()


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
    res = engine.edit_region("stone house", (-5, 0, 120, 70), mode="place", shape="rect", seam=seam,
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
def test_boxed_engine_compatibility_entry_point(engine, options):
    box = (2, 4, 18, 20)
    engine.edit_region = Mock()
    assert engine.edit_object("shop", 17, box, **options) is engine.edit_region.return_value
    engine.edit_region.assert_called_once_with("shop", box, seed=17, **options)
    for bad in ({"edit_mode": "object", "override_box_px": box}, {}):
        with pytest.raises(ValueError):
            engine.edit_object("shop", **bad)
    assert engine.edit_region.call_count == 1


BOX = [1, 2, 9, 12]


@pytest.mark.parametrize("prompt,mode", [
    (" flower ", "region"), ("flower", "auto"), ("ReGiOn: flower", "auto"),
])
def test_region_request(prompt, mode):
    assert server.resolve_edit_request(prompt, BOX, mode) == ("flower", tuple(BOX))


@pytest.mark.parametrize("prompt,box,mode", [
    ("flower", None, "region"), ("flower", None, "auto"), ("flower", BOX, "typo"),
    ("flower", BOX, "object"), ("flower", [1, 2], "auto"), ("hq: flower", BOX, "auto"),
    ("OBJECT:flower", BOX, "region"), ("region: ", BOX, "region"), (" ", BOX, "auto"),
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


@pytest.mark.parametrize("target,tag,box,options,mode,candidates,steps", [
    ("red car", "ground_place", (0, 4, 80, 40), {}, "place", 4, 16),
    ("flower", "ground_place", (0, 4, 20, 24), {}, "place", 2, 16),
    ("tree", "ground_place", (0, 4, 16, 44), {}, "place", 4, 16),
    ("tree", "ground_place", (0, 4, 16, 44), {"num_steps": 19}, "place", 4, 19),
    ("red car", "ground_place", (0, 4, 80, 20), {"num_steps": 19, "num_candidates": 2}, "place", 2, 19),
    ("red car", "box_direct", (0, 4, 80, 20), {}, "overlap", 4, 16),
    ("tree", "box_direct", (0, 4, 16, 44), {}, "overlap", 4, 16),
    ("replace the tree with a van", "sam", (0, 4, 40, 20), {}, "swap", 2, 16),
    ("gothic pumpkin house", "sam", (0, 4, 80, 64), {}, "swap", 2, 16),
    ("shop", "sam", (0, 4, 80, 64), {"num_steps": 9, "num_candidates": None}, "swap", 2, 9),
    ("shop", "sam", (0, 4, 80, 64), {"num_steps": 19, "num_candidates": 3}, "swap", 3, 19),
    ("shop", "sam", (0, 4, 80, 64), {"num_candidates": 1}, "swap", 1, 16),
])
def test_region_generation_defaults(engine, monkeypatch, target, tag, box, options, mode, candidates, steps):
    x0, y0, x1, y1 = box
    mask = np.zeros((64, 96), np.uint8)
    mask[y0:y1, x0:x1] = 1
    engine.editor._sam_segment_indicated_object.return_value = (mask, None, tag)
    paint = Mock()
    invert = Mock(side_effect=lambda engine, z, *args, **kwargs: (z, 0.1))
    monkeypatch.setattr(region, "_band_repaint", paint)
    monkeypatch.setattr(region, "_invert", invert)
    result = engine.edit_region(target, box, **options)
    assert result["region_mode"] == mode
    assert result["is_small_prop"] == (target not in ("shop", "gothic pumpkin house"))
    assert result["orientation"] == region._orientation(x1 - x0, y1 - y0)
    assert result["num_candidates"] == candidates
    generation = engine.editor._sdxl_blended_inpaint_candidates.call_args.kwargs
    assert (generation["num_candidates"], generation["num_steps"]) == (candidates, steps)
    assert invert.call_args.kwargs["steps"] == 32
    paint.assert_not_called()


def test_endpoint_returns_region_mode_and_routes_clean_prompt(engine, monkeypatch):
    monkeypatch.setattr(server, "engine", engine)
    engine.memory.edits = []
    engine.edit_region = Mock(return_value=dict(
        frame=np.zeros((8, 8, 3), np.uint8), canon_frame=np.zeros((8, 8, 3), np.uint8), edit_id=1,
        source_query="selected_region", target_desc="shop", loc_method="sam", region_mode="swap",
        box_px=BOX, total_sec=1.25, active_style=None,
    ))
    response = asyncio.run(server.api_edit(server.EditReq(prompt="REGION: shop", override_box=BOX)))
    engine.edit_region.assert_called_once_with("shop", tuple(BOX), 42)
    assert response.status_code == 200 and json.loads(response.body)["region_mode"] == "swap"


@pytest.mark.parametrize("translated", [False, True])
def test_moving_edit_commits_at_capture_pose_and_preserves_player(engine, translated):
    from src.spatial_memory import SpatialMemoryBank

    bank = engine.memory = SpatialMemoryBank(device="cpu", dtype=torch.float32, canvas_h=96, canvas_w=96)
    initial = torch.zeros(1, 4, 32, 48)
    engine.hist = [initial]
    if translated:
        engine.active_arch = "edo_sakura"
        engine._z_trans_prev = initial
    view = region.capture_region_view(engine)
    mask = torch.zeros(32, 48, dtype=torch.bool)
    mask[2:5, 7:10] = True
    mask[12, 28] = True   # Under the live player after the camera moves.
    mask[1, 1] = True     # Now offscreen.
    patch = torch.full_like(initial, 8)
    live = torch.full_like(initial, 3)
    engine.hist[0] = live
    if translated:
        engine._z_trans_prev = live
    bank.advance_pose(6, 0, 6, 0)
    engine.step_count += 6
    prepared = patch, mask, None, SimpleNamespace(target_desc="car", source_query="road"), {}
    region.finish_region_edit(engine, view, prepared, "red car", 42)

    current = engine._z_trans_prev if translated else engine.hist[0]
    expected = live.clone()
    expected[..., 2:5, 1:4] = 8
    torch.testing.assert_close(current, expected)
    assert (bank.cam_x, bank.cam_y) == (view.origin[0]+6, view.origin[1])
    rec = bank.edits[0]
    assert (rec.x0, rec.y0, rec.x1, rec.y1) == (view.origin[0]+1, view.origin[1]+1,
                                                 view.origin[0]+29, view.origin[1]+13)
    if translated:
        assert not bank.pinned.any() and engine.hist[0] is live
    else:
        unit = bank.memory_units[-1]
        assert (unit["cam_x"], unit["cam_y"]) == view.origin
    bank.advance_pose(-6, 0, -6, 0)
    _, stored = bank.query_display_pinned(engine.active_arch, mask_player=False)
    assert torch.equal(stored[0, 0].bool(), mask)


def test_region_job_allows_steps_and_discards_result_after_reset(engine, monkeypatch):
    import threading
    from src.spatial_memory import SpatialMemoryBank

    engine.memory = SpatialMemoryBank(device="cpu", dtype=torch.float32, canvas_h=96, canvas_w=96)
    entered = threading.Event()
    release = threading.Event()

    def generate(*args, **kwargs):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(server, "engine", engine)
    monkeypatch.setattr(server, "engine_lock", asyncio.Lock())
    monkeypatch.setattr(server, "surface_lock", asyncio.Lock())
    monkeypatch.setattr(server, "region_jobs", {})
    monkeypatch.setattr(server, "prepare_region_edit", generate)
    monkeypatch.setattr(server, "_step_and_encode", lambda req: {"action": req.action})
    monkeypatch.setattr(server, "_reset_and_encode", lambda req: engine.memory.reset())

    async def run():
        res = await server.api_edit(server.EditReq(prompt="car", override_box=BOX, background=True))
        assert res.status_code == 202
        job = json.loads(res.body)["job"]
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            move = await asyncio.wait_for(server._step_payload(server.StepReq(action=1)), 2)
            assert move == {"action": 1}
            await server._reset_payload(server.ResetReq())
        finally:
            release.set()
        done = await server.region_result(job)
        assert done.status_code == 409 and not engine.memory.edits
        assert not server.surface_lock.locked()

    asyncio.run(run())
