import cv2
import numpy as np
import pytest

from src.pixel_art_metrics import compute_frame_metrics, score_rollout_vs_original, temporal_walk_retention


@pytest.fixture
def crisp():
    # A four-ink woven floor tile with stair-stepped diamond borders.
    y, x = np.indices((64, 96))
    inks = np.array([[35, 46, 73], [207, 192, 137], [201, 91, 60], [54, 95, 107]], np.uint8)
    native = inks[((x + y) // 6 % 2) + 2 * ((x - y) // 6 % 2)]
    return native.repeat(2, axis=0).repeat(2, axis=1)


def repeated_score(frame, original):
    frames = np.broadcast_to(frame, (60, *frame.shape))
    return score_rollout_vs_original(frames, compute_frame_metrics(original))


def test_original_reference(crisp):
    result = repeated_score(crisp, crisp)
    raw = result["mean_metrics"]
    assert raw["intra_block_mae"] == 0.
    assert raw["grid_purity_norm"] == 1.
    assert raw["local_tile_colors"] == 4.
    assert raw["edge_width_px"] == pytest.approx(.8)
    assert list(result["metrics_by_t"]) == [0, 16, 28, 56]
    for key in ("m1_grid_purity_pct", "m2_edge_crispness_pct", "m3_surface_palette_pct",
                "m4_ortho_pct", "m5_walk_retention_pct", "overall_pixel_art_pct"):
        assert result[key] == 100.


def test_blur(crisp):
    original = compute_frame_metrics(crisp)
    score = repeated_score(cv2.GaussianBlur(crisp, (5, 5), 1.4), crisp)
    raw = score["mean_metrics"]
    assert score["m1_grid_purity_pct"] < 75.
    assert raw["edge_width_px"] > 3.5
    assert raw["lap_var"] < original["lap_var"] / 4
    assert raw["local_tile_colors"] > original["local_tile_colors"] * 2
    assert raw["bimodal_conc"] < original["bimodal_conc"] * .75


def test_noise_cannot_substitute_for_pixel_edges(crisp):
    rng = np.random.default_rng(8)
    noisy = np.clip(crisp + rng.normal(0., 35., crisp.shape), 0, 255).astype(np.uint8)
    score = repeated_score(noisy, crisp)
    raw = score["mean_metrics"]
    original = compute_frame_metrics(crisp)
    assert .45 < raw["grid_purity_norm"] < .65
    assert raw["local_tile_colors"] > 10 * original["local_tile_colors"]
    assert raw["flat_frac"] < original["flat_frac"] / 5
    assert raw["hv_ortho_frac"] < original["hv_ortho_frac"]
    assert raw["lap_var"] > original["lap_var"]
    assert score["overall_pixel_art_pct"] < 80.


def test_walk_decay(crisp):
    frames = [crisp, cv2.GaussianBlur(crisp, (5, 5), 1.4), cv2.GaussianBlur(crisp, (9, 9), 2.5)]
    metrics = [compute_frame_metrics(f) for f in frames]
    steady = temporal_walk_retention([metrics[0]] * 3)
    decayed = temporal_walk_retention(metrics)
    assert decayed["m5_walk_retention_pct"] < steady["m5_walk_retention_pct"] == 100.
    result = score_rollout_vs_original(np.stack(frames), metrics[0], eval_ts=(0, 1, 2, 56))
    assert result["walk_retention"] == decayed


def test_sparse_original_with_zero_sobel_percentile():
    frame = np.zeros((100, 140, 3), np.uint8)
    frame[30:40, 42:52] = 200
    original = compute_frame_metrics(frame)
    assert original["sobel_p95"] == 0.
    score = repeated_score(frame, frame)
    assert score["walk_retention"]["ret_sobel"] == 0.
    assert score["walk_retention"]["m5_walk_retention_pct"] == 80.
    assert score["m5_walk_retention_pct"] == score["overall_pixel_art_pct"] == 100.


@pytest.mark.parametrize("transpose", [False, True])
def test_rising_and_falling_edge_interpolation(transpose):
    # Two opposite linear ramps. Each transition traverses 100 gray levels in four pixels.
    line = [20] * 12 + [45, 70, 95] + [120] * 12 + [95, 70, 45] + [20] * 12
    frame = np.tile(np.array(line, np.uint8)[None, :, None], (35, 1, 3))
    if transpose:
        frame = frame.transpose(1, 0, 2)
    assert compute_frame_metrics(frame)["edge_width_px"] == pytest.approx(3.2)


def test_odd_canvas_pair_weighting_and_flat_fallback():
    rng = np.random.default_rng(64)
    frame = rng.integers(256, size=(9, 27, 3), dtype=np.uint8)
    metrics = compute_frame_metrics(frame)
    img = frame[:8, :26].astype(float)
    dx, dy = np.abs(np.diff(img, axis=1)), np.abs(np.diff(img, axis=0))
    assert metrics["intra_block_mae"] == pytest.approx(np.r_[dx[:, ::2].ravel(), dy[::2].ravel()].mean())
    assert metrics["boundary_delta"] == pytest.approx(np.r_[dx[:, 1::2].ravel(), dy[1::2].ravel()].mean())
    flat = np.zeros((1, 2, 2, 3), np.uint8)
    result = score_rollout_vs_original(flat, compute_frame_metrics(flat[0]))
    assert result["mean_metrics"]["edge_width_px"] == 8.
    assert all(np.isfinite(list(result["mean_metrics"].values())))
    assert list(result["metrics_by_t"]) == [0]
