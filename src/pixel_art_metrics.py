"""CPU pixel-art measurements on the rendered RGB canvas and its 2x2 native grid."""
from statistics import mean

import cv2
import numpy as np


EVAL_TS = (0, 16, 28, 56)
_DIAGONAL = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)


def _edge_width(gray):
    """Median interpolated 10–90% width of strong same-sign contour profiles."""
    lines = (gray, gray.T)
    candidates = []
    for axis, line in enumerate(lines):
        mag = np.abs(np.diff(line, axis=1))
        threshold = max(20., np.percentile(mag, 95))
        peaks = (mag >= threshold) & (mag == cv2.dilate(mag, np.ones((1, 5), np.uint8)))
        row, col = peaks.nonzero()
        candidates.append(np.column_stack((np.full_like(row, axis), row, col)))
    peaks = np.concatenate(candidates)
    if not len(peaks):
        return 8.
    if len(peaks) > 400:
        peaks = peaks[np.random.default_rng(42).choice(len(peaks), 400, replace=False)]

    widths = []
    for axis, row, col in peaks:
        line = lines[axis][row]
        sign = np.sign(line[col + 1] - line[col])
        left, right = col, col + 1
        while left > max(0, col - 5) and sign * (line[left] - line[left - 1]) >= -1.5:
            left -= 1
        while right < min(len(line) - 1, col + 6) and sign * (line[right + 1] - line[right]) >= -1.5:
            right += 1
        profile = np.maximum.accumulate(sign * line[left:right + 1])
        levels = profile[0] + np.array([.1, .9]) * (profile[-1] - profile[0])
        i = np.searchsorted(profile, levels)
        # Interpolate the first crossing, including when a level starts a plateau.
        crossings = i - 1 + (levels - profile[i - 1]) / (profile[i] - profile[i - 1])
        widths.append(crossings[1] - crossings[0])
    return max(.8, float(np.median(widths)))


def _tile_colors(native):
    # Pack the three 6-bit bins so a sorted tile can count distinct triplets.
    r, g, b = (native.astype(np.uint8) // 4).astype(np.int32).transpose(2, 0, 1)
    packed = (r << 12) | (g << 6) | b
    h, w = packed.shape
    if min(h, w) < 16:
        return float(np.unique(packed).size)  # One partial tile on a small canvas.
    tiles = packed[:h // 16 * 16, :w // 16 * 16].reshape(h // 16, 16, w // 16, 16)
    ordered = np.sort(tiles.transpose(0, 2, 1, 3).reshape(-1, 256), axis=1)
    return float(1 + np.count_nonzero(np.diff(ordered, axis=1), axis=1).mean())


def compute_frame_metrics(frame_rgb: np.ndarray) -> dict[str, float]:
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB frame")
    h, w = frame_rgb.shape[:2]
    if min(h, w) < 2:
        raise ValueError("Expected at least one complete 2x2 block")
    img = frame_rgb[:h // 2 * 2, :w // 2 * 2].astype(np.float32)
    tl, tr, bl, br = img[::2, ::2], img[::2, 1::2], img[1::2, ::2], img[1::2, 1::2]
    intra = float(np.mean([np.abs(a - b).mean() for a, b in ((tl, tr), (tl, bl), (tr, br), (bl, br))]))
    across = (img[:, 2::2] - img[:, 1:-1:2], img[2::2] - img[1:-1:2])
    boundary = float(sum(np.abs(d).sum(dtype=np.float64) for d in across) / max(1, sum(d.size for d in across)))
    purity = 1. if intra == 0 and boundary > 0 else boundary / (boundary + intra + 1e-6)

    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    hv = float(gx.mean() + gy.mean())
    diag = sum(float(np.abs(cv2.filter2D(gray, -1, k)).mean()) for k in (_DIAGONAL, _DIAGONAL[:, ::-1]))

    native = (tl + tr + bl + br) * .25
    diffs = np.concatenate([np.abs(np.diff(native, axis=a)).mean(axis=2).ravel() for a in (0, 1)])
    flat = float((diffs <= 4).mean()) if diffs.size else 1.
    edge = float((diffs >= 35).mean()) if diffs.size else 0.
    mid = float(((diffs > 4) & (diffs < 35)).mean()) if diffs.size else 0.
    return dict(intra_block_mae=intra, boundary_delta=boundary,
                grid_purity_ratio=boundary / (intra + 1e-3), grid_purity_norm=purity,
                lap_var=float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var()),
                sobel_p95=float(np.percentile(np.hypot(gx, gy), 95)), edge_width_px=_edge_width(gray),
                flat_frac=flat, edge_frac=edge, mid_blur_frac=mid, bimodal_conc=flat + edge,
                local_tile_colors=_tile_colors(native), hv_ortho_frac=hv / (hv + diag + 1e-6))


def _mean_metrics(rows):
    return {k: float(mean(r[k] for r in rows)) for k in rows[0]}


def temporal_walk_retention(metrics_list: list[dict]) -> dict[str, float]:
    """Compare the walked-frame mean to switch quality. No walk implies no measured decay."""
    if not metrics_list:
        raise ValueError("Missing t=0 metrics")
    t0 = metrics_list[0]
    walked = _mean_metrics(metrics_list[1:]) if len(metrics_list) > 1 else t0
    components = {}
    for name, field, eps in (("ret_grid", "grid_purity_norm", 1e-6), ("ret_lap", "lap_var", 1e-3),
                             ("ret_sobel", "sobel_p95", 1e-3), ("ret_bimodal", "bimodal_conc", 1e-6),
                             ("ret_palette", "local_tile_colors", 1e-3)):
        num, den = walked[field], t0[field]
        if name == "ret_palette":
            num, den = den, num
        components[name] = min(100., 100. * (num / max(den, eps))) if len(metrics_list) > 1 else 100.
    return dict(**components, m5_walk_retention_pct=float(np.mean(list(components.values()))))


def score_rollout_vs_original(frames: np.ndarray, orig_frame_metrics: dict, *, eval_ts=EVAL_TS) -> dict:
    """Score raw sample means against canonical t=0, capping each component at 100%.

    M2 averages Laplacian variance, Sobel p95 and inverse width. M3 averages
    bimodal concentration and inverse palette size. Overall weights all five axes equally.
    Raw walk retention is reported separately because an Original with zero Sobel
    p95 (e.g. a single isolated sprite) itself retains less than 100 by the raw formula.
    """
    ts = [t for t in eval_ts if 0 <= t < len(frames)]
    if not ts or ts[0] != 0 or ts != sorted(set(ts)):
        raise ValueError("Expected increasing sample times beginning with t=0")
    by_t = {t: compute_frame_metrics(frames[t]) for t in ts}
    means = _mean_metrics(list(by_t.values()))

    def relative(key, inverse=False):
        a, b = means[key], orig_frame_metrics[key]
        if inverse:
            a, b = b, a
        return 100. if a >= b else 100. * (a / b)

    retention = temporal_walk_retention(list(by_t.values()))
    original_retention = temporal_walk_retention([orig_frame_metrics, orig_frame_metrics])
    m5 = "m5_walk_retention_pct"
    axes = dict(m1_grid_purity_pct=relative("grid_purity_norm"),
                m2_edge_crispness_pct=float(np.mean([relative("lap_var"), relative("sobel_p95"),
                                                     relative("edge_width_px", inverse=True)])),
                m3_surface_palette_pct=float(np.mean([relative("bimodal_conc"), relative("local_tile_colors", inverse=True)])),
                m4_ortho_pct=relative("hv_ortho_frac"),
                m5_walk_retention_pct=min(100., 100. * (retention[m5] / original_retention[m5])))
    return dict(mean_metrics=means, metrics_by_t=by_t, **axes, overall_pixel_art_pct=float(np.mean(list(axes.values()))),
                walk_retention=retention)
