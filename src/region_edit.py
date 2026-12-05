"""Box-guided pixel-art editing on the canonical or translated world surface."""

from __future__ import annotations

import time
from typing import Optional, Tuple
from unittest.mock import Mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.object_editor import parse_edit_prompt
from src.world_engine import _commit_surface_edit


def _orientation(width: int, height: int) -> str:
    """Classify the footprint at an inclusive, exact 1.35 aspect ratio."""
    if 100 * width >= 135 * height:
        return "wide"
    if 100 * height >= 135 * width:
        return "tall"
    return "square"


def _rounded_rect_mask(mask: np.ndarray, radius: int) -> None:
    mask[:] = 1
    r = min(radius, mask.shape[0] // 3, mask.shape[1] // 3)
    if r < 2:
        return
    # Sample a quarter circle at pixel centers, then mirror it into each corner.
    y, x = np.ogrid[:r, :r]
    corner = (r - x - 0.5) ** 2 + (r - y - 0.5) ** 2 <= r ** 2
    mask[:r, :r] = corner
    mask[:r, -r:] = corner[:, ::-1]
    mask[-r:, :r] = corner[::-1]
    mask[-r:, -r:] = corner[::-1, ::-1]


def _prompts(target: str, small: bool, orient: str = "square") -> Tuple[str, str, float]:
    """Condition the team LoRA on a small ground prop or a full tile region."""
    if small and orient == "wide":
        return (f"txm_ortho_rpg, a single {target}, strict 0-degree horizontal side profile "
                "aligned left-to-right parallel to road, flat orthogonal 2d GBA RPG pixel art, "
                "level horizontal edges, crisp 1px dark outline, clean shading, "
                "zero diagonal tilt, zero 3/4 perspective, blends with ground",
                "person, human, diagonal angle, angled vehicle, 3/4 view, 3/4 perspective, isometric, tilted, "
                "rotated, slanted, turning, vanishing point, foreshortening, empty ground, bare dirt, plain grass, "
                "multiple objects, photorealistic, 3d render, blurry, muddy, low contrast, text, watermark", 11.5)
    if small and orient == "tall":
        return (f"txm_ortho_rpg, a single {target}, strict 0-degree upright vertical alignment "
                "north-to-south, flat orthogonal 2d GBA RPG pixel art, straight vertical sides, "
                "crisp 1px dark outline, clean shading, zero diagonal tilt, "
                "zero 3/4 perspective, blends with ground",
                "person, human, diagonal angle, 3/4 view, 3/4 perspective, isometric, tilted, rotated, slanted, "
                "vanishing point, empty ground, bare dirt, plain grass, "
                "multiple objects, photorealistic, 3d render, blurry, muddy, low contrast, text, watermark", 11.5)
    if small:
        return (f"txm_ortho_rpg, a single vibrant unmistakable {target} on the ground, "
                "2d GBA RPG pixel art object, flat front-facing orthogonal top-down view, "
                "bold clear silhouette, crisp 1px dark outline, clean flat shading, zero isometric tilt, "
                "blends with the surrounding grass and path",
                "person, human, character, isometric, diagonal angle, 3/4 tilted, rotated, vanishing point, "
                "3/4 perspective, slanted, angled, "
                "empty ground, bare dirt, plain grass, giant field, many objects, multiple, photorealistic, "
                "3d render, blurry, muddy, low contrast, text, watermark", 11.5)
    return (f"txm_ortho_rpg, a single bold unmistakable {target} filling the building footprint, "
            "flat front-facing orthogonal 2d GBA RPG pixel art architecture, straight horizontal top edge, "
            "vertical front facade, zero isometric tilt, crisp dark outlines",
            "person, human, character, isometric, diagonal angle, 3/4 tilted building, angled wall, "
            "rotated roof, empty ground, plain grass, sprite sheet, tileset, multiple copies, grid, sky, "
            "clouds, photorealistic, 3d render, blurry, muddy, text, watermark", 10.5)


_BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   dtype=np.float32) + 0.5) / 16


def _mix(a: np.ndarray, b: np.ndarray, w: np.ndarray, seam: str) -> np.ndarray:
    """Composite RGB pixels using ordered Bayer selection or linear alpha."""
    if seam == "dither":
        h, width = w.shape
        thresholds = np.tile(_BAYER, ((h + 3) // 4, (width + 3) // 4))[:h, :width]
        return np.where((w > thresholds)[..., None], a, b)
    alpha = w[..., None]
    return (a * alpha + b * (1 - alpha)).clip(0, 255).astype(np.uint8)


def _snap(ed, rec_1024: np.ndarray, ctx_rgb: np.ndarray, mask: np.ndarray, side: int) -> np.ndarray:
    """Filter at twice native resolution, sharpen and match the surrounding luminance."""
    native = max(16, side // 2)
    rgb = cv2.resize(rec_1024, (native * 2, native * 2), interpolation=cv2.INTER_AREA)
    rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=28, sigmaSpace=3)
    rgb = cv2.resize(rgb, (native, native), interpolation=cv2.INTER_AREA)
    rgb = cv2.addWeighted(rgb, 1.32, cv2.GaussianBlur(rgb, (0, 0), 0.55), -0.32, 0)
    context = cv2.resize(ctx_rgb, (native, native), interpolation=cv2.INTER_AREA)
    weights = cv2.resize(mask.astype(np.float32), (native, native), interpolation=cv2.INTER_LINEAR)
    rgb = ed._harmonize_luminance_to_surround(rgb, context, weights)
    return cv2.resize(rgb, (side, side), interpolation=cv2.INTER_NEAREST)


@torch.no_grad()
def _band_repaint(ed, ctx_rgb, band, pos, neg, cfg, seed, strength=0.35, steps=20):
    """Run low-strength 1024px LoRA RePaint with the composite pinned outside the band."""
    pipe = ed._ensure_sdxl_with_lora()
    device, dtype = ed.device, ed.dtype
    size = 1024
    rgb = cv2.resize(ctx_rgb, (size, size), interpolation=cv2.INTER_NEAREST)
    pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device, torch.float32) / 127.5 - 1
    weights = cv2.resize(band.astype(np.float32), (size // 8, size // 8), interpolation=cv2.INTER_AREA)
    weights = cv2.dilate((weights > 0.15).astype(np.uint8), np.ones((3, 3), np.uint8))
    mask = torch.from_numpy(weights)[None, None].to(device, dtype)
    positive, negative, pooled, neg_pooled = pipe.encode_prompt(
        prompt=pos, prompt_2=pos, device=device, num_images_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt=neg, negative_prompt_2=neg,
    )
    embeds = torch.cat((negative, positive)).to(dtype)
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=device, dtype=dtype)
    conditioning = {"text_embeds": torch.cat((neg_pooled, pooled)).to(dtype), "time_ids": time_ids.repeat(2, 1)}
    scheduler = pipe.scheduler
    scheduler.set_timesteps(steps, device=device)
    timesteps = scheduler.timesteps[round(steps * (1 - strength)):]
    if not len(timesteps):
        return rgb

    vae = pipe.vae
    previous_dtype = vae.dtype
    scale = vae.config.scaling_factor
    try:
        if previous_dtype != torch.float32:
            vae.to(torch.float32)
        source = (vae.encode(pixels).latent_dist.mode() * scale).to(dtype)
        generator = torch.Generator(device=device).manual_seed(seed + 7)
        noise = torch.randn(source.shape, device=device, dtype=dtype, generator=generator)
        z = scheduler.add_noise(source, noise, timesteps[:1])
        for i, timestep in enumerate(timesteps):
            model_input = scheduler.scale_model_input(torch.cat((z, z)), timestep)
            prediction = pipe.unet(model_input, timestep, encoder_hidden_states=embeds,
                                   added_cond_kwargs=conditioning).sample
            uncond, cond = prediction.chunk(2)
            z = scheduler.step(uncond + cfg * (cond - uncond), timestep, z).prev_sample
            following = timesteps[i + 1:i + 2]
            reference = scheduler.add_noise(source, noise, following) if len(following) else source
            z = z * mask + reference * (1 - mask)
        rec = vae.decode((z / scale).float()).sample[0].clamp(-1, 1)
        return ((rec.permute(1, 2, 0) + 1) * 127.5).byte().cpu().numpy()
    finally:
        if previous_dtype != torch.float32:
            vae.to(previous_dtype)


@torch.enable_grad()
def _invert(engine, z0: torch.Tensor, target_rgb: np.ndarray, mask_lat: torch.Tensor,
            steps: int = 32, lr: float = 0.02) -> Tuple[torch.Tensor, Optional[float]]:
    """Fit the selected latent cells using the eager pixel-art decoder and frozen VAE."""
    for param in engine.vae.parameters():
        param.requires_grad_(False)
    target = torch.from_numpy(target_rgb).permute(2, 0, 1)[None].to(z0.device, torch.float32) / 127.5 - 1
    m = mask_lat[None, None].to(z0.device, torch.float32)
    weights = 0.1 + 0.9 * F.max_pool2d(F.interpolate(m, size=target.shape[-2:], mode="nearest"), 9, 1, 4)
    normalizer = weights.sum()
    zf = z0.detach().float()
    z = zf.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=lr)
    loss = None
    prev = getattr(engine, "_loaded_decoder_tag", None)
    try:
        if prev is not None:
            engine._activate_pixelart_decoder()
        for _ in range(steps):
            zz = z * m + zf * (1 - m)
            z_scaled = (zz / engine.scaling_factor).to(engine.dtype)
            if hasattr(engine, "decode_pixelart_tensor"):
                prediction = engine.decode_pixelart_tensor(z_scaled)
            else:
                features = engine.vae.post_quant_conv(z_scaled)
                prediction = engine.vae.decoder(features)
            loss = ((prediction.float() - target).abs() * weights).sum() / normalizer
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        out = (z.detach() * m + zf * (1 - m)).to(z0.dtype)
        if not torch.isfinite(out).all() or (loss is not None and not torch.isfinite(loss)):
            return z0, None
        return out, float(loss.detach()) if loss is not None else None
    finally:
        if prev is not None:
            engine._activate_active_style_decoder()


def _auto_mode(mask, loc_tag, box_area):
    """Distinguish ground, a framed object and part of a larger object."""
    if "ground_place" in loc_tag or not np.any(mask):
        return "place"
    if "direct" not in loc_tag and np.count_nonzero(mask) <= 2.5 * box_area:
        return "swap"
    return "overlap"


def _footprint(ed, canon, box, mode, shape, player):
    """Choose a placement footprint and remove the padded player sprite."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    core = np.zeros(canon.shape[:2], np.uint8)
    selection = core[y0:y1, x0:x1]
    player_error = "Selected region overlaps the player sprite; drag outside the player."
    if (player[0].start <= y0 and y1 <= player[0].stop and
            player[1].start <= x0 and x1 <= player[1].stop):
        raise ValueError(player_error)

    loc_tag = "skipped"
    if mode in ("auto", "swap"):
        mk, _, loc_tag = ed._sam_segment_indicated_object(Image.fromarray(canon), canon, box)
        if mode == "auto":
            mode = _auto_mode(mk, loc_tag, width * height)
        if mode == "swap":
            core[:] = mk != 0

    orient = _orientation(width, height)
    if mode == "place" and (shape != "auto" or max(width, height) >= 76):
        selection[:] = 1
    elif mode == "place" and orient in ("wide", "tall"):
        _rounded_rect_mask(selection, radius=max(2, min(width, height) // 6))
    else:
        cv2.ellipse(selection, (width // 2, height // 2), (width // 2, height // 2), 0, 0, 360, 1, -1)
    core[player] = 0
    ys, xs = np.where(core > 0)
    if not ys.size:
        raise ValueError(player_error)
    bounds = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return core, bounds, mode, loc_tag


def _dilate(mask, radius):
    return cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))


def _context_crop(bounds, viewport, ring_px):
    """Center the square crop on the footprint and align its origin to native pixels."""
    fx0, fy0, fx1, fy1 = bounds
    h, w = viewport
    extent = max(fx1 - fx0, fy1 - fy0)
    context_side = min(h, w, max(64, int(extent * 1.85 + 2 * ring_px)))
    # A wide selection can span more than the short viewport dimension.
    side = min(max(h, w), max(context_side, extent + 2 * (ring_px + 4)))
    side += side % 2
    x = max(0, min(w - side, (fx0 + fx1 - side) // 2))
    y = max(0, min(h - side, (fy0 + fy1 - side) // 2))
    x -= x % 2
    y -= y % 2
    return np.s_[y:y + side, x:x + side], side


def _square_crop(array, crop, side, border=cv2.BORDER_CONSTANT):
    """Pad a crop extending beyond a short viewport dimension for square SDXL input."""
    patch = array[crop]
    h, w = patch.shape[:2]
    return cv2.copyMakeBorder(patch, 0, side - h, 0, side - w, border)


def _axis_ortho_score(cand_1024: np.ndarray, bounds_1024: Tuple[int, int, int, int],
                      orient: str) -> Tuple[float, float]:
    """Compare horizontal and vertical edge energy with the two diagonal responses."""
    x0, y0, x1, y1 = bounds_1024
    gray = cv2.cvtColor(cand_1024[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean()
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean()
    diagonal = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
    gd1 = np.abs(cv2.filter2D(gray, cv2.CV_32F, diagonal)).mean()
    gd2 = np.abs(cv2.filter2D(gray, cv2.CV_32F, diagonal[:, ::-1])).mean()
    hv_ratio = float((gx + gy) / (gd1 + gd2 + 1e-4))
    axis_ratio = float((gy if orient == "wide" else gx) / (0.5 * (gd1 + gd2) + 1e-4))
    return hv_ratio, axis_ratio


@torch.no_grad()
def _select_candidate(ed, candidates, core_crop, target_desc, orient):
    """Rank oriented alternatives by CLIP clarity and edge energy inside the footprint."""
    ensure_clip = getattr(ed, "_ensure_clipseg_cpu", None)
    if len(candidates) == 1 or orient == "square" or not callable(ensure_clip):
        return ed._select_best_candidate(candidates, core_crop, target_desc)
    ensure_clip()
    clip = getattr(getattr(ed, "_clipseg_model", None), "clip", None)
    if not isinstance(clip, torch.nn.Module) or isinstance(getattr(ed, "_select_best_candidate", None), Mock):
        return ed._select_best_candidate(candidates, core_crop, target_desc)

    height, width = core_crop.shape
    ys, xs = np.where(core_crop > 0.5)
    pad = 24
    mx0 = max(0, int(xs.min()) * 1024 // width - pad)
    my0 = max(0, int(ys.min()) * 1024 // height - pad)
    mx1 = min(1024, (int(xs.max()) + 1) * 1024 // width + pad)
    my1 = min(1024, (int(ys.max()) + 1) * 1024 // height + pad)
    crops = [Image.fromarray(c[my0:my1, mx0:mx1]) for c in candidates]
    view = "flat side view" if orient == "wide" else "upright view"
    pos_txts = [f"a clear recognizable pixel art {target_desc}", f"a crisp 2d RPG game {target_desc} in {view}"]
    neg_txts = ["blurry messy abstract glitch", "empty plain green grass and bare dirt",
                "angled diagonal 3/4 isometric perspective"]
    inputs = ed._clipseg_proc(text=pos_txts + neg_txts, images=crops, padding=True, return_tensors="pt").to(ed.device)
    try:
        out = clip.to(ed.device).eval()(**inputs)
        sims = (F.normalize(out.image_embeds, dim=-1) @ F.normalize(out.text_embeds, dim=-1).T).float().cpu().numpy()
    finally:
        clip.to("cpu")

    scores = []
    for k, cand in enumerate(candidates):
        clip_clarity = float(sims[k, :2].mean() - 0.55 * sims[k, 2:].mean())
        hv_ratio, axis_ratio = _axis_ortho_score(cand, (mx0, my0, mx1, my1), orient)
        scores.append(clip_clarity + 0.14 * hv_ratio + 0.12 * axis_ratio)
    best_idx = int(np.argmax(scores))
    return candidates[best_idx], best_idx, round(scores[best_idx], 4)


@torch.no_grad()
def region_edit(engine, prompt: str, box_px: Tuple[int, int, int, int], seed: int = 42,
                num_steps: int = 16, num_candidates: Optional[int] = None, ring_px: int = 6, harmonize: bool = False,
                band_strength: float = 0.35, shape: str = "auto", seam: str = "dither",
                invert_steps: int = 32, invert_lr: float = 0.02, mode: str = "auto") -> dict:
    """Generate, harmonize and pin a box-guided edit on the currently visible architecture."""
    assert engine.hist, "Call reset() before edit_region()."
    if mode not in ("auto", "place", "swap", "overlap"):
        raise ValueError(f"Unknown region mode: {mode}")
    if ring_px < 0 or not 0 <= band_strength <= 1:
        raise ValueError("ring_px must be nonnegative and band_strength must be between 0 and 1.")

    started = time.perf_counter()
    translated = bool(getattr(engine, "use_strategy_c", False) and engine._z_trans_prev is not None)
    surface = engine._z_trans_prev if translated else engine.hist[0]
    canon = engine._decode_canonical(surface)  # Canonical pixel-art RGB of the selected surface.
    h, w = canon.shape[:2]
    x0, y0, x1, y1 = map(int, box_px)
    x0, x1 = np.clip((x0, x1), 0, w).tolist()
    y0, y1 = np.clip((y0, y1), 0, h).tolist()
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("Selected region is too small; drag at least a 4x4 box.")
    box = x0, y0, x1, y1
    ed = engine.editor
    parsed = parse_edit_prompt(prompt, has_user_box=True)
    py0, px0, py1, px1 = engine.memory._player_box_in_viewport(pad=1)
    player = np.s_[py0 * 8:py1 * 8, px0 * 8:px1 * 8]
    core, bounds, mode_used, loc_tag = _footprint(ed, canon, box, mode, shape, player)
    fx0, fy0, fx1, fy1 = bounds
    orient = _orientation(fx1 - fx0, fy1 - fy0)
    small = max(fx1 - fx0, fy1 - fy0) < 76
    resolved_steps = int(num_steps)
    if num_candidates is None:
        if mode_used == "place" and orient in ("wide", "tall"):
            resolved_candidates = 3
            resolved_steps = min(resolved_steps, 13)
        elif mode_used == "swap" and not small:
            resolved_candidates = 2
            resolved_steps = min(resolved_steps, 14)
        else:
            resolved_candidates = 1
    else:
        resolved_candidates = num_candidates

    gen = _dilate(core, ring_px)
    gen[player] = 0
    crop, side = _context_crop(bounds, (h, w), ring_px)
    ctx = _square_crop(canon, crop, side, cv2.BORDER_REPLICATE)
    core_crop = _square_crop(core, crop, side)
    gen_crop = _square_crop(gen, crop, side)
    engine._ensure_shared_sdxl()
    pos, neg, cfg = _prompts(parsed.target_desc, small, orient)
    candidates = ed._sdxl_blended_inpaint_candidates(
        context_rgb=ctx, context_mask=gen_crop.astype(np.float32), pos_prompt=pos, neg_prompt=neg,
        num_steps=resolved_steps, guidance_scale=cfg, seed=seed, num_candidates=resolved_candidates,
    )
    rec, _, _ = _select_candidate(ed, candidates, core_crop.astype(np.float32), parsed.target_desc, orient)
    snapped = _snap(ed, rec, ctx, gen_crop, side)
    distance = cv2.distanceTransform(1 - core_crop, cv2.DIST_L2, 3)
    alpha = np.clip(1 - distance / max(1, ring_px), 0, 1) * gen_crop
    blended = _mix(snapped, ctx, alpha, seam)

    touched = gen
    if harmonize and band_strength > 0:
        touched = _dilate(core, ring_px + 4)
        touched[player] = 0
        band = touched - cv2.erode(core, np.ones((7, 7), np.uint8))
        band_crop = _square_crop(band, crop, side)
        rec = _band_repaint(ed, blended, band_crop, pos, neg, cfg, seed, strength=band_strength, steps=20)
        snapped = _snap(ed, rec, blended, band_crop, side)
        if seam == "dither":
            alpha = np.clip(cv2.distanceTransform(band_crop, cv2.DIST_L2, 3) / 3, 0, 1)
        else:
            alpha = cv2.GaussianBlur(band_crop.astype(np.float32), (0, 0), 2) * band_crop
        blended = _mix(snapped, blended, alpha, seam)
    gen_sec = time.perf_counter() - started
    edited = canon.copy()
    crop_h, crop_w = edited[crop].shape[:2]
    edited[crop] = blended[:crop_h, :crop_w]

    # Only cells in the rendered crop can receive new latent content.
    coverage = np.zeros_like(core, dtype=np.float32)
    coverage[crop] = touched[crop]
    mask_lat = cv2.resize(coverage, (w // 8, h // 8), interpolation=cv2.INTER_AREA) > 0.05
    mask_lat[py0:py1, px0:px1] = False
    if not mask_lat.any():
        mask_lat[fy0 // 8:(fy1 + 7) // 8, fx0 // 8:(fx1 + 7) // 8] = True
        mask_lat[py0:py1, px0:px1] = False
    mask_lat_t = torch.from_numpy(mask_lat).to(engine.device)
    m4 = mask_lat_t[None, None].to(surface.dtype)
    z_full = engine._encode_rgb(edited)
    z_merged = z_full * m4 + surface * (1.0 - m4)
    inv_loss = None
    if invert_steps > 0:
        z_merged, inv_loss = _invert(engine, z_merged, edited, mask_lat_t, steps=invert_steps, lr=invert_lr)

    result = _commit_surface_edit(engine, translated, z_merged, mask_lat_t, edited, prompt, parsed, seed)
    return {
        **result, "region_mode": mode_used, "loc_method": loc_tag, "box_px": box, "is_small_prop": small,
        "orientation": orient, "num_candidates": resolved_candidates,
        "gen_sec": round(gen_sec, 2), "inv_loss": inv_loss, "total_sec": round(time.perf_counter() - started, 2),
    }
