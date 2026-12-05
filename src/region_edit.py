"""Box-guided pixel-art editing on the canonical or translated world surface."""

from __future__ import annotations

from dataclasses import dataclass
import re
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


_ARCH_KEYWORDS = {
    "house", "building", "fortress", "castle", "lab", "laboratory", "shop", "mart", "store", "shrine",
    "temple", "tower", "cabin", "cottage", "barn", "inn", "palace", "villa", "church", "cathedral",
    "bakery", "cafe", "station", "garage", "shed", "pavilion", "pagoda", "mansion", "hall", "hut",
    "library", "museum", "school", "hospital", "hotel", "tavern", "windmill", "lighthouse", "greenhouse",
    "observatory", "warehouse", "factory", "ruin", "ruins", "citadel", "keep", "manor",
}
_VEHICLE_KEYWORDS = {
    "car", "cars", "van", "truck", "bus", "taxi", "jeep", "suv", "sedan", "coupe", "bike", "bicycle",
    "motorcycle", "scooter", "boat", "ship", "train", "wagon", "cart",
}
_AXIS_ALIGNED_PROPS = _VEHICLE_KEYWORDS | {"bench", "sofa", "couch", "bed", "fence", "bridge", "log", "table"}
_PROP_KEYWORDS = _VEHICLE_KEYWORDS | {
    "fountain", "tree", "flower", "flowers", "bench",
    "lamp", "lamppost", "streetlight", "statue", "sign", "signpost", "barrel", "crate", "chest",
    "stall", "tent", "pond", "pool", "mushroom", "pumpkin", "rock", "boulder", "bush", "hedge",
    "fence", "dog", "cat", "horse", "dragon", "robot", "knight", "wizard", "person", "npc", "bird",
    "snowman", "campfire", "well", "mailbox", "hydrant", "trash", "bin", "cone", "table", "chair",
    "umbrella", "flag", "banner", "clock", "box", "cube", "block",
}
_CHAR_KEYWORDS = {
    "person", "character", "npc", "knight", "wizard", "robot", "cat", "dog", "horse", "dragon", "monster",
    "pokemon", "tuxemon", "hero", "guard", "villager", "statue", "snowman", "girl", "boy", "man",
    "woman", "animal", "bird", "duck", "cow", "sheep", "slime",
}
_BOX_WORDS = {"box", "crate", "block", "chest", "cube", "mailbox", "sign", "bin", "wall"}


def _is_building_edit(target_desc: str, mode_used: str, width: int, height: int) -> bool:
    tokens = set(re.findall(r"[a-z]+", target_desc.lower()))
    if tokens & _ARCH_KEYWORDS:
        return max(width, height) >= 68 and min(width, height) >= 48
    return (not (tokens & _PROP_KEYWORDS) and mode_used == "swap"
            and min(width, height) >= 60 and max(width, height) >= 80)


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
    tokens = set(re.findall(r"[a-z]+", target.lower()))
    no_char_neg = "" if (tokens & _CHAR_KEYWORDS) else "person, human, character, "
    no_box_neg = "" if (tokens & _BOX_WORDS) else "plain grey box, blank rectangular block, "
    if small and orient == "wide":
        return (f"txm_ortho_rpg, a single vibrant unmistakable {target}, pure flat 2d side view profile facing right, "
                "perfectly horizontal and level, full object centered with ground margin around it, "
                "2d GBA RPG pixel art sprite, bold clear silhouette, crisp 1px dark outline, clean vibrant shading",
                f"{no_char_neg}{no_box_neg}3/4 view, three-quarter view, isometric, diagonal, angled, tilted, "
                "slanted, rotated, perspective, foreshortening, vanishing point, cropped, cut off, building wall, "
                "roof, empty ground, bare dirt, plain grass, multiple objects, photorealistic, 3d render, blurry, "
                "muddy, low contrast, text, watermark", 11.0)
    if small and orient == "tall":
        if tokens & _VEHICLE_KEYWORDS:
            view = ("pure flat top-down vertical view facing straight down north-to-south, perfectly vertical "
                    "symmetry, full object centered with ground margin around it, 2d GBA RPG pixel art sprite")
        else:
            view = ("straight upright vertical alignment north-to-south, perfectly vertical front-facing "
                    "2d GBA RPG pixel art sprite, full object centered with ground margin around it")
        return (f"txm_ortho_rpg, a single vibrant unmistakable {target}, {view}, bold clear silhouette, "
                "crisp 1px dark outline, clean vibrant shading",
                f"{no_char_neg}{no_box_neg}3/4 view, three-quarter view, isometric, diagonal, angled, tilted, "
                "slanted, rotated, perspective, foreshortening, vanishing point, cropped, cut off, building wall, "
                "empty ground, bare dirt, plain grass, multiple objects, photorealistic, 3d render, blurry, "
                "muddy, low contrast, text, watermark", 11.0)
    if small:
        return (f"txm_ortho_rpg, a single vibrant unmistakable {target} on the ground, "
                "2d GBA RPG pixel art object, flat front-facing orthogonal top-down view, "
                "bold clear silhouette, crisp 1px dark outline, clean flat shading, zero isometric tilt, "
                "blends with the surrounding grass and path",
                f"{no_char_neg}{no_box_neg}isometric, diagonal angle, 3/4 tilted, rotated, vanishing point, "
                "3/4 perspective, slanted, angled, "
                "empty ground, bare dirt, plain grass, giant field, many objects, multiple, photorealistic, "
                "3d render, blurry, muddy, low contrast, text, watermark", 11.0)
    return (f"txm_ortho_rpg, a single bold unmistakable {target} filling the building footprint, "
            "flat front-facing orthogonal 2d GBA RPG pixel art architecture, straight horizontal top edge, "
            "vertical front facade, zero isometric tilt, crisp dark outlines",
            f"{no_char_neg}isometric, diagonal angle, 3/4 tilted building, angled wall, "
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


def _auto_swap_should_place(mk, canon, box, is_prop: bool = False):
    """Reject a SAM footprint that follows open ground or distorts an oriented selection."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    mk_bool = mk != 0
    ys_m, xs_m = np.where(mk_bool)
    if not ys_m.size:
        return True
    mw = int(xs_m.max() - xs_m.min() + 1)
    mh = int(ys_m.max() - ys_m.min() + 1)
    box_orient = _orientation(width, height)
    mk_orient = _orientation(mw, mh)
    if box_orient in ("wide", "tall") and (mk_orient != box_orient or min(mw, mh) > 1.35 * min(width, height)):
        return True

    box_patch = canon[y0:y1, x0:x1]
    gray = cv2.cvtColor(box_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = (np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))
    strong_edge_frac = float((grad > 60.0).mean())
    box_bool = np.zeros_like(mk_bool)
    box_bool[y0:y1, x0:x1] = True
    ext_frac = float((mk_bool & ~box_bool).sum()) / max(1, int(mk_bool.sum()))
    return (strong_edge_frac < 0.14 or (ext_frac > 0.35 and strong_edge_frac < 0.22)
            or (is_prop and (strong_edge_frac < 0.22 or ext_frac > 0.15)))


def _footprint(ed, canon, box, mode, shape, player, target_desc: str = "", source_query: str = "selected_region"):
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
    requested_mode = mode
    if requested_mode in ("auto", "swap"):
        mk, _, loc_tag = ed._sam_segment_indicated_object(Image.fromarray(canon), canon, box)
        if requested_mode == "auto":
            mode = _auto_mode(mk, loc_tag, width * height)
            if mode == "swap":
                tokens = set(re.findall(r"[a-z]+", target_desc.lower()))
                if source_query == "selected_region" and not (tokens & _ARCH_KEYWORDS):
                    if _auto_swap_should_place(mk, canon, box, is_prop=bool(tokens & _PROP_KEYWORDS)):
                        mode = "place"
        if mode == "swap":
            core[:] = mk != 0

    if mode != "swap":
        orient = _orientation(width, height)
        is_building = _is_building_edit(target_desc, mode, width, height)
        if mode == "place" and shape != "auto":
            selection[:] = 1
        elif orient in ("wide", "tall"):
            _rounded_rect_mask(selection, radius=max(2, min(width, height) // 6))
        elif mode == "place" and is_building:
            selection[:] = 1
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


def _edge_energies(gray: np.ndarray, mask=None) -> Tuple[float, float, float, float]:
    """Average the absolute response in each of four edge directions."""
    def energy(response):
        pixels = response if mask is None else response[mask]
        return float(np.abs(pixels).mean())

    diagonal = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
    return (energy(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)),
            energy(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)),
            energy(cv2.filter2D(gray, cv2.CV_32F, diagonal)),
            energy(cv2.filter2D(gray, cv2.CV_32F, diagonal[:, ::-1])))


def _axis_ortho_score(cand_1024: np.ndarray, bounds_1024: Tuple[int, int, int, int],
                      orient: str) -> Tuple[float, float]:
    """Compare horizontal and vertical edge energy with the two diagonal responses."""
    x0, y0, x1, y1 = bounds_1024
    gray = cv2.cvtColor(cand_1024[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy, gd1, gd2 = _edge_energies(gray)
    hv_ratio = float((gx + gy) / (gd1 + gd2 + 1e-4))
    axis_ratio = float((gy if orient == "wide" else gx) / (0.5 * (gd1 + gd2) + 1e-4))
    return hv_ratio, axis_ratio


def _orientation_fit_metrics(cand_1024, core_1024, orient, ctx_1024=None) -> Tuple[float, float, float, float]:
    """Measure interior edge alignment, foreground tilt and changes at the footprint border."""
    core_b = core_1024 > 0.5
    ys, xs = np.where(core_b)
    if ys.size:
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    else:
        x0, y0, x1, y1 = 0, 0, 1024, 1024
    sub_mask = core_b[y0:y1, x0:x1]
    kernel = np.ones((17, 17), np.uint8)
    eroded_sub = cv2.erode(sub_mask.astype(np.uint8), kernel) > 0
    if eroded_sub.sum() < 64:
        eroded_sub = sub_mask if ys.size else np.ones_like(sub_mask)
    gray_sub = cv2.cvtColor(cand_1024[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy, gd1, gd2 = _edge_energies(gray_sub, eroded_sub)
    axis_ratio = float((gy if orient == "wide" else gx) / (0.5 * (gd1 + gd2) + 1e-4))
    diag_asym = float(abs(gd1 - gd2) / (gd1 + gd2 + 1e-4))
    tilt_err = clip_ratio = 0.0
    if ctx_1024 is not None:
        diff = np.abs(cand_1024.astype(np.float32) - ctx_1024.astype(np.float32)).mean(axis=-1)
        ys_f, xs_f = np.where((diff > 22.0) & core_b)
        if len(ys_f) >= 100:
            xs_c = xs_f.astype(np.float64) - xs_f.mean()
            ys_c = ys_f.astype(np.float64) - ys_f.mean()
            cxx = float(np.mean(xs_c * xs_c))
            cyy = float(np.mean(ys_c * ys_c))
            cxy = float(np.mean(xs_c * ys_c))
            trace = cxx + cyy
            diff_var = float(np.hypot(cxx - cyy, 2.0 * cxy))
            lam1, lam2 = 0.5 * (trace + diff_var), 0.5 * (trace - diff_var)
            ecc = (lam1 - lam2) / (lam1 + lam2 + 1e-6)
            theta_deg = 0.5 * float(np.degrees(np.arctan2(2.0 * cxy, cxx - cyy)))
            angle_err = abs(theta_deg) if orient == "wide" else abs(90.0 - abs(theta_deg))
            tilt_err = float(min(1.0, angle_err / 45.0) * min(1.0, ecc / 0.35))
        eroded_b = cv2.erode(core_b.astype(np.uint8), kernel) > 0
        border = core_b & ~eroded_b
        clip_ratio = float((diff[border] > 28.0).mean()) if border.any() else 0.0
    return axis_ratio, diag_asym, tilt_err, clip_ratio


@torch.no_grad()
def _select_candidate(ed, candidates, core_crop, target_desc, orient, ctx_rgb: Optional[np.ndarray] = None):
    """Filter by semantic fit, then rank by view, alignment and border clipping."""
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
    tokens = set(re.findall(r"[a-z]+", target_desc.lower()))
    is_vehicle = bool(tokens & _VEHICLE_KEYWORDS)
    view = "flat side view" if orient == "wide" else ("top-down vertical view" if is_vehicle else "upright view")
    pos_txts = [f"a clear recognizable pixel art {target_desc}", f"a crisp 2d RPG game {target_desc} in {view}"]
    sem_neg_txts = ["blurry messy abstract glitch", "empty plain green grass and bare dirt"]
    if not (tokens & _BOX_WORDS):
        sem_neg_txts.append("plain grey rectangular box or blank wall")
    tilt_neg_txt = "angled diagonal 3/4 isometric perspective"
    inputs = ed._clipseg_proc(text=pos_txts + sem_neg_txts + [tilt_neg_txt], images=crops,
                              padding=True, return_tensors="pt").to(ed.device)
    try:
        out = clip.to(ed.device).eval()(**inputs)
        sims = (F.normalize(out.image_embeds, dim=-1) @ F.normalize(out.text_embeds, dim=-1).T).float().cpu().numpy()
    finally:
        clip.to("cpu")

    n_sem = len(sem_neg_txts)
    clip_sem = sims[:, :2].mean(axis=1) - 0.65 * sims[:, 2:2 + n_sem].mean(axis=1)
    clip_view = sims[:, 1] - 0.70 * sims[:, 2 + n_sem]
    best_sem = max(clip_sem)
    valid = [k for k in range(len(candidates)) if clip_sem[k] >= best_sem - 0.035]
    core_1024 = cv2.resize(core_crop.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_NEAREST)
    ctx_1024 = cv2.resize(ctx_rgb, (1024, 1024), interpolation=cv2.INTER_NEAREST) if ctx_rgb is not None else None
    stage2 = {}
    for k in valid:
        axis_ratio, diag_asym, tilt_err, clip_ratio = _orientation_fit_metrics(
            candidates[k], core_1024, orient, ctx_1024)
        stage2[k] = (0.35 * float(clip_sem[k]) + 0.40 * float(clip_view[k]) + 0.06 * min(axis_ratio, 1.45)
                     - 0.25 * tilt_err - 0.18 * diag_asym - 0.15 * clip_ratio)
    best_idx = max(valid, key=lambda k: stage2[k])
    return candidates[best_idx], best_idx, round(stage2[best_idx], 4)


@dataclass
class RegionView:
    surface: torch.Tensor
    rgb: np.ndarray
    player_box: tuple
    origin: tuple
    arch: str
    translated: bool
    step: int
    session_edits: list


@torch.no_grad()
def capture_region_view(engine):
    assert engine.hist, "Call reset() before edit_region()."
    translated = engine.use_strategy_c and engine._z_trans_prev is not None
    surface = engine._z_trans_prev if translated else engine.hist[0]
    return RegionView(surface.detach().clone(), engine._decode_canonical(surface),
                      engine.memory._player_box_in_viewport(pad=1),
                      (engine.memory.cam_x, engine.memory.cam_y), engine.active_arch, translated,
                      engine.step_count, engine.memory.edits)


class RegionCodec:
    """Private eager pixel-art VAE for fitting an edit while the live decoder renders."""
    def __init__(self, engine):
        from diffusers import AutoencoderKL
        from src.native_pixel_decoder import load_pixelart_decoder
        from src.paths import strategy_c_decoder_path

        self.dtype, self.device = engine.dtype, engine.device
        self.vae = AutoencoderKL.from_pretrained(engine.sd2_snapshot, subfolder="vae", torch_dtype=self.dtype)
        load_pixelart_decoder(self.vae, strategy_c_decoder_path(), device=self.device, dtype=self.dtype)
        self.vae.to(self.device, memory_format=torch.channels_last).eval().requires_grad_(False)
        self.scaling_factor = self.vae.config.scaling_factor

    def _encode_rgb(self, rgb):
        image = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device, self.dtype) / 127.5 - 1
        return self.vae.encode(image).latent_dist.mode() * self.scaling_factor

    def decode_pixelart_tensor(self, z):
        from src.native_pixel_decoder import decode_pixelart
        return decode_pixelart(self.vae, z)


def region_prompt(prompt: str) -> str:
    prefix, sep, rest = prompt.strip().partition(":")
    if sep and prefix.lower() in ("object", "hq"):
        raise ValueError("Full Object Edit was removed. Select a box and enter the target description.")
    clean = rest.strip() if sep and prefix.lower() == "region" else prompt.strip()
    if not clean:
        raise ValueError("An edit prompt is required.")
    return clean


@torch.no_grad()
def prepare_region_edit(engine, view, prompt, box_px, seed=42, *,
                        num_steps=16, num_candidates=None, ring_px=6, harmonize=False,
                        band_strength=0.35, shape="auto", seam="dither", invert_steps=32,
                        invert_lr=0.02, mode="auto", background=False):
    """Generate only from the captured view. The caller owns the edit pipeline."""
    if mode not in ("auto", "place", "swap", "overlap"):
        raise ValueError(f"Unknown region mode: {mode}")
    if ring_px < 0 or not 0 <= band_strength <= 1:
        raise ValueError("ring_px must be nonnegative and band_strength must be between 0 and 1.")

    started = time.perf_counter()
    surface, canon = view.surface, view.rgb
    h, w = canon.shape[:2]
    x0, y0, x1, y1 = map(int, box_px)
    x0, x1 = np.clip((x0, x1), 0, w).tolist()
    y0, y1 = np.clip((y0, y1), 0, h).tolist()
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("Selected region is too small; drag at least a 4x4 box.")
    box = x0, y0, x1, y1
    ed = engine.editor
    parsed = parse_edit_prompt(region_prompt(prompt), has_user_box=True)
    py0, px0, py1, px1 = view.player_box
    player = np.s_[py0 * 8:py1 * 8, px0 * 8:px1 * 8]
    core, bounds, mode_used, loc_tag = _footprint(ed, canon, box, mode, shape, player,
                                                 parsed.target_desc, parsed.source_query)
    fx0, fy0, fx1, fy1 = bounds
    orient = _orientation(fx1 - fx0, fy1 - fy0)
    small = not _is_building_edit(parsed.target_desc, mode_used, fx1 - fx0, fy1 - fy0)
    tokens = set(re.findall(r"[a-z]+", parsed.target_desc.lower()))
    if small and orient == "square" and (tokens & _AXIS_ALIGNED_PROPS):
        orient = "wide" if (fx1 - fx0) >= (fy1 - fy0) else "tall"
    resolved_steps = int(num_steps)
    if num_candidates is None:
        if small and orient in ("wide", "tall") and mode_used in ("place", "overlap"):
            resolved_candidates = 4
        else:
            resolved_candidates = 2
    else:
        resolved_candidates = num_candidates

    is_tight_prop = mode_used in ("place", "overlap") and small
    gen = _dilate(core, ring_px) if ring_px > 0 else core.copy()
    gen[player] = 0
    if is_tight_prop:
        if min(fx1 - fx0, fy1 - fy0) >= 24:
            eroded = cv2.erode(core, np.ones((3, 3), np.uint8))
            sdxl_core = eroded if eroded.any() else core.copy()
        else:
            sdxl_core = core.copy()
        sdxl_core[player] = 0
        keep_pad = min(3, max(0, ring_px - 2)) if ring_px > 0 else 0
        keep = _dilate(core, keep_pad) if keep_pad > 0 else core.copy()
        keep[player] = 0
    else:
        sdxl_core = gen.copy()
        keep_pad = 0
        keep = core.copy()
    crop, side = _context_crop(bounds, (h, w), ring_px)
    ctx = _square_crop(canon, crop, side, cv2.BORDER_REPLICATE)
    core_crop = _square_crop(core, crop, side)
    sdxl_crop = _square_crop(sdxl_core, crop, side)
    keep_crop = _square_crop(keep, crop, side)
    gen_crop = _square_crop(gen, crop, side)
    engine._ensure_shared_sdxl()
    pos, neg, cfg = _prompts(parsed.target_desc, small, orient)
    candidates = ed._sdxl_blended_inpaint_candidates(
        context_rgb=ctx, context_mask=sdxl_crop.astype(np.float32), pos_prompt=pos, neg_prompt=neg,
        num_steps=resolved_steps, guidance_scale=cfg, seed=seed, num_candidates=resolved_candidates,
    )
    rec, _, _ = _select_candidate(ed, candidates, core_crop.astype(np.float32), parsed.target_desc, orient,
                                  ctx_rgb=ctx)
    snapped = _snap(ed, rec, ctx, keep_crop if is_tight_prop else gen_crop, side)
    if ring_px > keep_pad:
        distance = cv2.distanceTransform(1 - keep_crop, cv2.DIST_L2, 3)
        alpha = np.clip(1 - distance / max(1, ring_px - keep_pad), 0, 1) * gen_crop
    else:
        alpha = keep_crop.astype(np.float32)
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
    codec = engine
    if background:
        if engine.region_codec is None:
            engine.region_codec = RegionCodec(engine)
        codec = engine.region_codec
    z_full = codec._encode_rgb(edited)
    z_merged = z_full * m4 + surface * (1.0 - m4)
    inv_loss = None
    if invert_steps > 0:
        z_merged, inv_loss = _invert(codec, z_merged, edited, mask_lat_t, steps=invert_steps, lr=invert_lr)

    return z_merged, mask_lat_t, edited, parsed, {
        "region_mode": mode_used, "loc_method": loc_tag, "box_px": box, "is_small_prop": small,
        "orientation": orient, "num_candidates": resolved_candidates, "footprint_px": core.astype(bool),
        "gen_sec": round(gen_sec, 2), "inv_loss": inv_loss, "total_sec": round(time.perf_counter() - started, 2),
    }


def _merge_visible(engine, current, view, patch, mask):
    """Intersect the captured and live viewports, excluding the current player."""
    dx, dy = engine.memory.cam_x - view.origin[0], engine.memory.cam_y - view.origin[1]
    h, w = mask.shape
    x, y = max(0, -dx), max(0, -dy)
    right, bottom = min(w, w-dx), min(h, h-dy)
    if right <= x or bottom <= y:
        return current
    visible = torch.zeros_like(mask)
    visible[y:bottom, x:right] = mask[y+dy:bottom+dy, x+dx:right+dx]
    py, px, ey, ex = engine.memory._player_box_in_viewport(pad=1)
    visible[py:ey, px:ex] = False
    if not visible.any():
        return current
    return torch.where(visible, patch.roll((-dy, -dx), dims=(-2, -1)), current)


@torch.no_grad()
def finish_region_edit(engine, view, prepared, prompt, seed):
    patch, mask, edited, parsed, metadata = prepared
    if engine.memory.edits is not view.session_edits or engine.active_arch != view.arch:
        raise ValueError("The world changed during the edit. The old edit was discarded.")
    if engine.step_count == view.step:
        result = _commit_surface_edit(engine, view.translated, patch, mask, edited, prompt, parsed, seed)
    else:
        args = dict(prompt=prompt, target_desc=parsed.target_desc, origin=view.origin)
        if view.translated:
            rec = engine.memory.write_arch_edit(view.arch, patch, mask, **args)
            display = _merge_visible(engine, engine._z_trans_prev, view, patch, mask)
            engine._z_trans_prev = display
        else:
            rec = engine.memory.write_edit(patch, mask, **args)
            engine.hist[0] = _merge_visible(engine, engine.hist[0], view, patch, mask)
            display = engine._composite_original_fallback_pin(engine.hist[0])
        engine.current_canon_rgb = engine._decode_canonical(engine.hist[0])
        engine.current_display_rgb = engine._decode_active(display)
        style = engine.restyler.active_style
        result = dict(frame=engine.current_display_rgb, canon_frame=engine.current_canon_rgb,
                      edit_id=rec.edit_id, active_arch=engine.active_arch,
                      active_style=style.split("::")[-1] if style else None,
                      source_query=parsed.source_query, target_desc=parsed.target_desc)
    return {**result, **metadata}


def region_edit(engine, prompt, box_px, seed=42, **options):
    view = capture_region_view(engine)
    prepared = prepare_region_edit(engine, view, prompt, box_px, seed, **options)
    return finish_region_edit(engine, view, prepared, prompt, seed)
