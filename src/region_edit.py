"""Region edit: replace exactly the user-selected region with a new object that blends into its surroundings.

Differences from ObjectEditor.edit_object (box mode), which treats the box as a pointer to a whole object and lets SAM
grow the mask to it:
  * the mask is the selected region itself (minus the player), never grown to a whole building;
  * the team LoRA RePaint also repaints a thin ring outside the region, so ground, shadows and edges are generated
    to meet the surroundings, and the result fades into the original across that ring;
  * a second short RePaint pass, only on a band around the region boundary and starting from the composite at low
    noise, re-draws the seam;
  * one candidate and few steps (fast), then the same pixel-art snap and latent commit as the original editor;
  * seam="dither" (default): both transitions (generated -> original across the ring, band repaint -> composite) use
    an ordered 4x4 Bayer dither per canonical pixel instead of a soft alpha blend, so the seam is made of real
    pixel-art colours instead of averaged ones;
  * invert_steps > 0 (default 40): the spliced latents are refined by gradient descent so that the pixel-art decoder
    reproduces the composite. Encoding the composite with the VAE encoder and decoding it again is what left the
    soft halo (the seam blend itself made almost no difference); only the edited latent cells move.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

from src.object_editor import parse_edit_prompt


def _prompts(target: str, small: bool) -> Tuple[str, str, float]:
    if small:
        pos = (f"txm_ortho_rpg, a single vibrant {target} on the ground, 2d GBA RPG pixel art, flat front-facing "
               "orthogonal top-down view, bold clear silhouette, crisp 1px dark outline, clean flat shading, "
               "blends with the surrounding grass and path")
        neg = ("person, human, character, isometric, diagonal angle, 3/4 tilted, rotated, multiple copies, "
               "empty ground, bare dirt, plain grass, giant field, "
               "photorealistic, 3d render, blurry, muddy, low contrast, text, watermark")
        return pos, neg, 11.5
    pos = (f"txm_ortho_rpg, a {target} filling the area, flat front-facing orthogonal 2d GBA RPG pixel art, "
           "straight horizontal top edge, crisp dark outlines, matches the surrounding town tiles")
    neg = ("person, human, character, isometric, diagonal angle, 3/4 tilted building, rotated roof, sprite sheet, "
           "tileset, multiple copies, sky, photorealistic, 3d render, blurry, muddy, text, watermark")
    return pos, neg, 10.5


_BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16.0


def _mix(a: np.ndarray, b: np.ndarray, w: np.ndarray, seam: str) -> np.ndarray:
    """a*w + b*(1-w); seam='dither' turns w into a per-pixel 0/1 choice with an ordered Bayer pattern"""
    if seam == "dither":
        h, wd = w.shape[:2]
        thr = np.tile(_BAYER, (h // 4 + 1, wd // 4 + 1))[:h, :wd]
        w = (w > thr).astype(np.float32)
    w = w[..., None]
    return (a.astype(np.float32) * w + b.astype(np.float32) * (1 - w)).clip(0, 255).astype(np.uint8)


def _invert(engine, z0: torch.Tensor, target_rgb: np.ndarray, mask_lat: torch.Tensor, steps: int = 40,
            lr: float = 0.02) -> Tuple[torch.Tensor, float]:
    """move only the masked latent cells so that the pixel-art decoder reproduces target_rgb"""
    prev = engine._loaded_decoder_tag
    if prev is not None:
        engine._activate_pixelart_decoder()
    for p in engine.vae.parameters():
        p.requires_grad_(False)
    sf = engine.scaling_factor
    tgt = torch.from_numpy(target_rgb).permute(2, 0, 1)[None].to(engine.device, torch.float32) / 127.5 - 1.0
    m = mask_lat[None, None].to(engine.device, torch.float32)
    w = 0.1 + 0.9 * F.max_pool2d(F.interpolate(m, scale_factor=8, mode="nearest"), 9, 1, 4)
    zf = z0.detach().float()
    z = zf.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    loss = torch.zeros(())
    with torch.enable_grad():
        for _ in range(steps):
            zz = z * m + zf * (1 - m)
            img = engine.vae.decoder(engine.vae.post_quant_conv((zz / sf).to(engine.dtype)))
            loss = ((img.float() - tgt).abs() * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    if prev is not None:
        engine._activate_active_style_decoder()
    return (z.detach() * m + zf * (1 - m)).to(z0.dtype), float(loss)


def _snap(ed, rec_1024: np.ndarray, ctx_rgb: np.ndarray, mask: np.ndarray, side: int) -> np.ndarray:
    """same pixel-art snap as ObjectEditor.edit_object"""
    native = max(16, side // 2)
    r = cv2.resize(rec_1024, (native * 2, native * 2), interpolation=cv2.INTER_AREA)
    r = cv2.bilateralFilter(r, d=5, sigmaColor=28, sigmaSpace=3)
    r = cv2.resize(r, (native, native), interpolation=cv2.INTER_AREA)
    r = cv2.addWeighted(r, 1.32, cv2.GaussianBlur(r, (0, 0), 0.55), -0.32, 0)
    c = cv2.resize(ctx_rgb, (native, native), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(mask.astype(np.float32), (native, native), interpolation=cv2.INTER_LINEAR)
    r = ed._harmonize_luminance_to_surround(r, c, mk)
    return cv2.resize(r, (side, side), interpolation=cv2.INTER_NEAREST)


@torch.no_grad()
def _band_repaint(ed, ctx_rgb: np.ndarray, band: np.ndarray, pos: str, neg: str, cfg: float, seed: int,
                  strength: float = 0.35, steps: int = 20) -> np.ndarray:
    """RePaint only `band` (crop coords), starting from ctx_rgb noised to `strength` (team LoRA, 1024)."""
    pipe = ed._ensure_sdxl_with_lora()
    dev, dt = ed.device, ed.dtype
    if pipe.vae.dtype != torch.float32:
        pipe.vae.to(torch.float32)
    up = 1024
    x = torch.from_numpy(cv2.resize(ctx_rgb, (up, up), interpolation=cv2.INTER_NEAREST)).permute(2, 0, 1)[None]
    x = x.to(dev, dtype=torch.float32) / 127.5 - 1.0
    z0 = (pipe.vae.encode(x).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dt)
    m = cv2.resize(band.astype(np.float32), (up // 8, up // 8), interpolation=cv2.INTER_AREA)
    m = cv2.dilate((m > 0.15).astype(np.float32), np.ones((3, 3), np.uint8))
    m = torch.from_numpy(m).to(dev, dtype=dt)[None, None]
    pe, ne, pp, npool = pipe.encode_prompt(prompt=pos, prompt_2=pos, device=dev, num_images_per_prompt=1,
                                           do_classifier_free_guidance=True, negative_prompt=neg, negative_prompt_2=neg)
    emb, pool = torch.cat([ne, pe]).to(dt), torch.cat([npool, pp]).to(dt)
    tid = torch.tensor([[up, up, 0, 0, up, up]], device=dev, dtype=dt).repeat(2, 1)
    sched = pipe.scheduler
    sched.set_timesteps(steps, device=dev)
    ts = sched.timesteps[int(round(steps * (1 - strength))):]
    g = torch.Generator(device=dev).manual_seed(seed + 7)
    noise = torch.randn(z0.shape, device=dev, dtype=dt, generator=g)
    z = sched.add_noise(z0, noise, ts[0:1])
    for i, t in enumerate(ts):
        e = pipe.unet(sched.scale_model_input(torch.cat([z, z]), t), t, encoder_hidden_states=emb,
                      added_cond_kwargs={"text_embeds": pool, "time_ids": tid}).sample
        eu, ec = e.chunk(2)
        z = sched.step(eu + cfg * (ec - eu), t, z).prev_sample
        z_ref = sched.add_noise(z0, noise, ts[i + 1:i + 2]) if i < len(ts) - 1 else z0
        z = z * m + z_ref * (1 - m)
    rec = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1, 1)
    return ((rec[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)


@torch.no_grad()
def region_edit(engine, prompt: str, box_px: Tuple[int, int, int, int], seed: int = 42, num_steps: int = 16,
                num_candidates: int = 1, ring_px: int = 6, harmonize: bool = True, band_strength: float = 0.35,
                shape: str = "auto", seam: str = "dither", invert_steps: int = 40, mode: str = "auto") -> Dict:
    """mode="auto": look at what the box is on (the team's SAM helper) and
         place   - mostly open ground: the new object goes into the box (oval footprint for props);
         swap    - the box frames an object (object area <= 2.5x the box): the new object takes over the old object's
                   footprint plus the box, so nothing of the old object is left;
         overlap - the box is on part of a larger object (a building): the new object goes into an oval in the box,
                   drawn over that part as if standing in front of it.
       mode="place" skips the analysis (the earlier behaviour)."""
    t0 = time.perf_counter()
    engine._ensure_shared_sdxl()
    ed, mem = engine.editor, engine.memory
    canon = engine._decode_canonical(engine.hist[0])
    H, W = canon.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box_px]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    cmd = parse_edit_prompt(prompt, has_user_box=True)
    target = cmd.target_desc
    core = np.zeros((H, W), np.uint8)
    mode_used, loc_tag = "place", "skipped"
    if mode == "auto":
        mk, _, loc_tag = ed._sam_segment_indicated_object(Image.fromarray(canon), canon, (x0, y0, x1, y1))
        if "ground_place" not in loc_tag:
            mode_used = "swap" if ("direct" not in loc_tag and mk.sum() <= 2.5 * (x1 - x0) * (y1 - y0)) else "overlap"
    oval = lambda c: cv2.ellipse(c, ((x0 + x1) // 2, (y0 + y1) // 2), (max(2, (x1 - x0) // 2), max(2, (y1 - y0) // 2)),
                                 0, 0, 360, 1, -1)
    if mode_used == "swap":
        oval(core)
        core |= mk.astype(np.uint8)
    elif mode_used == "overlap" or (max(x1 - x0, y1 - y0) < 76 and shape == "auto"):   # oval footprint, no boxes
        oval(core)
    else:
        core[y0:y1, x0:x1] = 1
    ys_, xs_ = np.where(core > 0)
    fx0, fy0, fx1, fy1 = int(xs_.min()), int(ys_.min()), int(xs_.max()) + 1, int(ys_.max()) + 1   # footprint bbox
    small = max(fx1 - fx0, fy1 - fy0) < 76
    py0, px0, py1, px1 = mem._player_box_in_viewport(pad=1)
    core[py0 * 8:py1 * 8, px0 * 8:px1 * 8] = 0                        # never paint over the player
    k = np.ones((2 * ring_px + 1, 2 * ring_px + 1), np.uint8)
    gen = cv2.dilate(core, k)                                           # region + ring
    gen[py0 * 8:py1 * 8, px0 * 8:px1 * 8] = 0
    # context crop as in the original editor
    obj = max(fx1 - fx0, fy1 - fy0)
    side = int(max(64, min(H, obj * 1.85 + 2 * ring_px)))
    side -= side % 2
    cx, cy = (fx0 + fx1) // 2, (fy0 + fy1) // 2
    c0x = max(0, min(W - side, cx - side // 2)); c0y = max(0, min(H - side, cy - side // 2))
    c0x -= c0x % 2; c0y -= c0y % 2
    sl = (slice(c0y, c0y + side), slice(c0x, c0x + side))
    ctx = canon[sl].copy()
    pos, neg, cfg = _prompts(target, small)
    cands = ed._sdxl_blended_inpaint_candidates(context_rgb=ctx, context_mask=gen[sl].astype(np.float32), pos_prompt=pos,
                                               neg_prompt=neg, num_steps=num_steps, guidance_scale=cfg, seed=seed,
                                               num_candidates=num_candidates)
    rec, best_k, _ = ed._select_best_candidate(cands, core[sl].astype(np.float32), target)
    rec_ctx = _snap(ed, rec, ctx, gen[sl], side)
    # fade from generated (inside the region) to the original across the ring
    dist = cv2.distanceTransform((1 - core[sl]).astype(np.uint8), cv2.DIST_L2, 3)
    alpha = np.clip(1.0 - dist / max(1, ring_px), 0, 1)
    alpha[gen[sl] == 0] = 0
    blended = _mix(rec_ctx, ctx, alpha, seam)
    t_gen = time.perf_counter() - t0
    if harmonize:
        band = cv2.dilate(core[sl], np.ones((2 * ring_px + 9, 2 * ring_px + 9), np.uint8)) - cv2.erode(core[sl], np.ones((7, 7), np.uint8))
        b0y, b1y = max(0, py0 * 8 - c0y), max(0, min(side, py1 * 8 - c0y))
        b0x, b1x = max(0, px0 * 8 - c0x), max(0, min(side, px1 * 8 - c0x))
        band[b0y:b1y, b0x:b1x] = 0
        rec2 = _band_repaint(ed, blended, band, pos, neg, cfg, seed, strength=band_strength)
        rec2_ctx = _snap(ed, rec2, blended, band, side)
        if seam == "dither":   # ramp over 3 px at both band edges, then dither
            bd = np.clip(cv2.distanceTransform(band.astype(np.uint8), cv2.DIST_L2, 3) / 3.0, 0, 1)
        else:
            bd = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 2.0)
        blended = _mix(rec2_ctx, blended, bd, seam)
    edited = canon.copy()
    edited[sl] = blended
    # commit like WorldEditEngine.edit_object: encode, splice inside the (region + ring) cells, pin in memory
    touched = cv2.dilate(gen, np.ones((9, 9), np.uint8)) if harmonize else gen
    mask_lat = cv2.resize(touched.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA) > 0.05
    mask_lat[py0:py1, px0:px1] = False
    mask_lat_t = torch.from_numpy(mask_lat).to(engine.device)
    z_full = engine._encode_rgb(edited)
    m4 = mask_lat_t[None, None].to(engine.dtype)
    z_merged = z_full * m4 + engine.hist[0] * (1.0 - m4)
    inv_loss = None
    if invert_steps > 0:
        z_merged, inv_loss = _invert(engine, z_merged, edited, mask_lat_t, steps=invert_steps)
    mem.write_edit(z_edited=z_merged, edit_mask_lat=mask_lat_t, prompt=prompt, target_desc=target, rgb_edited=None)
    engine.hist[0] = z_merged
    engine.current_canon_rgb = edited
    frame = engine._decode_active(z_merged)
    engine.current_display_rgb = frame
    return dict(frame=frame, edited_canon=edited, total_sec=round(time.perf_counter() - t0, 2),
                gen_sec=round(t_gen, 2), target=target, box=(x0, y0, x1, y1), best=best_k, inv_loss=inv_loss,
                mode=mode_used, loc=loc_tag, footprint=(fx0, fy0, fx1, fy1))
