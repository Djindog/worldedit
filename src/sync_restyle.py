"""Map-wide synchronized global restyling (canonical world map -> one consistent styled map).

The baseline (`GlobalWorldRestyler.activate_style`) styles up to 4 screens independently with SDXL and fits the
style decoder to them, so the same house can come out differently in two teacher screens and the decoder learns
a compromise. Here the SpatialMemoryBank canvas is treated as the world's canonical space: the whole explored
map is decoded once, and SDXL denoises it JOINTLY as overlapping 1152x768 windows whose noise predictions are
averaged in the shared latent at every step (MultiDiffusion / SyncTweedies-style synchronization, with the same
PnP structure lock as the baseline). The result is ONE styled map with no seams and no disagreement between
overlapping views; the style decoder is then fitted to many tiles cut from it (plus the current screen with the
player). Everything is generated at inference from the session's own memory; no external images.
"""

from __future__ import annotations

import contextlib
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from src.global_restyler import StyleDecoderSession, _PnPAttnProcessor

SCALE = 3                      # SDXL works at 3x canonical pixels (384x256 screen -> 1152x768), like the baseline
WIN_H, WIN_W = 96, 144         # SDXL latent window = one screen
STRIDE_H, STRIDE_W = 48, 72    # 50% overlap


def _starts(length: int, win: int, stride: int) -> List[int]:
    if length <= win:
        return [0]
    s = list(range(0, length - win + 1, stride))
    if s[-1] != length - win:
        s.append(length - win)
    return s


def _taper(h: int, w: int, device, dtype) -> torch.Tensor:
    def ramp(n: int) -> torch.Tensor:
        r = torch.minimum(torch.arange(n) + 1, torch.arange(n, 0, -1)).float()
        return (r / r.max()).clamp(min=0.05)
    return (ramp(h)[:, None] * ramp(w)[None, :]).to(device=device, dtype=dtype)


def map_region(engine, max_h: int = 72, max_w: int = 132) -> Tuple[int, int, int, int]:
    """Bounding box (latent canvas coords) of the explored map, at least one screen, capped around the camera."""
    m = engine.memory
    ys, xs = torch.where(m.valid[0] > 0.5)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cy, cx = m.cam_y + m.latent_h // 2, m.cam_x + m.latent_w // 2
    if y1 - y0 > max_h:
        y0 = int(np.clip(cy - max_h // 2, y0, y1 - max_h)); y1 = y0 + max_h
    if x1 - x0 > max_w:
        x0 = int(np.clip(cx - max_w // 2, x0, x1 - max_w)); x1 = x0 + max_w
    if y1 - y0 < m.latent_h:
        y0 = max(0, min(m.canvas_h - m.latent_h, y0)); y1 = y0 + m.latent_h
    if x1 - x0 < m.latent_w:
        x0 = max(0, min(m.canvas_w - m.latent_w, x0)); x1 = x0 + m.latent_w
    return y0, x0, y1, x1


@torch.no_grad()
def decode_map(engine, y0: int, x0: int, y1: int, x1: int) -> np.ndarray:
    """Canonical pixel-art RGB of a canvas region, through the engine's own (32x48, CUDA-graphed) decoder."""
    m = engine.memory
    H, W = y1 - y0, x1 - x0
    acc = np.zeros((H * 8, W * 8, 3), np.float32)
    cnt = np.zeros((H * 8, W * 8, 1), np.float32)
    for ty in _starts(H, m.latent_h, m.latent_h // 2):
        for tx in _starts(W, m.latent_w, m.latent_w // 2):
            z = m.canvas[:, y0 + ty:y0 + ty + m.latent_h, x0 + tx:x0 + tx + m.latent_w].unsqueeze(0)
            rgb = engine._decode_canonical(z).astype(np.float32)
            acc[ty * 8:(ty + m.latent_h) * 8, tx * 8:(tx + m.latent_w) * 8] += rgb
            cnt[ty * 8:(ty + m.latent_h) * 8, tx * 8:(tx + m.latent_w) * 8] += 1
    return (acc / np.maximum(cnt, 1)).clip(0, 255).astype(np.uint8)


def _recipe(restyler, style_prompt: str, extra_objects: List[str]):
    """Same prompt / PnP settings as the baseline teacher, minus the player (the map holds no player)."""
    core = restyler._extract_style_phrase(style_prompt)
    obj = (", featuring " + ", ".join(sorted(set(extra_objects)))) if extra_objects else ""
    sp = style_prompt.lower()
    if any(k in sp for k in ["clay", "diorama", "miniature", "plasticine", "stop-motion", "3d", "plush", "lego"]):
        pos = (f"top-down RPG diorama, {core}, 3d polymer clay village{obj}, sculpted moss grass, pebbled road, "
               "warm macro studio lighting, sharp detail")
        neg = "2d drawing, flat vector, black outlines, ink lines, cartoon outline, pixel art, 8-bit, 16-bit, blurry, muddy, text, watermark"
        return pos, neg, (0.45, 0.65, 0.42)
    if any(k in sp for k in ["cyberpunk", "night", "dark", "neon", "noir", "gothic"]):
        pos = (f"top-down RPG map, {core}{obj}, glowing cyan and magenta neon rooftop signs, wet neon-lit dark asphalt "
               "roads, cyber turf, razor sharp cinematic lighting")
        neg = ("side view, horizon, sky, daylight, bright green grass, flat purple tint, blurry, muddy, pixel art, 8-bit, "
               "16-bit, low contrast, text, watermark")
        return pos, neg, (0.54, 0.74, 0.52)
    pos = (f"top-down RPG village illustration, {core}{obj}, detailed rooftops, textured painted grass and sunlit path, "
           "crisp brushwork, vibrant lighting")
    neg = "side view, horizon, sky, pixel art, 8-bit, 16-bit, blocky, flat digital fill, blurry, smeared, muddy, text, watermark"
    return pos, neg, (0.46, 0.66, 0.42)


@torch.no_grad()
def styled_map(engine, style_prompt: str, region, seed: int = 42, strength: float = 0.74, num_steps: int = 22,
               guidance_scale: float = 9.0, sync: bool = True, eff_override=None, pnp_scale: float = 1.0,
               pos_override=None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Return (canonical map RGB, styled map at HD = 2x canonical, info). sync=False styles windows independently
    (same windows, no averaging) -> ablation of the synchronization itself."""
    r, m = engine.restyler, engine.memory
    pipe = engine._ensure_shared_sdxl()
    dev, dt = engine.device, engine.dtype
    y0, x0, y1, x1 = region
    canon = decode_map(engine, y0, x0, y1, x1)
    Hc, Wc = canon.shape[:2]
    # never-visited cells of the bounding box decode to junk; fill them from their surroundings so they do not
    # leak into visited ground through the shared windows (input conditioning only; no teacher is taken there)
    inval = (m.valid[0, y0:y1, x0:x1] < 0.5).cpu().numpy().astype(np.uint8)
    if inval.any():
        mask = cv2.dilate(cv2.resize(inval, (Wc, Hc), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
        canon = cv2.inpaint(canon, mask, 7, cv2.INPAINT_TELEA)
    struct_up, init_up, _ = r._precondition_for_pnp(canon, style_prompt, player_box_px=None,
                                                    out_w=Wc * SCALE, out_h=Hc * SCALE, seed=seed)
    edits = [e.target_desc for e in m.edits if e.y1 > y0 and e.y0 < y1 and e.x1 > x0 and e.x0 < x1]
    pos, neg, (pnp_frac, a_qk, a_feat) = _recipe(r, style_prompt, edits)
    if pos_override:
        pos = pos_override
    pnp_frac, a_qk, a_feat = pnp_frac * pnp_scale, a_qk * pnp_scale, a_feat * pnp_scale
    eff_s = eff_override if eff_override is not None else min(0.78, max(0.68, strength + 0.02))
    adapter_ctx = pipe.unet.disable_adapter() if hasattr(pipe.unet, "disable_adapter") else contextlib.nullcontext()
    t0 = time.perf_counter()
    with adapter_ctx:
        pipe.vae.to(torch.float32)
        pipe.vae.enable_tiling()
        old_tile = (pipe.vae.tile_sample_min_size, pipe.vae.tile_latent_min_size)
        pipe.vae.tile_sample_min_size, pipe.vae.tile_latent_min_size = 768, 96   # keep VAE peak under the 20 GB budget

        def enc(arr):
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev, dtype=torch.float32) / 127.5 - 1.0
            return (pipe.vae.encode(t).latent_dist.mode() * pipe.vae.config.scaling_factor).to(dtype=dt)

        z_struct, z_init = enc(struct_up), enc(init_up)
        ref_prompt = "top-down overhead RPG village map with buildings roads grass trees"
        p_ref, _, pool_ref, _ = pipe.encode_prompt(prompt=ref_prompt, prompt_2=ref_prompt, device=dev,
                                                   num_images_per_prompt=1, do_classifier_free_guidance=False)
        p_pos, p_neg, pool_pos, pool_neg = pipe.encode_prompt(prompt=pos, prompt_2=pos, device=dev, num_images_per_prompt=1,
                                                              do_classifier_free_guidance=True, negative_prompt=neg,
                                                              negative_prompt_2=neg)
        e3 = torch.cat([p_ref, p_neg, p_pos]).to(dt)
        q3 = torch.cat([pool_ref, pool_neg, pool_pos]).to(dt)
        e2, q2 = torch.cat([p_neg, p_pos]).to(dt), torch.cat([pool_neg, pool_pos]).to(dt)
        tid = torch.tensor([[WIN_H * 8, WIN_W * 8, 0, 0, WIN_H * 8, WIN_W * 8]], device=dev, dtype=dt)

        base_unet = pipe.unet.base_model.model if hasattr(pipe.unet, "base_model") else pipe.unet
        state = {"alpha_qk": 0.0, "alpha_feat": 0.0}
        orig = dict(base_unet.attn_processors)
        base_unet.set_attn_processor({n: (_PnPAttnProcessor(state) if (("up_blocks.0." in n or "up_blocks.1." in n)
                                                                       and "attn1.processor" in n) else p)
                                      for n, p in orig.items()})

        def res_hook(module, inp, out):
            af = state["alpha_feat"]
            if af > 0.0 and out.shape[0] == 3:
                return torch.cat([out[:1], (1.0 - af) * out[1:] + af * out[:1]], dim=0)
            return out

        hooks = [base_unet.up_blocks[0].resnets[1].register_forward_hook(res_hook),
                 base_unet.up_blocks[1].resnets[0].register_forward_hook(res_hook)]
        try:
            sched = pipe.scheduler
            sched.set_timesteps(num_steps, device=dev)
            timesteps = sched.timesteps[max(num_steps - min(int(num_steps * eff_s), num_steps), 0):]
            pnp_steps = int(round(len(timesteps) * pnp_frac))
            gen = torch.Generator(device=dev).manual_seed(seed)
            eps = torch.randn(z_init.shape, device=dev, dtype=dt, generator=gen)
            z = sched.add_noise(z_init, eps, timesteps[0:1])
            LH, LW = z.shape[-2:]
            wins = [(a, b) for a in _starts(LH, WIN_H, STRIDE_H) for b in _starts(LW, WIN_W, STRIDE_W)]
            tw = _taper(WIN_H, WIN_W, dev, torch.float32)
            zs = [z[..., a:a + WIN_H, b:b + WIN_W].clone() for a, b in wins] if not sync else None
            for i, t in enumerate(timesteps):
                if i < pnp_steps:
                    decay = 1.0 - i / max(1, pnp_steps)
                    state["alpha_qk"], state["alpha_feat"] = a_qk * (0.4 + 0.6 * decay), a_feat * decay
                    z_ref = sched.add_noise(z_struct, eps, t.unsqueeze(0))
                else:
                    state["alpha_qk"] = state["alpha_feat"] = 0.0
                acc = torch.zeros(z.shape, device=dev, dtype=torch.float32)
                wsum = torch.zeros((1, 1, LH, LW), device=dev, dtype=torch.float32)
                for k, (a, b) in enumerate(wins):
                    zw = z[..., a:a + WIN_H, b:b + WIN_W] if sync else zs[k]
                    if i < pnp_steps:
                        lat = torch.cat([z_ref[..., a:a + WIN_H, b:b + WIN_W], zw, zw])
                        pred = pipe.unet(sched.scale_model_input(lat, t), t, encoder_hidden_states=e3,
                                         added_cond_kwargs={"text_embeds": q3, "time_ids": tid.repeat(3, 1)}).sample
                        _, eu, ec = pred.chunk(3)
                    else:
                        lat = torch.cat([zw, zw])
                        pred = pipe.unet(sched.scale_model_input(lat, t), t, encoder_hidden_states=e2,
                                         added_cond_kwargs={"text_embeds": q2, "time_ids": tid.repeat(2, 1)}).sample
                        eu, ec = pred.chunk(2)
                    g = (eu + guidance_scale * (ec - eu)).float()
                    if sync:
                        acc[..., a:a + WIN_H, b:b + WIN_W] += g * tw
                        wsum[..., a:a + WIN_H, b:b + WIN_W] += tw
                    else:
                        zs[k] = sched.step(g.to(dt), t, zs[k]).prev_sample
                if sync:
                    z = sched.step((acc / wsum).to(dt), t, z).prev_sample
            if not sync:                                    # paste independent windows back (later ones on top)
                z = z.clone()
                for (a, b), zw in zip(wins, zs):
                    z[..., a:a + WIN_H, b:b + WIN_W] = zw
            rec = pipe.vae.decode((z / pipe.vae.config.scaling_factor).to(torch.float32)).sample.float().clamp(-1, 1)
        finally:
            for h in hooks:
                h.remove()
            base_unet.set_attn_processor(orig)
            pipe.vae.disable_tiling()
            pipe.vae.tile_sample_min_size, pipe.vae.tile_latent_min_size = old_tile
    up = ((rec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    hd = cv2.resize(up, (Wc * 2, Hc * 2), interpolation=cv2.INTER_AREA)
    hd = cv2.addWeighted(hd, 1.12, cv2.GaussianBlur(hd, (0, 0), 0.7), -0.12, 0)
    return canon, hd, dict(windows=len(wins), map_px=(Hc, Wc), sec=round(time.perf_counter() - t0, 1), sync=sync)


def map_tiles(engine, region, hd_map: np.ndarray, n_tiles: int = 16, min_valid: float = 0.95, dense: int = 1):
    """(canon latent tile, HD teacher tile) pairs on a grid over the explored region."""
    m = engine.memory
    y0, x0, y1, x1 = region
    out = []
    for ty in _starts(y1 - y0, m.latent_h, m.latent_h // (2 * dense)):
        for tx in _starts(x1 - x0, m.latent_w, m.latent_w // (3 * dense)):
            v = m.valid[0, y0 + ty:y0 + ty + m.latent_h, x0 + tx:x0 + tx + m.latent_w].float().mean().item()
            if v < min_valid:
                continue
            z = m.canvas[:, y0 + ty:y0 + ty + m.latent_h, x0 + tx:x0 + tx + m.latent_w].unsqueeze(0).clone()
            t = hd_map[ty * 16:(ty + m.latent_h) * 16, tx * 16:(tx + m.latent_w) * 16]
            out.append((z, np.ascontiguousarray(t)))
    if len(out) > n_tiles:
        idx = np.linspace(0, len(out) - 1, n_tiles).round().astype(int)
        out = [out[i] for i in idx]
    return out


def activate_style_sync(engine, style_prompt: str, seed: int = 42, strength: float = 0.74, n_tiles: int = 16,
                        adapt_steps: int = 420, adapt_lr: float = 2.8e-4, sync: bool = True,
                        num_steps: int = 22, dense: int = 1, extra_pairs=None, sprite_thresh: int = 60,
                        **map_kw) -> Dict:
    """Style the whole explored map jointly, then fit the style decoder to it (session key: prompt + ' [map]')."""
    t0 = time.perf_counter()
    r, m = engine.restyler, engine.memory
    region = map_region(engine)
    canon_map, hd_map, info = styled_map(engine, style_prompt, region, seed=seed, strength=strength, sync=sync,
                                         num_steps=num_steps, **map_kw)
    ry, rx = region[0], region[1]
    # tile 0 = the current screen WITH the player: player look from the baseline PnP teacher, everything else
    # from the synchronized map so the two never disagree
    canon_cur = engine._decode_canonical(engine.hist[0])
    py0, px0, py1, px1 = m._player_box_in_viewport(pad=0)
    tile0 = r._pnp_sdedit_tile_hd(canon_cur, style_prompt, extra_objects=[], player_box_px=(px0 * 8, py0 * 8, px1 * 8, py1 * 8),
                                  strength=strength, num_steps=num_steps, seed=seed)
    cy, cx = m.cam_y - ry, m.cam_x - rx
    if 0 <= cy and 0 <= cx and (cy + m.latent_h) <= (region[2] - ry) and (cx + m.latent_w) <= (region[3] - rx):
        crop = hd_map[cy * 16:(cy + m.latent_h) * 16, cx * 16:(cx + m.latent_w) * 16].astype(np.float32)
        pcx, pcy = (px0 + px1) * 4, min(256 - 12, py0 * 8 + 44)
        yy, xx = np.mgrid[0:512, 0:768]
        alpha = np.clip(1.6 - (((xx - pcx * 2) / 34.0) ** 2 + ((yy - pcy * 2) / 44.0) ** 2) ** 0.5, 0, 1)[..., None]
        tile0 = (tile0.astype(np.float32) * alpha + crop * (1 - alpha)).clip(0, 255).astype(np.uint8)
    pairs = map_tiles(engine, region, hd_map, n_tiles=n_tiles, dense=dense)
    # extra player teachers: map crop at that moment's camera + the player sprite of that frame (pixel art, 2x
    # nearest), so the decoder learns the character in many poses instead of one blended blob
    n_extra = 0
    for z_e, canon_e, cy_e, cx_e, pbox in (extra_pairs or []):
        oy, ox = cy_e - ry, cx_e - rx
        if oy < 0 or ox < 0 or oy + m.latent_h > region[2] - ry or ox + m.latent_w > region[3] - rx:
            continue
        p0, q0, p1, q1 = pbox
        p0, q0 = max(0, p0 - 1), max(0, q0 - 1)
        p1, q1 = min(m.latent_h, p1 + 1), min(m.latent_w, q1 + 1)
        if m.valid[0, cy_e + p0:cy_e + p1, cx_e + q0:cx_e + q1].float().mean().item() < 0.9:
            continue                                         # no clean background under the player to compare with
        bg = engine._decode_canonical(m.canvas[:, cy_e:cy_e + m.latent_h, cx_e:cx_e + m.latent_w].unsqueeze(0))
        diff = np.abs(canon_e.astype(np.int32) - bg.astype(np.int32)).sum(-1)
        msk = np.zeros(diff.shape, np.uint8)
        msk[p0 * 8:p1 * 8, q0 * 8:q1 * 8] = (diff[p0 * 8:p1 * 8, q0 * 8:q1 * 8] > sprite_thresh).astype(np.uint8)
        msk = cv2.morphologyEx(msk, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        msk = cv2.morphologyEx(msk, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        crop = hd_map[oy * 16:(oy + m.latent_h) * 16, ox * 16:(ox + m.latent_w) * 16].copy()
        m2 = cv2.resize(msk, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        spr = cv2.resize(canon_e, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        crop[m2] = spr[m2]
        pairs.append((z_e.detach().clone(), crop))
        n_extra += 1
    canon_latents = [engine.hist[0].detach().clone()] + [z for z, _ in pairs]
    teachers = [tile0] + [t for _, t in pairs]
    import inspect                                   # main changed steps= into crop_steps= / polish_steps=
    sig = inspect.signature(r._adapt_base_vae_decoder_hd).parameters
    steps_kw = dict(steps=adapt_steps) if "steps" in sig else dict(crop_steps=adapt_steps, polish_steps=max(1, adapt_steps // 4))
    dec_sd, pq_sd, hd_sd = r._adapt_base_vae_decoder_hd(canon_latents=canon_latents, styled_rgbs_hd=teachers,
                                                        player_center_lat=((px0 + px1) // 2, (py0 + py1) // 2),
                                                        lr=adapt_lr, **steps_kw)
    key = style_prompt.strip() + (" [map]" if sync else " [map-nosync]")
    sec = round(time.perf_counter() - t0, 2)
    r.sessions[key] = StyleDecoderSession(style_prompt=key, seed=seed, decoder_sd=dec_sd, post_quant_sd=pq_sd,
                                          hd_head_sd=hd_sd, switch_sec=sec, num_teacher_tiles=len(teachers))
    r.active_style = key
    engine._activate_active_style_decoder()
    frame = engine._decode_active(engine.hist[0])
    engine.current_display_rgb = frame
    valid_hd = cv2.resize((m.valid[0, region[0]:region[2], region[1]:region[3]] > 0.5).cpu().numpy().astype(np.uint8),
                          (hd_map.shape[1], hd_map.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    return dict(active_style=key, switch_sec=sec, num_teacher_tiles=len(teachers), n_player_teachers=n_extra, region=region,
                map_info=info, frame=frame, canon_map=canon_map, styled_map=hd_map, valid_hd=valid_hd)
