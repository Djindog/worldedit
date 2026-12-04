"""Opt-in runtime fixes for long free exploration with the v1 world model. No team file is changed: `install(engine)`
wraps the engine's odometry, memory write and sampler, and every fix can be switched on and off at run time.

  camera_lock : a generated town has no map border, so the camera always follows the player. The odometry was trained
                on Paper Town, where the camera stops at the border and the player walks off-centre. In a generated
                town it sometimes predicts that border case; the world model, which is conditioned on that prediction,
                then draws the player off-centre, the next prediction sees an off-centre player, and the state locks in.
                With the lock a predicted player move moves the camera too. The one exception is recovery: while the
                tracked player is off-centre, a move back toward the centre moves only the player.
  pin_bg      : remembered background cells are kept as first generated (memory EMA 0) and RePainted from memory while
                sampling, except the player box, so the ground around the player stops being re-drawn every step
                (blur, warping, ghosts of old player positions).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

HOME_VX, HOME_VY = 22, 10        # SpatialMemoryBank.reset() spawn position of the player box (latent cells)


def install(engine, camera_lock: bool = True, pin_bg: bool = True) -> Dict[str, bool]:
    """Patch `engine` in place; returns the live switch dict (`state["camera_lock"] = False` turns a fix off)."""
    if getattr(engine, "_world_fixes", None) is not None:
        engine._world_fixes.update(camera_lock=camera_lock, pin_bg=pin_bg)
        return engine._world_fixes
    state = dict(camera_lock=camera_lock, pin_bg=pin_bg)
    engine._world_fixes = state
    if getattr(engine, "use_strategy_c", False):     # v3 Strategy C: no odometry, no memory writes -> nothing to fix
        state.update(camera_lock=False, pin_bg=False)
        return state
    odo, mem = engine.odometry, engine.memory
    predict, write_obs, sample = odo.predict_deltas, mem.write_observation, engine._fast_sample

    def predict_deltas(z_prev1, z_prev2, action):
        dcx, dcy, dpx, dpy = predict(z_prev1, z_prev2, action)
        if not state["camera_lock"] or (dpx, dpy) == (0, 0):
            return dcx, dcy, dpx, dpy
        offx, offy = mem.player_vx - HOME_VX, mem.player_vy - HOME_VY
        if (dpx and offx * dpx < 0) or (dpy and offy * dpy < 0):
            return 0, 0, dpx, dpy                      # off-centre: walk back to the centre first
        return dpx, dpy, dpx, dpy

    def write_observation(z_frame, rgb_frame=None, ema_alpha: float = 0.15):
        return write_obs(z_frame, rgb_frame, ema_alpha=0.0 if state["pin_bg"] else ema_alpha)

    def fast_sample(*args, **kw):
        if not state["pin_bg"]:
            return sample(*args, **kw)
        has_mem = kw.get("has_mem_flag", args[5] if len(args) > 5 else 0)
        if has_mem and engine.use_memory and engine.memory_mode == "hard_repaint":
            y0, x0 = mem.cam_y, mem.cam_x
            sl = (slice(None), slice(y0, y0 + mem.latent_h), slice(x0, x0 + mem.latent_w))
            z = mem.canvas[sl].clone()
            keep = ((mem.valid[sl] > 0.5) | mem.pinned[sl]).to(mem.dtype)
            p0, q0, p1, q1 = mem._player_box_in_viewport(pad=0)
            keep[:, p0:p1, q0:q1] = 0
            z[:, p0:p1, q0:q1] = 0
            if len(args) > 7:                       # pins passed positionally (newer engine call sites)
                args = list(args)
                args[7:9] = [z.unsqueeze(0), keep.unsqueeze(0)]
            else:
                kw["z_pinned"], kw["m_pinned"] = z.unsqueeze(0), keep.unsqueeze(0)
        return sample(*args, **kw)

    odo.predict_deltas, mem.write_observation, engine._fast_sample = predict_deltas, write_observation, fast_sample
    return state
