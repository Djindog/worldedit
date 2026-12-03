"""WorldEdit play server: the team UI server (ui/server.py) plus our additions, for hands-on play.

Additions (all optional, toggled from the page):
  * Region edit  - replace exactly the dragged region with a new object that blends into its surroundings
                   (src/region_edit.py); the original whole-object edit stays available, with a fast 1x14-step option.
  * Undo         - restores the world state saved before the last edit.
  * Style bank   - spring/autumn/winter/ink/neon decoders trained by scripts/style_bank.py on many self-generated
                   towns (falls back to the one-town season decoders of scripts/season_walk.py), switched in place.
  * Pin background - every remembered background cell is held to memory (first crisp latent, EMA 0), so only the
                   player and unseen areas are generated; reduces the warping around the character.

Binds 127.0.0.1 by default; open it through an SSH tunnel:
  python ui/play_server.py --port 7860
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

import torch
import uvicorn
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import server as S  # the team server: its routes, engine global and recording state are reused as-is
from src.global_restyler import StyleDecoderSession
from src.region_edit import region_edit
from src.world_engine import WorldEditEngine

app = S.app
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]

SEASONS = {"spring": "Spring blossoms", "autumn": "Autumn maples", "winter": "Winter snow", "ink": "Ink wash",
           "neon": "Neon night"}
state = {"pin_bg": True, "undo": [], "season_sd": {}}


# ---------------------------------------------------------------- engine patches
def _query_pinned_bg(m):
    y0, x0 = m.cam_y, m.cam_x
    z = m.canvas[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w].clone()
    keep = ((m.valid[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w] > 0.5)
            | m.pinned[:, y0:y0 + m.latent_h, x0:x0 + m.latent_w]).to(m.dtype)
    p0, q0, p1, q1 = m._player_box_in_viewport(pad=0)
    keep[:, p0:p1, q0:q1] = 0
    z[:, p0:p1, q0:q1] = 0
    return z.unsqueeze(0), keep.unsqueeze(0)


def _register_seasons(engine):
    for k, (dec, pq, hd) in state["season_sd"].items():
        name = SEASONS.get(k, k)
        engine.restyler.sessions[name] = StyleDecoderSession(style_prompt=name, seed=42, decoder_sd=dec, post_quant_sd=pq,
                                                             hd_head_sd=hd, switch_sec=0.0, num_teacher_tiles=0)


def install_patches(engine):
    m = engine.memory
    _wo, _fs, _reset = m.write_observation, engine._fast_sample, engine.reset

    def write_observation(z, rgb_frame=None, ema_alpha=0.1):
        return _wo(z, rgb_frame, ema_alpha=0.0 if state["pin_bg"] else ema_alpha)

    def fast_sample(*args, z_pinned=None, m_pinned=None, **kw):
        has_mem = kw.get("has_mem_flag", args[5] if len(args) > 5 else 0)
        if state["pin_bg"] and has_mem:
            z_pinned, m_pinned = _query_pinned_bg(m)
        return _fs(*args, z_pinned=z_pinned, m_pinned=m_pinned, **kw)

    def reset(seed: int = 42, use_memory: bool = True):
        state["undo"].clear()
        res = _reset(seed, use_memory)
        _register_seasons(engine)  # reset() clears the restyler sessions
        return res

    m.write_observation, engine._fast_sample, engine.reset = write_observation, fast_sample, reset


def _snapshot(engine):
    m = engine.memory
    return dict(hist=[h.clone() for h in engine.hist], canvas=m.canvas.clone(), valid=m.valid.clone(),
                pinned=m.pinned.clone(), edits=list(m.edits))


def _restore(engine, s):
    m = engine.memory
    engine.hist = [h.clone() for h in s["hist"]]
    m.canvas.copy_(s["canvas"]); m.valid.copy_(s["valid"]); m.pinned.copy_(s["pinned"])
    m.edits = list(s["edits"])


def _push_undo(engine):
    state["undo"].append(_snapshot(engine))
    del state["undo"][:-8]


def _edits_payload(engine):
    return [{"id": e.edit_id, "prompt": e.prompt, "target": e.target_desc} for e in engine.memory.edits]


def _record(frame, n):
    if S.recording_active:
        for _ in range(n):
            S.recorded_frames.append(frame.copy())


# ---------------------------------------------------------------- routes
@app.get("/")
async def play_index():
    return FileResponse(str(ROOT / "ui" / "play.html"))


class RegionReq(BaseModel):
    prompt: str
    box: List[int]
    seed: int = 42
    steps: int = 16


class Edit2Req(BaseModel):
    prompt: str
    seed: int = 42
    override_box: Optional[List[int]] = None
    fast: bool = True


class SeasonReq(BaseModel):
    key: str


@app.post("/api/region_edit")
async def api_region_edit(req: RegionReq):
    async with S.engine_lock:
        e = S.engine

        def run():
            _push_undo(e)
            return region_edit(e, req.prompt, tuple(req.box), seed=req.seed, num_steps=req.steps)

        res = await asyncio.to_thread(run)
        _record(res["frame"], 8)
        return JSONResponse({"frame": S.encode_frame_b64(res["frame"]), "canon_frame": S.encode_frame_b64(res["edited_canon"]),
                             "total_sec": res["total_sec"], "target": res["target"], "box_px": list(res["box"]),
                             "active_style": e.restyler.active_style, "edits": _edits_payload(e)})


@app.post("/api/edit2")
async def api_edit2(req: Edit2Req):
    async with S.engine_lock:
        e = S.engine
        box = tuple(req.override_box) if req.override_box and len(req.override_box) == 4 else None

        def run():
            _push_undo(e)
            orig = e.editor.edit_object
            if req.fast:
                e.editor.edit_object = lambda *a, **kw: orig(*a, num_candidates=1, num_steps=14, **kw)
            try:
                return e.edit_object(req.prompt, req.seed, box)
            finally:
                e.editor.edit_object = orig

        res = await asyncio.to_thread(run)
        _record(res["frame"], 8)
        return JSONResponse({"frame": S.encode_frame_b64(res["frame"]), "canon_frame": S.encode_frame_b64(res["canon_frame"]),
                             "total_sec": res["total_sec"], "target": res["target_desc"], "box_px": list(res["box_px"]),
                             "loc_method": res["loc_method"], "active_style": res["active_style"], "edits": _edits_payload(e)})


@app.post("/api/undo")
async def api_undo():
    async with S.engine_lock:
        e = S.engine
        if not state["undo"]:
            return JSONResponse({"ok": False, "edits": _edits_payload(e)})

        def run():
            _restore(e, state["undo"].pop())
            fr = e._decode_active(e.hist[0])
            e.current_display_rgb = fr
            return fr

        fr = await asyncio.to_thread(run)
        return JSONResponse({"ok": True, "frame": S.encode_frame_b64(fr), "active_style": e.restyler.active_style,
                             "edits": _edits_payload(e), "left": len(state["undo"])})


@app.post("/api/season")
async def api_season(req: SeasonReq):
    async with S.engine_lock:
        e = S.engine
        if req.key != "pixel" and SEASONS.get(req.key) not in e.restyler.sessions:
            return JSONResponse({"ok": False, "error": "season decoders not loaded"})

        def run():
            e.restyler.active_style = None if req.key == "pixel" else SEASONS[req.key]
            e._activate_active_style_decoder()
            fr = e._decode_active(e.hist[0])
            e.current_display_rgb = fr
            return fr

        fr = await asyncio.to_thread(run)
        _record(fr, 4)
        return JSONResponse({"ok": True, "frame": S.encode_frame_b64(fr), "active_style": e.restyler.active_style})


@app.post("/api/pin_bg")
async def api_pin_bg():
    async with S.engine_lock:
        state["pin_bg"] = not state["pin_bg"]
        return JSONResponse({"pin_bg": state["pin_bg"]})


@app.get("/api/play_state")
async def api_play_state():
    return JSONResponse({"pin_bg": state["pin_bg"], "seasons": [k for k in SEASONS if k in state["season_sd"]]})


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--seasons", default="outputs/style_bank/decoders/bank_H.pt")
    ap.add_argument("--pin_bg", type=int, default=1)
    ap.add_argument("--warm_editors", type=int, default=1)
    a = ap.parse_args()

    print("Loading WorldEditEngine...", flush=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    S.engine = engine
    state["pin_bg"] = bool(a.pin_bg)
    sp = a.seasons if os.path.isabs(a.seasons) else str(ROOT / a.seasons)
    for fb in ("outputs/style_bank/decoders/bank_F.pt", "outputs/season_walk5/season_decoders.pt"):
        if not os.path.exists(sp):
            sp = str(ROOT / fb)
    if os.path.exists(sp):
        state["season_sd"] = torch.load(sp, map_location="cpu")
        print(f"Style decoders from {sp}: {list(state['season_sd'])}", flush=True)
    install_patches(engine)
    engine.reset(seed=42)
    if a.warm_editors:  # load SDXL + LoRA + detectors now so the first edit on the page is fast
        print("Warming up the editors...", flush=True)
        s = _snapshot(engine)
        region_edit(engine, "a big oak tree", (160, 160, 198, 204), seed=42, num_steps=4)
        _restore(engine, s)
        orig = engine.editor.edit_object
        engine.editor.edit_object = lambda *ar, **kw: orig(*ar, num_candidates=1, num_steps=4, **kw)
        engine.edit_object("pumpkin", 42, (160, 160, 198, 204))
        engine.editor.edit_object = orig
        engine.reset(seed=42)
    print(f"WorldEdit play UI ready on http://{a.host}:{a.port}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
