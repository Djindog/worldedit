"""Interactive FastAPI + WebSocket (+ HTTP fallback) server for CreativeGen — WorldEdit.

All heavy GPU calls run inside `asyncio.to_thread` so the event loop & WebSocket heartbeats
never freeze during Phase 2 edits or Phase 3 style switches.

Launch:
  python ui/server.py --port 7860
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import asyncio
import base64
import logging
from itertools import count
import time
from uuid import uuid4
from typing import List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.world_engine import WorldEditEngine
from src.gallery_world import ART_DIR, BLOCKED_MSG, is_mart_door
from ui.record_popup import PopupRecorder
from src.region_edit import capture_region_view, prepare_region_edit, finish_region_edit, region_prompt

from src.paths import project_path

app = FastAPI(title="CreativeGen — WorldEdit Interactive Console")
app.mount("/studio", StaticFiles(directory=project_path("ui/studio")), name="studio")
app.mount("/gallery_art/works", StaticFiles(directory=str(Path(ART_DIR) / "works")), name="gallery_art")
popup_recorder = PopupRecorder()
engine: Optional[WorldEditEngine] = None
engine_lock = asyncio.Lock()
surface_lock = asyncio.Lock()
frame_ids = count(time.time_ns() // 1000)
job_ids = count(1)
region_jobs = {}
pending_region_job = None


# Recording state
recording_active = False
recorded_frames: List[np.ndarray] = []


def encode_frame_b64(rgb: np.ndarray, quality: int = 96) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality,
              cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", bgr, params)
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


class ResetReq(BaseModel):
    seed: int = 42
    use_memory: bool = True


class StepReq(BaseModel):
    action: int = 0
    show_canon: bool = False


class GalleryBoundsReq(BaseModel):
    enabled: bool


class EditReq(BaseModel):
    prompt: str
    seed: int = 42
    override_box: Optional[List[int]] = None
    edit_mode: str = "region"
    background: bool = False
    camera: Optional[Tuple[int, int]] = None
    architecture: Optional[str] = None


def resolve_edit_request(prompt: str, override_box: Optional[List[int]], edit_mode: str = "region"):
    if edit_mode not in ("region", "auto"):
        raise ValueError("Only region editing is supported. Select a box.")
    clean = region_prompt(prompt)
    if override_box is None or len(override_box) != 4:
        raise ValueError("Select a box with four coordinates before applying the edit.")
    return clean, tuple(override_box)


class StyleReq(BaseModel):
    prompt: str
    seed: int = 42
    strength: float = 0.72


class ArchReq(BaseModel):
    prompt: str
    seed: int = 42


class MemModeReq(BaseModel):
    mode: str = "soft_worldmem"


@app.get("/classic")
@app.get("/")
async def index(request: Request):
    page = "classic.html" if request.url.path == "/classic" else "index.html"
    return FileResponse(project_path(f"ui/{page}"), headers={
        "Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache",
    })


def _edit_list():
    return [{"id": e.edit_id, "prompt": e.prompt, "target": e.target_desc} for e in engine.memory.edits]


def _inside_gallery():
    gallery = getattr(engine, "gallery", None)
    return gallery is not None and gallery.inside


def _can_enter_gallery(canon):
    if engine.gallery.inside or not engine.gallery.available():
        return False
    if canon is None:
        return None
    return is_mart_door(canon, engine.memory.player_vx, engine.memory.player_vy, loose=True)


def _gallery_fields(canon):
    g = engine.gallery
    return {"inside_gallery": g.inside, "can_look": g.inside and g.looking_at() is not None,
            "can_enter_gallery": _can_enter_gallery(canon),
            "at_exit": g.inside and g.at_exit(), "gallery_clamp": g.clamp}


def _state_payload(show_canon: bool = False):
    style = engine.restyler.active_style
    payload = {
        "frame_id": next(frame_ids),
        "frame": encode_frame_b64(engine.current_display_rgb),
        "cam_pos": [engine.memory.cam_x, engine.memory.cam_y],
        "active_arch": engine.active_arch,
        "active_style": style.split("::")[-1] if style else None,
        "seed": engine.world_seed,
        "use_memory": engine.use_memory,
        "strategy_c": engine.use_strategy_c,
        "stage1_mode": engine.stage1_mode,
        "memory_mode": engine.memory_mode,
        "edits": _edit_list(),
        "recording": recording_active,
        "pending_job": pending_region_job,
    }
    canon = None if _inside_gallery() else engine._decode_canonical(engine.hist[0])
    payload.update(_gallery_fields(canon))
    if _inside_gallery():
        mem = engine.gallery.memory
        payload.update(cam_pos=[mem.cam_x, mem.cam_y], active_arch="Museum", active_style=None,
                       stage1_mode="gallery_ncc_no_odom")
    if show_canon:
        payload["canon_frame"] = (payload["frame"] if _inside_gallery()
                                  else encode_frame_b64(canon))
    return payload


@app.get("/api/state")
async def api_state(show_canon: bool = False):
    async with engine_lock:
        return JSONResponse(await asyncio.to_thread(_state_payload, show_canon), headers={"Cache-Control": "no-store"})


def _reset_and_encode(req: ResetReq):
    global pending_region_job
    if recording_active:
        recorded_frames.extend(popup_recorder.close())
    res = engine.reset(req.seed, req.use_memory)
    pending_region_job = None
    if recording_active:
        recorded_frames.append(res["frame"].copy())
    frame = encode_frame_b64(res["frame"])
    return {
        "frame_id": next(frame_ids),
        "frame": frame,
        "canon_frame": frame if res["canon_frame"] is res["frame"] else encode_frame_b64(res["canon_frame"]),
        "latency_ms": res["latency_ms"],
        "fps": res["fps"],
        "cam_pos": list(res["cam_pos"]),
        "active_arch": res.get("active_arch", "original"),
        "active_style": res["active_style"],
        "worldmem_attn": res.get("worldmem_attn", False),
        "seed": engine.world_seed,
        "recording": recording_active,
        "use_memory": req.use_memory,
        "edits": [],
        **_gallery_fields(res["canon_frame"]),
        "strategy_c": engine.use_strategy_c,
        "stage1_mode": engine.stage1_mode,
        "memory_mode": engine.memory_mode,
    }


async def _reset_payload(req: ResetReq):
    async with engine_lock:
        return await asyncio.to_thread(_reset_and_encode, req)


def _step_and_encode(req: StepReq):
    res = engine.step(int(req.action), bool(req.show_canon), allow_entry=pending_region_job is None)
    return _movement_payload(res, req.show_canon)


def _movement_payload(res, show_canon):
    if recording_active:
        recorded_frames.append(res["frame"].copy())
    payload = {
        "frame_id": next(frame_ids),
        "frame": encode_frame_b64(res["frame"]),
        "latency_ms": res["latency_ms"],
        "fps": res["fps"],
        "cam_pos": list(res["cam_pos"]),
        "moved": res["moved"],
        "stage1_mode": res.get("stage1_mode", engine.stage1_mode),
        **_gallery_fields(res["canon_frame"]),
        "gallery_event": res.get("gallery_event"),
        "active_arch": res.get("active_arch", "original"),
        "active_style": res["active_style"],
        "num_edits": res["num_edits"],
    }
    if (show_canon or res.get("gallery_event")) and res["canon_frame"] is not None:
        payload["canon_frame"] = (payload["frame"] if res["canon_frame"] is res["frame"]
                                  else encode_frame_b64(res["canon_frame"]))
    return payload


async def _step_payload(req: StepReq):
    async with engine_lock:
        return await asyncio.to_thread(_step_and_encode, req)


@app.post("/api/reset")
async def api_reset(req: ResetReq):
    return JSONResponse(await _reset_payload(req))


@app.post("/api/step")
async def api_step(req: StepReq):
    return JSONResponse(await _step_payload(req))


@app.post("/api/gallery/enter")
async def gallery_enter():
    async with engine_lock:
        if surface_lock.locked():
            return JSONResponse({"error": "Finish the current edit before entering the museum."}, status_code=409)
        if not engine.gallery.available():
            return JSONResponse({"error": "Install the v0.2.2 museum checkpoint to enter."}, status_code=503)
        try:
            res = await asyncio.to_thread(engine.enter_gallery)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse(_movement_payload(res, True))


@app.get("/api/gallery/entry-hint")
async def gallery_entry_hint():
    # Styled walks can omit the canonical frame. Studio asks once movement settles
    # instead of swapping decoders and checking the door on every styled step.
    async with engine_lock:
        if _inside_gallery() or not engine.gallery.available():
            return {"can_enter_gallery": False}
        canon = await asyncio.to_thread(engine._decode_canonical, engine.hist[0])
        return {"can_enter_gallery": _can_enter_gallery(canon)}


@app.get("/api/gallery/look")
async def gallery_look():
    async with engine_lock:
        if not _inside_gallery():
            return JSONResponse({"error": "Enter the museum to view its artworks."}, status_code=409)
        art = engine.gallery.look()
        if art is None:
            return JSONResponse({"error": "Walk up to a picture frame to view its artwork."}, status_code=404)
        rgb = art.pop("rgb")
        media = art.get("media")
        art["image"] = None if media else encode_frame_b64(rgb)
        if recording_active:
            recorded_frames.extend(await asyncio.to_thread(popup_recorder.close))
            path = str(Path(ART_DIR) / media.removeprefix("/gallery_art/")) if media else None
            popup_recorder.open(art, rgb, path, engine.current_display_rgb)
        return JSONResponse(art, headers={"Cache-Control": "no-store"})


@app.post("/api/gallery/bounds")
async def gallery_bounds(req: GalleryBoundsReq):
    async with engine_lock:
        if not _inside_gallery():
            return JSONResponse({"error": "Enter the museum to adjust its movement assist."}, status_code=409)
        engine.gallery.clamp = req.enabled
        return {"enabled": req.enabled}


@app.post("/api/gallery/look_close")
async def gallery_look_close():
    async with engine_lock:
        if recording_active:
            recorded_frames.extend(await asyncio.to_thread(popup_recorder.close))
        return {"closed": True}


def _edit_response(res):
    if recording_active:
        for _ in range(8):
            recorded_frames.append(res["frame"].copy())
    return JSONResponse(
        {
            "frame_id": next(frame_ids),
            "frame": encode_frame_b64(res["frame"]),
            "canon_frame": encode_frame_b64(res["canon_frame"]),
            **({"cam_pos": res["cam_pos"]} if "cam_pos" in res else {}),
            "edit_id": res["edit_id"],
            "source_query": res["source_query"],
            "target_desc": res["target_desc"],
            "loc_method": res["loc_method"],
            "region_mode": res.get("region_mode"),
            "box_px": list(res["box_px"]),
            "total_sec": res["total_sec"],
            "active_style": res["active_style"],
            "edits": _edit_list(),
        }
    )


async def _background_region(view, prompt, box, seed):
    global pending_region_job
    try:
        prepared = await asyncio.to_thread(prepare_region_edit, engine, view, prompt, box, seed,
                                           background=True)
        async with engine_lock:
            if engine.memory.edits is not view.session_edits:
                return JSONResponse({"error": "World reset. The pending edit was discarded."}, status_code=409)
            res = await asyncio.to_thread(finish_region_edit, engine, view, prepared, prompt, seed)
            res["cam_pos"] = (engine.memory.cam_x, engine.memory.cam_y)
            return _edit_response(res)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        logging.getLogger(__name__).exception("Background region edit failed")
        return JSONResponse({"error": "Region generation failed. See the server log."}, status_code=500)
    finally:
        pending_region_job = None
        surface_lock.release()


@app.post("/api/edit")
async def api_edit(req: EditReq):
    global pending_region_job
    try:
        prompt, box = resolve_edit_request(req.prompt, req.override_box, req.edit_mode)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if not req.background or not engine.use_strategy_c:
        async with surface_lock, engine_lock:
            if _inside_gallery():
                return JSONResponse({"error": BLOCKED_MSG}, status_code=409)
            try:
                res = await asyncio.to_thread(engine.edit_region, prompt, box, req.seed)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            return _edit_response(res)

    # Own the editor from capture through commit. Movement uses only engine_lock.
    if surface_lock.locked():
        return JSONResponse({"error": "Another surface change is in progress."}, status_code=409)
    await surface_lock.acquire()
    try:
        async with engine_lock:
            if _inside_gallery():
                surface_lock.release()
                return JSONResponse({"error": BLOCKED_MSG}, status_code=409)
            wrong_camera = req.camera is not None and req.camera != (engine.memory.cam_x, engine.memory.cam_y)
            wrong_arch = req.architecture is not None and req.architecture != engine.active_arch
            if wrong_camera or wrong_arch:
                surface_lock.release()
                return JSONResponse({"error": "The view moved. Select the region again."}, status_code=409)
            view = await asyncio.to_thread(capture_region_view, engine)
            task = asyncio.create_task(_background_region(view, prompt, box, req.seed))
    except BaseException:
        surface_lock.release()
        raise

    job = next(job_ids)
    pending_region_job = job
    region_jobs[job] = task
    for previous in list(region_jobs)[:-8]:
        if region_jobs[previous].done():
            del region_jobs[previous]
    return JSONResponse({"job": job}, status_code=202)


@app.get("/api/edit/{job}")
async def region_result(job: int):
    task = region_jobs.get(job)
    if task is None:
        return JSONResponse({"error": "Edit result expired."}, status_code=404)
    return await asyncio.shield(task)


@app.post("/api/arch")
async def api_arch(req: ArchReq):
    """Apply a preset or free-text architecture to the current world."""
    async with surface_lock, engine_lock:
        if _inside_gallery():
            return JSONResponse({"error": BLOCKED_MSG}, status_code=409)
        res = await asyncio.to_thread(engine.set_world_architecture, req.prompt, req.seed)
        engine.journey.observe(engine, res["frame"], res.get("canon_frame"), force="Architecture changed")
        if recording_active:
            for _ in range(10):
                recorded_frames.append(res["frame"].copy())
        return JSONResponse(
            {
                "frame_id": next(frame_ids),
                "frame": encode_frame_b64(res["frame"]),
                "canon_frame": encode_frame_b64(res["canon_frame"]),
                "mode": res.get("mode", "legacy"),
                "reused": res.get("reused", False),
                "active_arch": res["active_arch"],
                "active_style": res["active_style"],
                "switch_sec": res["switch_sec"],
            }
        )


@app.post("/api/style")
async def api_style(req: StyleReq):
    async with surface_lock, engine_lock:
        if _inside_gallery():
            return JSONResponse({"error": BLOCKED_MSG}, status_code=409)
        res = await asyncio.to_thread(engine.set_global_style, req.prompt, req.seed, req.strength)
        engine.journey.observe(engine, res["frame"], res.get("canon_frame"), force="Medium changed")
        if recording_active:
            for _ in range(10):
                recorded_frames.append(res["frame"].copy())
        return JSONResponse(
            {
                "frame_id": next(frame_ids),
                "frame": encode_frame_b64(res["frame"]),
                "canon_frame": encode_frame_b64(res["canon_frame"]),
                "active_arch": res.get("active_arch", engine.active_arch),
                "active_style": res["active_style"],
                "switch_sec": res["switch_sec"],
                "reused": res.get("reused", False),
            }
        )


@app.post("/api/toggle_memory")
async def api_toggle_memory():
    async with engine_lock:
        engine.use_memory = not engine.use_memory
        return JSONResponse({"use_memory": engine.use_memory, "memory_mode": engine.memory_mode})


@app.post("/api/memory_mode")
async def api_memory_mode(req: MemModeReq):
    """Switch live memory guidance mode: 'soft_worldmem' | 'cross_attn_only' | 'hard_repaint'."""
    valid = ("soft_worldmem", "cross_attn_only", "hard_repaint")
    mode = req.mode if req.mode in valid else "soft_worldmem"
    async with engine_lock:
        if not engine.use_strategy_c:
            engine.memory_mode = mode
        return JSONResponse({"memory_mode": engine.memory_mode, "use_memory": engine.use_memory})


@app.post("/api/record/start")
async def api_record_start():
    global recording_active, recorded_frames
    async with engine_lock:
        if not recording_active:
            recorded_frames = []
            popup_recorder.state = None
            recording_active = True
            if engine.current_display_rgb is not None:
                recorded_frames.append(engine.current_display_rgb.copy())
    return JSONResponse({"recording": True})


def _save_recording(frames):
    directory = Path(project_path("outputs/recordings"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"worldedit_session_{uuid4().hex}.mp4"
    height = max(f.shape[0] for f in frames)
    width = max(f.shape[1] for f in frames)
    try:
        with imageio.get_writer(path, fps=15) as writer:
            for frame in frames:
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_NEAREST)
                writer.append_data(frame)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path)


@app.post("/api/record/stop")
async def api_record_stop():
    global recording_active, recorded_frames
    async with engine_lock:
        if recording_active:
            recorded_frames.extend(await asyncio.to_thread(popup_recorder.close))
        if not recorded_frames:
            recording_active = False
            return JSONResponse({"recording": False, "path": None, "frames": 0})
        recording_active = False
        frames, recorded_frames = recorded_frames, []
        empty_buffer = recorded_frames
    try:
        path = await asyncio.to_thread(_save_recording, frames)
    except Exception:
        async with engine_lock:
            if recorded_frames is empty_buffer:
                recorded_frames = frames
                recording_active = True
        raise
    return JSONResponse({"recording": False, "path": path, "frames": len(frames)})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "reset":
                payload = await _reset_payload(ResetReq(**msg))
            else:
                payload = await _step_payload(StepReq(**msg))
            await ws.send_json(payload)
    except WebSocketDisconnect:
        pass


def main() -> None:
    global engine
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    print("Loading WorldEditEngine (Phases 1 + 2 + 3)...")
    engine = WorldEditEngine(compile_fast_path=(not args.no_compile), num_steps=args.steps)
    print("Warming up compiled CUDA graphs...")
    engine.warmup()
    engine.reset(seed=42)
    print(f"WorldEdit Interactive UI ready on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
