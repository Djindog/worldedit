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
import os
import time
from typing import List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from src.world_engine import GalleryBlocked, WorldEditEngine
from src.gallery_world import ART_DIR
from ui.record_popup import PopupRecorder

from src.paths import project_path

app = FastAPI(title="CreativeGen — WorldEdit Interactive Console")
engine: Optional[WorldEditEngine] = None
engine_lock = asyncio.Lock()

# Recording state
recording_active = False
recorded_frames: List[np.ndarray] = []
popup_rec = PopupRecorder()      # F-key viewer drawn into recordings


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


class EditReq(BaseModel):
    prompt: str
    seed: int = 42
    override_box: Optional[List[int]] = None
    edit_mode: str = "auto"


def resolve_edit_request(
    prompt: str, override_box: Optional[List[int]], edit_mode: str = "auto",
) -> Tuple[str, Optional[Tuple[int, int, int, int]], str]:
    """Resolve a prompt prefix, requested mode and optional viewport box."""
    box = None
    if override_box is not None:
        if len(override_box) != 4:
            raise ValueError("box must contain four coordinates")
        box = tuple(override_box)

    clean_prompt = prompt.strip()
    prefix, sep, remainder = clean_prompt.partition(":")
    prefixes = {"hq": "object", "object": "object", "region": "region"}
    if sep and prefix.lower() in prefixes:
        clean_prompt = remainder.strip()
        edit_mode = prefixes[prefix.lower()]
    if edit_mode == "auto":
        edit_mode = "region" if box is not None else "object"
    if edit_mode not in ("region", "object"):
        raise ValueError(f"Unknown edit mode: {edit_mode}")
    if edit_mode == "region" and box is None:
        raise ValueError("box coordinates are required for region edit mode")
    if not clean_prompt:
        raise ValueError("An edit prompt is required.")
    return clean_prompt, box, edit_mode


class StyleReq(BaseModel):
    prompt: str
    seed: int = 42
    strength: float = 0.72


class ArchReq(BaseModel):
    prompt: str
    seed: int = 42


class MemModeReq(BaseModel):
    mode: str = "soft_worldmem"


@app.get("/")
async def index():
    return FileResponse(project_path("ui/index.html"), headers={
        "Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache",
    })


def _reset_and_encode(req: ResetReq):
    res = engine.reset(req.seed, req.use_memory)
    if recording_active:
        recorded_frames.append(res["frame"].copy())
    frame = encode_frame_b64(res["frame"])
    return {
        "frame": frame,
        "canon_frame": frame if res["canon_frame"] is res["frame"] else encode_frame_b64(res["canon_frame"]),
        "latency_ms": res["latency_ms"],
        "fps": res["fps"],
        "cam_pos": list(res["cam_pos"]),
        "active_arch": res.get("active_arch", "original"),
        "active_style": res["active_style"],
        "worldmem_attn": res.get("worldmem_attn", False),
        "use_memory": req.use_memory,
        "edits": [],
        "strategy_c": engine.use_strategy_c,
        "stage1_mode": engine.stage1_mode,
        "memory_mode": engine.memory_mode,
    }


async def _reset_payload(req: ResetReq):
    async with engine_lock:
        return await asyncio.to_thread(_reset_and_encode, req)


def _step_and_encode(req: StepReq):
    res = engine.step(int(req.action), bool(req.show_canon))
    if recording_active:
        recorded_frames.append(res["frame"].copy())
    payload = {
        "frame": encode_frame_b64(res["frame"]),
        "latency_ms": res["latency_ms"],
        "fps": res["fps"],
        "cam_pos": list(res["cam_pos"]),
        "moved": res["moved"],
        "stage1_mode": engine.stage1_mode,
        "active_arch": res.get("active_arch", "original"),
        "active_style": res["active_style"],
        "num_edits": res["num_edits"],
        "inside_gallery": res.get("inside_gallery", False),
        "gallery_event": res.get("gallery_event"),
        "can_look": res.get("can_look", False),
        "at_exit": res.get("at_exit", False),
    }
    if res.get("gallery_event") and res.get("canon_frame") is not None:
        payload["canon_frame"] = encode_frame_b64(res["canon_frame"])
    if req.show_canon and res["canon_frame"] is not None:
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


@app.post("/api/edit")
async def api_edit(req: EditReq):
    async with engine_lock:
        try:
            prompt, box, mode = resolve_edit_request(req.prompt, req.override_box, req.edit_mode)
            res = await asyncio.to_thread(engine.edit_object, prompt, req.seed, box, edit_mode=mode)
        except GalleryBlocked as exc:
            return JSONResponse({"error": str(exc), "gallery_blocked": True}, status_code=409)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if recording_active:
            for _ in range(8):
                recorded_frames.append(res["frame"].copy())
        return JSONResponse(
            {
                "frame": encode_frame_b64(res["frame"]),
                "canon_frame": encode_frame_b64(res["canon_frame"]),
                "edit_id": res["edit_id"],
                "source_query": res["source_query"],
                "target_desc": res["target_desc"],
                "loc_method": res["loc_method"],
                "region_mode": res.get("region_mode"),
                "box_px": list(res["box_px"]),
                "total_sec": res["total_sec"],
                "active_style": res["active_style"],
                "edits": [
                    {"id": e.edit_id, "prompt": e.prompt, "target": e.target_desc}
                    for e in engine.memory.edits
                ],
            }
        )


@app.post("/api/arch")
async def api_arch(req: ArchReq):
    """Apply a preset or free-text architecture to the current world."""
    async with engine_lock:
        try:
            res = await asyncio.to_thread(engine.set_world_architecture, req.prompt, req.seed)
        except GalleryBlocked as exc:
            return JSONResponse({"error": str(exc), "gallery_blocked": True}, status_code=409)
        engine.journey.observe(engine, res["frame"], res.get("canon_frame"), force=f"Knob 1 전환: {res['active_arch']}")
        if recording_active:
            for _ in range(10):
                recorded_frames.append(res["frame"].copy())
        return JSONResponse(
            {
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
    async with engine_lock:
        try:
            res = await asyncio.to_thread(engine.set_global_style, req.prompt, req.seed, req.strength)
        except GalleryBlocked as exc:
            return JSONResponse({"error": str(exc), "gallery_blocked": True}, status_code=409)
        engine.journey.observe(engine, res["frame"], res.get("canon_frame"), force=f"Knob 2 전환: {req.prompt[:40]}")
        if recording_active:
            for _ in range(10):
                recorded_frames.append(res["frame"].copy())
        return JSONResponse(
            {
                "frame": encode_frame_b64(res["frame"]),
                "canon_frame": encode_frame_b64(res["canon_frame"]),
                "active_arch": res.get("active_arch", engine.active_arch),
                "active_style": res["active_style"],
                "switch_sec": res["switch_sec"],
                "reused": res.get("reused", False),
            }
        )


@app.post("/api/gallery/enter")
async def api_gallery_enter(req: ResetReq):
    """E key: enter the cozy gallery through the 'M' building door."""
    async with engine_lock:
        try:
            res = await asyncio.to_thread(engine.enter_gallery, False)
        except (GalleryBlocked, RuntimeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return JSONResponse({"frame": encode_frame_b64(res["frame"]), "inside_gallery": True, "gallery_event": "enter",
                             "latency_ms": res["latency_ms"], "cam_pos": list(res["cam_pos"]),
                             "active_arch": res["active_arch"], "active_style": None, "can_look": False})


@app.get("/api/gallery/look")
async def api_gallery_look():
    """F key: the artwork in front of the player, shown by the hard-coded viewer (not generated)."""
    async with engine_lock:
        if not engine.gallery.inside:
            return JSONResponse({"error": "갤러리 안에서만 감상할 수 있습니다."}, status_code=409)
        art = engine.gallery.look()
        if art is None:
            return JSONResponse({"error": "작품 바로 앞(액자 아래)에 서서 감상 키(F)를 눌러 주세요."}, status_code=404)
        rgb = art.pop("rgb")
        if art["kind"] == "journey" and rgb.shape[0] < 512:      # crisp nearest upscale of our own frame
            rgb = cv2.resize(rgb, (rgb.shape[1] * 2, rgb.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        # works: the original file itself (image or video); journey / placeholders: the stored frame
        art["image"] = None if art.get("media") else encode_frame_b64(rgb, 95)
        if recording_active:
            recorded_frames.extend(popup_rec.close())             # viewer re-opened without a close
            media = art.get("media")
            media_path = os.path.join(ART_DIR, media[len("/gallery_art/"):]) if media else None
            popup_rec.open(art, rgb, media_path, recorded_frames[-1] if recorded_frames else None)
        return JSONResponse(art)


@app.post("/api/gallery/look_close")
async def api_gallery_look_close():
    """Viewer closed: while recording, append the frames that show the viewer for as long as it was open."""
    async with engine_lock:
        frames = popup_rec.close()
        if recording_active:
            recorded_frames.extend(frames)
        return JSONResponse({"frames": len(frames)})


@app.get("/api/gallery/state")
async def api_gallery_state():
    g = engine.gallery
    return JSONResponse({"available": g.available(), "inside": g.inside, "journey_snapshots": len(engine.journey.items),
                         "mode": g.mode})


@app.get("/gallery_art/{path:path}")
async def gallery_art(path: str):
    full = os.path.realpath(os.path.join(ART_DIR, path))
    if not full.startswith(os.path.realpath(ART_DIR) + os.sep) or not os.path.isfile(full):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(full)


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
        recording_active = True
        recorded_frames = []
        popup_rec.state = None
        if engine.current_display_rgb is not None:
            recorded_frames.append(engine.current_display_rgb.copy())
    return JSONResponse({"recording": True})


@app.post("/api/record/stop")
async def api_record_stop():
    global recording_active, recorded_frames
    async with engine_lock:
        recording_active = False
        recorded_frames.extend(popup_rec.close())
        if not recorded_frames:
            return JSONResponse({"recording": False, "path": None, "frames": 0})
        out_dir = project_path('outputs/recordings')
        os.makedirs(out_dir, exist_ok=True)
        ts = int(time.time())
        out_path = os.path.join(out_dir, f"worldedit_session_{ts}.mp4")
        # Ensure consistent resolution if recording spanned canonical 384x256 and HD 768x512 style
        max_h = max(f.shape[0] for f in recorded_frames)
        max_w = max(f.shape[1] for f in recorded_frames)
        norm_frames = [
            f if (f.shape[0] == max_h and f.shape[1] == max_w)
            else cv2.resize(f, (max_w, max_h), interpolation=cv2.INTER_NEAREST)
            for f in recorded_frames
        ]
        imageio.mimsave(out_path, norm_frames, fps=15)
        n = len(norm_frames)
        recorded_frames = []
        return JSONResponse({"recording": False, "path": out_path, "frames": n})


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
