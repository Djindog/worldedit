"""Hands-on test server for Phase 3 Knob 2: the team UI (ui/server.py + ui/index.html) with
  * chips for the 8 presets and a few open-vocabulary prompts,
  * the style switch time measured as wall time (preset / open-vocab report 0.0 adaptation time otherwise),
  * "teacher: <prompt>" runs the old teacher adaptation path for comparison (~1 min on the shared vGPU),
  * object edits: editors loaded at start. With or without a box the team editor runs at 1 candidate x 14 steps
    (same editor, fewer samples; 6.9 s -> 3.4 s for a box at normal load). "hq: <prompt>" runs the team default
    (2 x 20); "region: <prompt>" with a box runs our region edit (src/region_edit.py: only that region, dithered seams,
    latent refinement); in the 6-case showcase it looked better only for the long thin box.
  * src/world_fixes.py camera lock (the camera always follows the player; fixes the off-centre / doubled player),
  * src/interiors.py: walk up into a door, or press E, to enter a generated room; walk down at its door, or E, to leave.
    The next new building can be forced to a museum (UI selector, or an edit naming a museum above the door); in the
    museum, F shows the painting the player stands under at full size.

Test-only, not part of the branch. Binds 127.0.0.1; open it through an SSH tunnel:
  python ui/play_p3.py --port 7860
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

import base64

import cv2
import torch
import uvicorn
from fastapi.responses import HTMLResponse

import server as S
from src import world_fixes
from src.interiors import Interiors
from src.paths import project_path
from src.region_edit import region_edit
from src.world_engine import WorldEditEngine

app = S.app
app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/"]

PRESETS = ["watercolor", "oil", "clay", "ink", "spring", "autumn", "winter", "neon"]
OPEN_VOCAB = ["pointillism painting", "stained glass window", "pencil sketch on paper", "neon cyberpunk night",
              "snowy winter watercolor", "japanese ukiyo-e woodblock print"]


def _chips(items, prefix=""):
    return "".join(f"<span class=\"chip\" onclick=\"setStyle('{prefix}{t}')\">{t}</span>" for t in items)


def page() -> str:
    html = Path(project_path("ui/index.html")).read_text(encoding="utf-8")
    block = ('<div style="font-size:12px;margin:8px 0 4px;color:#8fe3a8">Phase 3 presets (instant, ~0.15 s)</div>'
             f'<div class="examples">{_chips(PRESETS)}</div>'
             '<div style="font-size:12px;margin:8px 0 4px;color:#8fc7e3">Open-vocab: any text (~0.3 s)</div>'
             f'<div class="examples">{_chips(OPEN_VOCAB)}</div>'
             '<div style="font-size:12px;margin:8px 0 4px;color:#e3b98f">Old team path for comparison: prefix '
             '"teacher:" (~1 min)</div>'
             f'<div class="examples">{_chips(["delicate watercolor painting"], "teacher: ")}</div>'
             '<div style="font-size:12px;margin:8px 0 4px;color:#aaa">Team examples (go to open-vocab)</div>')
    chip = html.index('<span class="chip" onclick="setStyle(')         # first style chip: insert before its row
    row = html.rindex('<div class="examples">', 0, chip)
    html = html[:row] + block + html[row:]
    html = html.replace("Adapt Style Decoder (VGG+Gram, 21 FPS)", "Apply Style (preset / open-vocab / teacher:)")
    hint = ('<div style="font-size:12px;color:#e3d38f;margin:6px 0"><label style="color:#fff"><input type="checkbox" '
            'id="roomsOn" onchange="fetch(\'/api/rooms_enabled\',{method:\'POST\',headers:{\'Content-Type\':'
            '\'application/json\'},body:JSON.stringify({enabled:this.checked})}).then(r=>r.json()).then(d=>'
            '{if(d.frame)applyStepPayload(d);log(d.note)})"> <b>Rooms (experimental)</b></label> - when on: '
            'Doors: walk up into a door or press <b>E</b> to go '
            'inside a generated room; walk down at its door or press <b>E</b> to leave. Next new building: '
            '<select id="roomKind" onchange="fetch(\'/api/room_kind\',{method:\'POST\',headers:{\'Content-Type\':'
            '\'application/json\'},body:JSON.stringify({kind:this.value})})">'
            '<option value="auto">auto (roof colour / museum edit)</option><option value="gallery">museum</option>'
            '<option value="home">home</option><option value="shop">shop</option><option value="cabin">cabin</option>'
            '<option value="lab">lab</option></select>. In the museum stand under a painting and press <b>F</b>. '
            'Edits: team editor, 1 candidate x 14 steps; prefix <b>hq:</b> for its default 2 x 20, <b>region:</b> '
            '(with a box) to change only the boxed area.</div>')
    html = html.replace('<!-- Knob 2: Global Surface Style', hint + '\n      <!-- Knob 2: Global Surface Style', 1)
    js = ("<script>window.addEventListener('keydown', async e => {"
          "if (e.code !== 'KeyE' || ['INPUT','TEXTAREA'].includes(document.activeElement.tagName)) return;"
          "e.preventDefault(); log('Door: generating / loading the room...');"
          "const d = await fetch('/api/enter', {method: 'POST'}).then(r => r.json());"
          "if (d.frame) applyStepPayload(d); log(d.note || 'done'); });"
          "window.addEventListener('keydown', async e => {"
          "const ov = document.getElementById('artView');"
          "if (ov.style.display === 'flex') { ov.style.display = 'none'; e.preventDefault(); return; }"
          "if (e.code !== 'KeyF' || ['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)) return;"
          "e.preventDefault(); const d = await fetch('/api/look', {method: 'POST'}).then(r => r.json());"
          "if (!d.image) { log(d.note); return; }"
          "document.getElementById('artImg').src = d.image; document.getElementById('artCap').textContent = d.caption;"
          "ov.style.display = 'flex'; });</script>"
          "<div id='artView' onclick=\"this.style.display='none'\" style='display:none;position:fixed;inset:0;"
          "background:rgba(8,8,12,.88);z-index:9999;flex-direction:column;align-items:center;justify-content:center'>"
          "<div style='padding:14px;background:#c9a24c;border:4px solid #5a3c18;box-shadow:0 10px 40px #000'>"
          "<img id='artImg' style='display:block;width:min(80vw,960px);image-rendering:auto'></div>"
          "<div id='artCap' style='margin-top:14px;color:#eee;font:16px sans-serif'></div>"
          "<div style='margin-top:6px;color:#999;font:12px sans-serif'>any key or click to close</div></div>")
    return html.replace("</body>", js + "</body>")


@app.get("/")
async def play_index():
    return HTMLResponse(page())


def install(engine: WorldEditEngine) -> None:
    orig, r = engine.set_global_style, engine.restyler

    def timed(style_prompt: str, seed: int = 42, strength: float = 0.72):
        p = style_prompt.strip()
        teacher = p.lower().startswith("teacher:")
        if teacher:
            p = p[len("teacher:"):].strip()
            r.sessions.pop(f"{engine.active_arch}::{p.lower()}", None)
            r.activate_style = functools.partial(type(r).activate_style, r, use_preset=False, use_openvocab=False)
        torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            res = dict(orig(p, seed, strength))
        finally:
            r.__dict__.pop("activate_style", None)
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - t, 2)
        if teacher and r.active_style:       # keep the teacher session apart from an open-vocab one of the same text
            key = f"{engine.active_arch}::teacher:{p.lower()}"
            r.sessions[key] = r.sessions.pop(r.active_style)
            r.active_style = key
            res["active_style"] = f"teacher:{p}"
        path = ("pixel" if res["active_style"] is None else "teacher" if teacher
                else "preset" if p.lower() in r.preset_paths else "cached" if res.get("reused") else "open-vocab")
        res["switch_sec"] = sec
        res["reused"] = path
        print(f"style {path:10s} {sec:6.2f} s  {p!r}", flush=True)
        return res

    engine.set_global_style = timed


FAST_EDIT = dict(num_candidates=1, num_steps=14)


@app.post("/api/rooms_enabled")
async def api_rooms_enabled(req: dict):
    """Doors / rooms / museum are experimental and off by default (demo checkbox)."""
    async with S.engine_lock:
        it = S.engine.interiors
        it.enabled = bool(req.get("enabled"))
        out = {"enabled": it.enabled, "note": "rooms on: walk up into a door or press E" if it.enabled else "rooms off"}
        if not it.enabled and it.inside is not None:
            res = await S.asyncio.to_thread(it.exit)
            out.update({"frame": S.encode_frame_b64(res["frame"]), "latency_ms": 0, "fps": 0,
                        "cam_pos": list(res["cam_pos"]), "moved": True, "active_arch": res["active_arch"],
                        "active_style": res["active_style"], "num_edits": res["num_edits"], "note": "rooms off: left the room"})
        return S.JSONResponse(out)


@app.post("/api/room_kind")
async def api_room_kind(req: dict):
    k = req.get("kind")
    S.engine.interiors.next_kind = k if k in ("gallery", "home", "shop", "cabin", "lab") else None
    return S.JSONResponse({"next_kind": S.engine.interiors.next_kind})


@app.post("/api/look")
async def api_look():
    it = S.engine.interiors
    hit = it.look()
    if hit is None:
        msg = "stand right under a painting (museum only)" if it.inside is not None else "not inside a building"
        return S.JSONResponse({"note": msg})
    rect, art = hit
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(art["img"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cap = f"{art['title']}  -  a place you walked through (memory cell {art['where'][0]}, {art['where'][1]})"
    return S.JSONResponse({"image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), "caption": cap,
                           "note": f"looking at: {art['title']}"})


@app.post("/api/enter")
async def api_enter():
    async with S.engine_lock:
        e = S.engine
        it = e.interiors
        if not it.enabled and it.inside is None:
            return S.JSONResponse({"note": "rooms are off - tick 'Rooms (experimental)' first"})

        def run():
            return it.exit() if it.inside is not None else it.enter()

        res = await S.asyncio.to_thread(run)
        note = "left the room" if it.inside is None else (
            f"inside a {'museum' if it.inside['kind'] == 'gallery' else it.inside['kind']} room "
            f"({'new' if it.last.get('made') else 'remembered'}, {it.last.get('sec')} s)"
            + (" - stand under a painting and press F" if it.inside["kind"] == "gallery" else ""))
        return S.JSONResponse({"frame": S.encode_frame_b64(res["frame"]), "latency_ms": 0, "fps": 0,
                               "cam_pos": list(res["cam_pos"]), "moved": True, "active_arch": res["active_arch"],
                               "active_style": res["active_style"], "num_edits": res["num_edits"], "note": note})


def install_edit(engine: WorldEditEngine) -> None:
    orig, ed = engine.edit_object, engine.editor

    def edit(prompt: str, seed: int = 42, override_box_px=None):
        p = prompt.strip()
        tag = next((t for t in ("hq", "team", "region") if p.lower().startswith(t + ":")), None)
        if tag:
            p = p.split(":", 1)[1].strip()
        hq = tag == "hq"
        if tag == "region" and override_box_px is not None:
            r = region_edit(engine, p, tuple(int(v) for v in override_box_px), seed=seed)
            rec = engine.memory.edits[-1]
            style = engine.restyler.active_style
            print(f"edit  region({r['mode']:7s})  {r['total_sec']:6.2f} s  {p!r}  box={override_box_px}", flush=True)
            return {"frame": r["frame"], "canon_frame": r["edited_canon"], "edit_id": rec.edit_id, "source_query": "",
                    "target_desc": r["target"], "loc_method": f"region:{r['mode']}:{r['loc']}", "box_px": r["box"],
                    "total_sec": r["total_sec"], "active_arch": engine.active_arch,
                    "active_style": None if style is None else style.split("::")[-1]}
        if not hq:
            ed.edit_object = functools.partial(type(ed).edit_object, ed, **FAST_EDIT)
        t = time.perf_counter()
        try:
            res = orig(p, seed, override_box_px)
        finally:
            ed.__dict__.pop("edit_object", None)
        print(f"edit  {'hq (2x20)' if hq else 'fast (1x14)':12s} {time.perf_counter() - t:6.2f} s  {p!r}  "
              f"box={override_box_px} loc={res.get('loc_method')}", flush=True)
        return res

    engine.edit_object = edit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    print("Loading WorldEditEngine...", flush=True)
    engine = WorldEditEngine(compile_fast_path=True, num_steps=3)
    engine.warmup()
    engine.reset(seed=42)
    S.engine = engine
    install(engine)
    install_edit(engine)
    world_fixes.install(engine, camera_lock=True, pin_bg=False)
    rooms = Interiors(engine)
    rooms.enabled = False                                         # rooms are opt-in (UI checkbox)
    print("Start-up walk for the player's walk cycles:", rooms.photo_session(), flush=True)
    print("Warming up SDXL, a preset and the open-vocabulary decoder...", flush=True)
    for p in ("watercolor", "pointillism painting", "pixel art"):
        engine.set_global_style(p)
    print("Warming up the object editor (SDXL LoRA + detectors)...", flush=True)
    engine.edit_object("pumpkin", 42, (160, 160, 198, 204))
    engine.edit_object("region: pumpkin", 42, (240, 120, 300, 170))
    engine.interiors.make_room("home", 1)                         # first SDXL text-to-room call
    try:                                                         # natural-language localisation path (detectors)
        engine.edit_object("replace the tree with a small fountain", 42, None)
    except Exception as exc:                                     # warm-up only
        print("NL warm-up skipped:", exc, flush=True)
    engine.reset(seed=42)
    print(f"Phase 3 play UI ready on http://{a.host}:{a.port}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
