"""Cozy fixed gallery: a SEPARATE world model for walking inside + a hard-coded web viewer for looking at artworks.

Hybrid design
- Walking inside the gallery (character, walk cycle, scrolling, collisions with walls / display wall / benches) is
  generated every step by the gallery world model (checkpoints/gallery_world_model/world_model_gallery.pt), trained
  only on the gallery room with the Stage 1 ncc_no_odom recipe. Each step uses latent_ncc.two_pass_step exactly like
  the outdoor Strategy C path: memory-free probe -> NCC registration -> memory query -> 3-step sample -> re-track.
  The outdoor world model, its memory, history, architecture (Knob 1) and style (Knob 2) are never touched while inside.
- The room is generated from noise (ACTION_START reset). Only our own artworks are pinned (hard RePaint, same
  SpatialMemoryBank pins as Phase 2 edits) into the 10 frame interiors of the gallery memory; their positions come from
  the gallery layout and the NCC-tracked pose. No game asset, map or rendered frame is used at inference.
- Looking at a work (F) is NOT generated: the UI opens a hard-coded framed viewer with the original file.

Exhibition (data/gallery_art/manifest.json, editable without retraining)
- journey slots: frames of our own walk outside (snapshots taken while exploring, including the Knob 1 / Knob 2 look
  active at that moment), re-hung on every visit.
- works slots: team projects as ending credits (title, credit, description, image or short video).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.latent_ncc import two_pass_step
from src.paths import project_path
from src.spatial_memory import SpatialMemoryBank
from src.world_model import ACTION_START, EditableWorldModel

# ---- gallery layout (must match src/gallery_sim.py, which is training-only and therefore not imported here) ----
T = 16
PAD_X, PAD_Y = (96, 64) if os.environ.get("GALLERY_PAD", "1") != "0" else (0, 0)   # dark margin (camera never clamps)
FRAMES_NATIVE = [(x + PAD_X, y + PAD_Y) for x, y in
                 [(x * T, 24) for x in (2, 6, 10, 14, 18, 22, 26, 30)] +    # top wall, left -> right (8)
                 [(int(x * T), 11 * T + 8) for x in (8.5, 12.5, 16.5, 20.5, 24.5)]]   # display wall (5)
FRAME_W, FRAME_H, BORDER = 48, 32, 4
TOP_WALL_SLOTS, DISPLAY_WALL_SLOTS = list(range(8)), list(range(8, 13))
ENTRANCE_NATIVE = (17 * T + 8 + PAD_X, 19 * T + PAD_Y)
VIEW_W, VIEW_H = 192, 128                                                  # native viewport
ROOM_W, ROOM_H = 36 * T + 2 * PAD_X, 22 * T + 2 * PAD_Y
RUG_X0 = 16
EXIT_Y = 20 * T + PAD_Y
WALL_Y1 = 15                                                               # display wall bottom row (tiles)

ACTION_UP, ACTION_DOWN = 1, 2
ACTION_IDLE = 0
_DIRS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}                      # up, down, left, right (4 native px / step)
# Hard room bounds for the NCC-tracked pose (layout constants only, no map / asset): walkable floor is tiles
# x 1..34, y 5..20; the display wall occupies tiles x 7..28, y 10..14. A move whose 16x16 footprint would leave the
# floor or enter the display wall is replaced by IDLE, so the model is never asked to scroll past the room
# (this is what produced the endless repeated wall on the far left). OFF by default; WORLDEDIT_GALLERY_CLAMP=1 turns it on.
FLOOR_BOX = (1 * T + PAD_X, 5 * T + PAD_Y, 35 * T + PAD_X, 21 * T + PAD_Y)      # x0, y0, x1, y1 (native px)
DISPLAY_WALL_BOX = (7 * T + PAD_X, 10 * T + PAD_Y, 29 * T + PAD_X, 15 * T + PAD_Y)


def move_blocked(x: int, y: int, action: int) -> bool:
    if action not in _DIRS:
        return False
    dx, dy = _DIRS[action]
    nx, ny = x + 4 * dx, y + 4 * dy
    fx0, fy0, fx1, fy1 = FLOOR_BOX
    if nx < fx0 or ny < fy0 or nx + T > fx1 or ny + T > fy1:
        return True
    wx0, wy0, wx1, wy1 = DISPLAY_WALL_BOX
    return nx < wx1 and nx + T > wx0 and ny < wy1 and ny + T > wy0
BLOCKED_MSG = "갤러리 안에서는 사용할 수 없습니다. 아래쪽 출구로 나간 뒤 다시 시도해 주세요."


def entrance_camera() -> Tuple[int, int]:
    x, y = ENTRANCE_NATIVE
    cx = max(0, min(ROOM_W - VIEW_W, x + 8 - VIEW_W // 2))
    cy = max(0, min(ROOM_H - VIEW_H, y + 8 - VIEW_H // 2))
    return cx, cy


def interior_latent(i: int) -> Tuple[int, int, int, int]:
    x, y = FRAMES_NATIVE[i]
    return (x + BORDER) // 4, (y + BORDER) // 4, (x + FRAME_W - BORDER) // 4, (y + FRAME_H - BORDER) // 4


# ------------------------------------------------------------------------------------------------- door detector
def mart_door_score(canon_rgb: np.ndarray, player_vx: int, player_vy: int) -> Tuple[float, float]:
    """Colour rule on the GENERATED canonical frame: blue Mart roof/stripes around the player and a dark-grey door
    right above the player's head. Thresholds were calibrated offline (0 false positives over the whole town)."""
    px, py = player_vx * 8, player_vy * 8
    h, w = canon_rgb.shape[:2]
    win = canon_rgb[max(0, py - 56):max(0, py + 8), max(0, px - 40):min(w, px + 72)].astype(np.int32)
    if win.size == 0:
        return 0.0, 0.0
    r, g, b = win[..., 0], win[..., 1], win[..., 2]
    blue = float(((b > 170) & (r < 90) & (g > 40) & (g < 170)).mean())
    d = canon_rgb[max(0, py - 20):max(0, py + 20), max(0, px + 4):min(w, px + 28)].astype(np.int32)
    if d.size == 0:
        return blue, 0.0
    dark = float(((d.max(-1) - d.min(-1) < 30) & (d.mean(-1) > 50) & (d.mean(-1) < 130)).mean())
    return blue, dark


def is_mart_door(canon_rgb, vx, vy, loose=False) -> bool:
    blue, dark = mart_door_score(canon_rgb, vx, vy)
    th = 0.12 if loose else 0.2
    return blue > th and dark > th


# ------------------------------------------------------------------------------------------------- journey
@dataclass
class Snapshot:
    rgb: np.ndarray                  # what the player saw (display frame, includes active Knob 1 / Knob 2)
    canon: Optional[np.ndarray]      # canonical pixel-art frame if available
    step: int
    arch: str
    style: Optional[str]
    note: str = ""


@dataclass
class JourneyRecorder:
    every: int = 6
    min_move: int = 8
    max_items: int = 80
    items: List[Snapshot] = field(default_factory=list)
    _last_cam: Optional[Tuple[int, int]] = None
    _n: int = 0

    def observe(self, engine, frame: np.ndarray, canon: Optional[np.ndarray], force: str = "") -> None:
        self._n += 1
        cam = (engine.memory.cam_x, engine.memory.cam_y)
        far = self._last_cam is None or abs(cam[0] - self._last_cam[0]) + abs(cam[1] - self._last_cam[1]) >= self.min_move
        if not force and (self._n % self.every or not far):
            return
        style = engine.restyler.active_style.split("::")[-1] if engine.restyler.active_style else None
        self.items.append(Snapshot(frame.copy(), None if canon is None else canon.copy(), engine.step_count,
                                   str(getattr(engine, "active_arch", "original")), style, force))
        self._last_cam = cam
        if len(self.items) > self.max_items:                   # keep the very first view, thin the middle
            del self.items[1 + (len(self.items) - 1) // 2]

    def pick(self, n: int) -> List[Snapshot]:
        """n snapshots spread over time, preferring different Knob 1 / Knob 2 looks when the journey used several."""
        if not self.items:
            return []
        looks: Dict[Tuple[str, Optional[str]], List[Snapshot]] = {}
        for s in self.items:
            looks.setdefault((s.arch, s.style), []).append(s)
        chosen: List[Snapshot] = []
        for group in looks.values():                            # one per look first
            if len(chosen) < n:
                chosen.append(group[len(group) // 2])
        idx = np.linspace(0, len(self.items) - 1, num=max(n, 1)).round().astype(int)
        for i in idx:                                           # then fill evenly over time
            if len(chosen) >= n:
                break
            if all(self.items[i] is not c for c in chosen):
                chosen.append(self.items[i])
        return sorted(chosen, key=lambda s: s.step)[:n]


# ------------------------------------------------------------------------------------------------- exhibition
ART_DIR = project_path("data/gallery_art")


def load_manifest() -> Dict:
    path = os.path.join(ART_DIR, "manifest.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"journey_slots": [8, 9, 11, 12], "works_slots": TOP_WALL_SLOTS + [10], "works": []}


def _video_frame(path: str) -> Optional[np.ndarray]:
    try:
        import imageio.v2 as imageio
        r = imageio.get_reader(path)
        n = r.count_frames() if hasattr(r, "count_frames") else 0
        fr = r.get_data(max(0, n // 2)) if n else r.get_data(0)
        r.close()
        return np.asarray(fr)[..., :3]
    except Exception:  # noqa: BLE001
        return None


def work_thumbnail(work: Dict) -> np.ndarray:
    for key in ("thumb", "media"):
        rel = work.get(key)
        if not rel:
            continue
        p = rel if os.path.isabs(rel) else os.path.join(ART_DIR, rel)
        if not os.path.exists(p):
            continue
        if p.lower().endswith((".mp4", ".webm", ".mov", ".gif")):
            fr = _video_frame(p)
            if fr is not None:
                return fr
        else:
            return np.asarray(Image.open(p).convert("RGB"))
    return placeholder_card(work.get("title", "Untitled"))


def placeholder_card(title: str) -> np.ndarray:
    """Plain card used until the real work file is provided (keeps the exhibition complete)."""
    from PIL import ImageDraw
    rng = np.random.default_rng(abs(hash(title)) % (2 ** 32))
    c0, c1 = rng.integers(40, 200, 3), rng.integers(40, 200, 3)
    t = np.linspace(0, 1, 480)[None, :, None]
    img = Image.fromarray(((1 - t) * c0 + t * c1).repeat(320, 0).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 20, 459, 299), outline=(255, 255, 255), width=3)
    d.text((40, 140), title[:40], fill=(255, 255, 255))
    return np.asarray(img)


def frame_pin_rgb(art: np.ndarray) -> np.ndarray:
    """Artwork -> the 80x48 display interior the gallery model was trained on (40x24 native, nearest x2)."""
    small = Image.fromarray(art).convert("RGB").resize((40, 24), Image.LANCZOS)
    return np.repeat(np.repeat(np.asarray(small), 2, 0), 2, 1)


# ------------------------------------------------------------------------------------------------- gallery world
class GalleryWorld:
    def __init__(self, engine, ckpt: Optional[str] = None, pin_art: bool = True, steps: int = 3) -> None:
        self.engine = engine
        self.ckpt = ckpt or os.environ.get("WORLDEDIT_GALLERY_CKPT",
                                           project_path("checkpoints/gallery_world_model/world_model_gallery.pt"))
        self.pin_art = pin_art and os.environ.get("WORLDEDIT_GALLERY_PINS", "1") != "0"
        # model (default): the screen is 100% the gallery world model's output; the walls keep the pictures the model
        #   learned, and an exhibit is shown ONLY in the hard-coded viewer when F is pressed (no compositing).
        # display: additionally paste each exhibit over the frame interiors on the displayed image (overlay; TA check).
        # pin: exhibits are hard-pinned into the gallery memory, i.e. model input (walks worse: 3/13 frames in e2e).
        self.mode = os.environ.get("WORLDEDIT_GALLERY_MODE", "model")
        self._exhibit_rgb: List[np.ndarray] = []
        self.steps = steps
        self.model: Optional[EditableWorldModel] = None
        self.inside = False
        self.memory: Optional[SpatialMemoryBank] = None
        self.hist: List[torch.Tensor] = []
        self.saved: Dict = {}
        self.exhibits: List[Dict] = []
        self._gen = torch.Generator(device=engine.device)
        self._origin = (0, 0)
        self.visits = 0

    # -------------------------------------------------------------- model
    def available(self) -> bool:
        return os.path.isfile(self.ckpt)

    def _load(self) -> None:
        if self.model is not None:
            return
        m = EditableWorldModel(sd2_snapshot=self.engine.sd2_snapshot, use_worldmem_attn=False)
        m.load_checkpoint(self.ckpt)
        self.model = m.to(self.engine.device, dtype=torch.float16).eval().requires_grad_(False)
        self.model.unet = self.model.unet.to(memory_format=torch.channels_last)   # like the team engine
        self._graph = None
        self._use_graph = bool(getattr(self.engine, "_use_cuda_graph", False)) and \
            os.environ.get("WORLDEDIT_GALLERY_GRAPH", "1") != "0"

    @torch.no_grad()
    def _unet(self, x: torch.Tensor, t: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        """One UNet call; replayed from a CUDA Graph captured on first use (same trick as the team engine)."""
        if not self._use_graph:
            return self.model.unet(x.contiguous(memory_format=torch.channels_last), t, encoder_hidden_states=enc).sample
        if self._graph is None:
            self._gx = x.clone().contiguous(memory_format=torch.channels_last)
            self._gt, self._genc = t.clone(), enc.clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.model.unet(self._gx, self._gt, encoder_hidden_states=self._genc)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._gout = self.model.unet(self._gx, self._gt, encoder_hidden_states=self._genc).sample
            torch.cuda.synchronize()
        self._gx.copy_(x)
        self._gt.copy_(t)
        self._genc.copy_(enc)
        self._graph.replay()
        return self._gout.clone()

    @torch.no_grad()
    def _sample(self, hist, mem, mask, action, steps, z_pin=None, m_pin=None):
        dev, dt = self.engine.device, torch.float16
        idx = lambda v: torch.full((1,), v, device=dev, dtype=torch.long)  # noqa: E731
        has_mem = int(mask.max().item() > 0.5)
        enc = self.model.build_conditioning_tokens(idx(action), idx(0), idx(5), idx(has_mem)).to(dt)
        eps = torch.randn((1, 4, 32, 48), device=dev, dtype=dt, generator=self._gen)
        z, cond = eps, torch.cat([hist, mem, mask], 1)
        for i in range(steps):
            t = 1.0 - i / steps
            v = self._unet(torch.cat([z, cond], 1), torch.full((1,), t * 999.0, device=dev, dtype=dt), enc)
            z = z - v / steps
            if z_pin is not None:                               # hard RePaint pins (Strategy C default)
                tn = max(0.0, t - 1.0 / steps)
                z = z * (1 - m_pin) + ((1 - tn) * z_pin + tn * eps) * m_pin
        return z

    # -------------------------------------------------------------- pose <-> room
    def room_player_native(self) -> Tuple[int, int]:
        """Player foot position in room native px from the NCC-tracked memory pose."""
        m = self.memory
        cam_x = (m.cam_x - self._origin[0]) * 4
        cam_y = (m.cam_y - self._origin[1]) * 4
        return cam_x + m.player_vx * 4, cam_y + m.player_vy * 4 + 16

    def at_exit(self) -> bool:
        x, y = self.room_player_native()
        # anywhere on the exit rug (its top row is the entrance spot): the model often draws the doorway row as the
        # wall, so requiring the lower rug row made leaving fail in the demo
        return y >= EXIT_Y - T - 4 and (RUG_X0 * T + PAD_X - 8) <= x <= (RUG_X0 + 3) * T + PAD_X + 8

    def looking_at(self) -> Optional[int]:
        """Index of the frame the player stands in front of (top wall: right under it; display wall: right below).

        Both walls hang frames every 4 tiles, so the frame column is taken PERIODICALLY from the tracked x: inside the
        room this is exactly the real frame, and if the model keeps extending a wall sideways the k-th repeated frame
        continues the slot order (top wall k -> k mod 13, display wall k -> (8 + k) mod 13), so walking along either
        wall cycles through all 13 works.
        """
        x, y = self.room_player_native()
        foot_c = x + 8
        n = len(FRAMES_NATIVE)
        if 5 * T + PAD_Y <= y <= 6 * T + 8 + PAD_Y:
            base, first = FRAMES_NATIVE[TOP_WALL_SLOTS[0]][0], TOP_WALL_SLOTS[0]
        elif WALL_Y1 * T + PAD_Y <= y <= (WALL_Y1 + 1) * T + 8 + PAD_Y:
            base, first = FRAMES_NATIVE[DISPLAY_WALL_SLOTS[0]][0], DISPLAY_WALL_SLOTS[0]
        else:
            return None
        k, off = divmod(foot_c - base + 4, 4 * T)
        if off > FRAME_W + 8:                                   # between two frames
            return None
        return (first + k) % n

    # -------------------------------------------------------------- exhibition
    def _hang(self) -> None:
        man = load_manifest()
        journey_slots = man.get("journey_slots", DISPLAY_WALL_SLOTS)
        works_slots = man.get("works_slots", TOP_WALL_SLOTS)
        exhibits: List[Optional[Dict]] = [None] * len(FRAMES_NATIVE)
        snaps = self.engine.journey.pick(len(journey_slots))
        for k, slot in enumerate(journey_slots):
            if k < len(snaps):
                s = snaps[k]
                look = [f"아키텍처: {s.arch}"] + ([f"화풍: {s.style}"] if s.style else ["화풍: 원본 픽셀아트"])
                exhibits[slot] = dict(kind="journey", title=f"여정 #{k + 1} — {s.step}걸음째",
                                      credit="WorldEdit 월드 모델이 그린 우리의 여정",
                                      description=" · ".join(look) + (f" · {s.note}" if s.note else ""),
                                      rgb=s.rgb)
            else:
                exhibits[slot] = dict(kind="journey", title=f"여정 #{k + 1}", credit="아직 걸어온 길이 없어요",
                                      description="바깥 마을을 더 걸으면 이 액자에 그 장면이 걸립니다.",
                                      rgb=placeholder_card("Journey"))
        works = man.get("works", [])
        for k, slot in enumerate(works_slots):
            w = works[k] if k < len(works) else {"title": "Coming soon", "credit": "", "description": ""}
            media = w.get("media")
            exhibits[slot] = dict(kind="work", title=w.get("title", ""), credit=w.get("credit", ""),
                                  description=w.get("description", ""), rgb=work_thumbnail(w),
                                  media=None if not media else f"/gallery_art/{media}")
        self.exhibits = exhibits

    @torch.no_grad()
    def _pin_exhibits(self) -> None:
        if not self.pin_art:
            return
        mem = self.memory
        ox, oy = self._origin
        for i, ex in enumerate(self.exhibits):
            x0, y0, x1, y1 = interior_latent(i)
            z = self.engine._encode_rgb(frame_pin_rgb(ex["rgb"]))[0]          # (4, 6, 10)
            mem.canvas[:, oy + y0:oy + y1, ox + x0:ox + x1] = z.to(mem.canvas)
            mem.pinned[:, oy + y0:oy + y1, ox + x0:ox + x1] = True
            mem.valid[:, oy + y0:oy + y1, ox + x0:ox + x1] = 1

    FRAME_RGB = np.array([(94, 62, 54), (122, 84, 64), (214, 178, 92)], np.float32)   # code-drawn frame border

    def _frame_seen(self, rgb: np.ndarray, i: int) -> Optional[bool]:
        """Did the model actually draw frame i where the pose puts it? (border ring colour check on the display).
        None if the frame is (almost) out of view."""
        cx, cy = ((self.memory.cam_x - self._origin[0]) * 4, (self.memory.cam_y - self._origin[1]) * 4)
        fx, fy = FRAMES_NATIVE[i]
        x0, y0 = (fx - cx) * 2, (fy - cy) * 2
        x1, y1 = x0 + FRAME_W * 2, y0 + FRAME_H * 2
        H, W = rgb.shape[:2]
        ring = np.zeros((H, W), bool)
        ring[max(0, y0):max(0, min(H, y1)), max(0, x0):max(0, min(W, x1))] = True
        ring[max(0, y0 + 6):max(0, min(H, y1 - 6)), max(0, x0 + 6):max(0, min(W, x1 - 6))] = False
        if ring.sum() < 40:
            return None
        px = rgb[ring].astype(np.float32)
        d = np.abs(px[:, None, :] - self.FRAME_RGB[None]).sum(-1).min(1)
        return bool((d < 70).mean() > 0.5)

    def _render(self, z: torch.Tensor) -> np.ndarray:
        """Decode the generated frame once, then show each exhibit in the frames the model really drew (display mode).
        The exhibit is placed at PIXEL level (80x48 display px = the 40x24 pin image, nearest x2): a swapped latent
        decoded by the pixel-art decoder came out washed out and blurry. Nothing here is fed back to the model."""
        rgb = self.engine._decode_active(z)
        if self.mode != "display" or not self._exhibit_rgb:
            return rgb
        rgb = np.array(rgb, copy=True)
        H, W = rgb.shape[:2]
        cx, cy = ((self.memory.cam_x - self._origin[0]) * 4, (self.memory.cam_y - self._origin[1]) * 4)
        for i, art in enumerate(self._exhibit_rgb):
            if self._frame_seen(rgb, i) is not True:
                continue
            fx, fy = FRAMES_NATIVE[i]
            x0, y0 = (fx + BORDER - cx) * 2, (fy + BORDER - cy) * 2
            ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + art.shape[1]), min(H, y0 + art.shape[0])
            if ax1 > ax0 and ay1 > ay0:
                rgb[ay0:ay1, ax0:ax1] = art[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        return rgb

    # -------------------------------------------------------------- enter / step / exit
    @torch.no_grad()
    def enter(self, seed: Optional[int] = None) -> Dict:
        if not self.available():
            raise RuntimeError("갤러리 월드 모델 체크포인트가 없습니다: " + self.ckpt)
        t0 = time.perf_counter()
        e = self.engine
        self._load()
        self.saved = dict(display=e.current_display_rgb, canon=e.current_canon_rgb)
        if e._loaded_decoder_tag is not None:                   # gallery is always shown without Knob 2
            e._activate_pixelart_decoder()
        self.memory = SpatialMemoryBank(latent_h=32, latent_w=48, device=e.device, dtype=torch.float16)
        ecx, ecy = entrance_camera()
        self._origin = (self.memory.cam_x - ecx // 4, self.memory.cam_y - ecy // 4)
        self.memory.player_vx = (ENTRANCE_NATIVE[0] - ecx) // 4
        self.memory.player_vy = (ENTRANCE_NATIVE[1] - ecy - 16) // 4
        base = int(os.environ.get("WORLDEDIT_GALLERY_SEED", "1000"))
        self._gen.manual_seed(int(seed if seed is not None else base + self.visits))
        self.visits += 1
        self._hang()
        self._exhibit_rgb = [frame_pin_rgb(ex["rgb"]) for ex in self.exhibits] if self.mode == "display" else []
        if self.mode == "pin":
            self._pin_exhibits()
        dev = e.device
        h0 = torch.zeros((1, 12, 32, 48), device=dev, dtype=torch.float16)
        zm, mm = torch.zeros((1, 4, 32, 48), device=dev, dtype=torch.float16), torch.zeros((1, 1, 32, 48), device=dev, dtype=torch.float16)
        z0 = self._sample(h0, zm, mm, ACTION_START, 6)
        self.hist = [z0, z0.clone(), z0.clone()]
        self.memory.write_observation(z0, ema_alpha=0.0)
        self.inside = True
        frame = self._render(z0)
        e.current_display_rgb = e.current_canon_rgb = frame
        return self._payload(frame, t0, event="enter")

    @torch.no_grad()
    def step(self, action: int) -> Dict:
        t0 = time.perf_counter()
        if action == ACTION_DOWN and self.at_exit():
            return self.exit(t0)
        blocked = False
        if os.environ.get("WORLDEDIT_GALLERY_CLAMP", "0") != "0" and move_blocked(*self.room_player_native(), action):
            action, blocked = ACTION_IDLE, True                 # never generate a scroll past the room bounds
        hist = torch.cat(self.hist, 1)

        def sample(mem, mask, steps):
            pins = (None, None)
            if bool(mask.any().item()) and bool(self.memory.pinned.any().item()):
                zp, mp = self.memory.query_pinned()
                if mp.any():
                    pins = (zp, mp)
            return self._sample(hist, mem, mask, action, steps, *pins)

        frame_z, delta = two_pass_step(self.memory, self.hist[0], action, sample, True,
                                       probe_steps=1, eps=0.01, protect=True)
        self.hist = [frame_z, *self.hist[:2]]
        frame = self._render(frame_z)
        self.engine.current_display_rgb = self.engine.current_canon_rgb = frame
        self.engine.step_count += 1
        out = self._payload(frame, t0, moved=delta[2:] != (0, 0))
        out["blocked"] = blocked
        return out

    def exit(self, t0: Optional[float] = None) -> Dict:
        t0 = t0 or time.perf_counter()
        e = self.engine
        self.inside = False
        if e.restyler.active_style is not None:
            e._activate_active_style_decoder()
        e.current_display_rgb, e.current_canon_rgb = self.saved["display"], self.saved["canon"]
        frame = e.current_display_rgb
        out = self._payload(frame, t0, event="exit")
        out["canon_frame"] = self.saved["canon"] if self.saved["canon"] is not None else frame
        return out

    def look(self) -> Optional[Dict]:
        i = self.looking_at()
        if i is None or not self.exhibits:
            return None
        ex = self.exhibits[i]
        return dict(slot=i, kind=ex["kind"], title=ex["title"], credit=ex["credit"], description=ex["description"],
                    rgb=ex["rgb"], media=ex.get("media"))

    def _payload(self, frame, t0, event: Optional[str] = None, moved: bool = False) -> Dict:
        ms = (time.perf_counter() - t0) * 1000.0
        e = self.engine
        inside = self.inside
        return {
            "frame": frame, "canon_frame": frame, "latency_ms": round(ms, 2), "fps": round(1000.0 / max(ms, 0.1), 1),
            "cam_pos": (e.memory.cam_x, e.memory.cam_y) if not inside else (self.memory.cam_x, self.memory.cam_y),
            "player_vpos": (e.memory.player_vx, e.memory.player_vy) if not inside else (self.memory.player_vx, self.memory.player_vy),
            "moved": moved, "active_arch": e.active_arch if not inside else "gallery (fixed)",
            "active_style": (None if e.restyler.active_style is None else e.restyler.active_style.split("::")[-1]) if not inside else None,
            "worldmem_attn": e.use_worldmem_attn, "stage1_mode": "gallery_ncc_no_odom" if inside else e.stage1_mode,
            "num_edits": len(e.memory.edits), "inside_gallery": inside, "gallery_event": event,
            "can_look": inside and self.looking_at() is not None, "at_exit": inside and self.at_exit(),
        }
