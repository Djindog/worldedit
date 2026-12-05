"""Walk a separate generated museum and display the selected work in the viewer."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src import gallery_bounds
from src.gallery_interactions import GalleryInteractions, EXIT, NO_TARGET
from src.latent_ncc import two_pass_step
from src.paths import project_path
from src.spatial_memory import SpatialMemoryBank
from src.world_model import ACTION_START, EditableWorldModel

ACTION_DOWN = 2
BLOCKED_MSG = "Leave the museum to edit the town or change its architecture or medium."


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
    raise FileNotFoundError("Museum exhibition manifest is missing: " + path)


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
    def __init__(self, engine, ckpt: Optional[str] = None, steps: int = 3) -> None:
        self.engine = engine
        self.ckpt = ckpt or os.environ.get("WORLDEDIT_GALLERY_CKPT",
                                           project_path("checkpoints/gallery_world_model/world_model_gallery.pt"))
        self.interactions = None
        self.target = NO_TARGET
        self.clamp = os.environ.get("WORLDEDIT_GALLERY_CLAMP", "0") == "1"
        self.steps = steps
        self.model: Optional[EditableWorldModel] = None
        self.inside = False
        self.memory: Optional[SpatialMemoryBank] = None
        self.hist: List[torch.Tensor] = []
        self.saved: Dict = {}
        self.exhibits: List[Dict] = []
        self._gen = torch.Generator(device=engine.device)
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
    def _sample(self, hist, mem, mask, action, steps):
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
        return z

    def at_exit(self):
        return self.target == EXIT

    def looking_at(self):
        # Generated pixels identify a wall near the player. The exhibition hanging
        # plan orders its captions; it never enters sampling or movement.
        if not 0 <= self.target < len(self.exhibits):
            return None
        x, _ = gallery_bounds.player_cell(self.memory)
        dx = 4 * (x - self.start_cell[0])
        for wall in self.viewer_walls:
            first = wall["first_slot"]
            if first <= self.target < first + wall["slots"]:
                column = round((dx - wall["first_center_offset"]) / wall["spacing"])
                return (first + column) % len(self.exhibits)
        return None

    def _hang(self) -> None:
        man = load_manifest()
        self.viewer_walls = man["viewer_walls"]
        journey_slots = man["journey_slots"]
        works_slots = man["works_slots"]
        exhibits: List[Optional[Dict]] = [None] * (len(journey_slots) + len(works_slots))
        snaps = self.engine.journey.pick(len(journey_slots))
        for k, slot in enumerate(journey_slots):
            if k < len(snaps):
                s = snaps[k]
                look = [f"Architecture: {s.arch}"] + ([f"Medium: {s.style}"] if s.style else ["Medium: Original pixel art"])
                exhibits[slot] = dict(kind="journey", title=f"Journey {k + 1} — Step {s.step}",
                                      credit="A view generated during your walk through Paper Town",
                                      description=" · ".join(look) + (f" · {s.note}" if s.note else ""),
                                      rgb=s.rgb)
            else:
                exhibits[slot] = dict(kind="journey", title=f"Journey {k + 1}", credit="Your walk through Paper Town",
                                      description="Explore more of the town to add a view to this frame.",
                                      rgb=placeholder_card("Journey"))
        works = man.get("works", [])
        for k, slot in enumerate(works_slots):
            w = works[k] if k < len(works) else {"title": "Coming soon", "credit": "", "description": ""}
            media = w.get("media")
            exhibits[slot] = dict(kind="work", title=w.get("title", ""), credit=w.get("credit", ""),
                                  description=w.get("description", ""), rgb=work_thumbnail(w),
                                  media=None if not media else f"/gallery_art/{media}")
        self.exhibits = exhibits

    def _render(self, z):
        rgb = self.engine._decode_active(z)
        self.target = self.interactions.predict(rgb)
        return rgb

    def clear(self):
        self.inside = False
        self.hist.clear()
        self.memory = None
        self.saved.clear()
        self.exhibits.clear()
        self.model = None
        self._graph = None
        self.target = NO_TARGET
        for name in ("_gx", "_gt", "_genc", "_gout"):
            if hasattr(self, name):
                delattr(self, name)

    @torch.no_grad()
    def enter(self, seed: Optional[int] = None) -> Dict:
        if not self.available():
            raise RuntimeError("Museum checkpoint missing: " + self.ckpt)
        t0 = time.perf_counter()
        e = self.engine
        self._load()
        if self.interactions is None:
            self.interactions = GalleryInteractions()
        self.saved = dict(display=e.current_display_rgb, canon=e.current_canon_rgb)
        if e._loaded_decoder_tag is not None:                   # gallery is always shown without Knob 2
            e._activate_pixelart_decoder()
        self.memory = SpatialMemoryBank(latent_h=32, latent_w=48, device=e.device, dtype=torch.float16)
        self.start_cell = gallery_bounds.player_cell(self.memory)
        base = int(os.environ.get("WORLDEDIT_GALLERY_SEED", "1000"))
        self._gen.manual_seed(int(seed if seed is not None else base + self.visits))
        self.visits += 1
        self._hang()
        dev = e.device
        h0 = torch.zeros((1, 12, 32, 48), device=dev, dtype=torch.float16)
        zm, mm = torch.zeros((1, 4, 32, 48), device=dev, dtype=torch.float16), torch.zeros((1, 1, 32, 48), device=dev, dtype=torch.float16)
        z0 = self._sample(h0, zm, mm, ACTION_START, 6)
        self.hist = [z0, z0.clone(), z0.clone()]
        self.memory.write_observation(z0, ema_alpha=0.0)
        frame = self._render(z0)
        self.inside = True
        e.current_display_rgb = e.current_canon_rgb = frame
        return self._payload(frame, t0, event="enter")

    @torch.no_grad()
    def step(self, action: int) -> Dict:
        t0 = time.perf_counter()
        if action == ACTION_DOWN and self.at_exit():
            return self.exit(t0)
        blocked = self.clamp and gallery_bounds.blocks(self.start_cell, self.memory, action)
        if blocked:
            action = 0
        hist = torch.cat(self.hist, 1)

        def sample(mem, mask, steps):
            return self._sample(hist, mem, mask, action, steps)

        frame_z, delta = two_pass_step(self.memory, self.hist[0], action, sample, True,
                                       probe_steps=1, eps=0.01, protect=True)
        self.hist = [frame_z, *self.hist[:2]]
        frame = self._render(frame_z)
        self.engine.current_display_rgb = self.engine.current_canon_rgb = frame
        out = self._payload(frame, t0, moved=delta[2:] != (0, 0))
        out["gallery_clamped"] = blocked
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
        self.clear()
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
            "moved": moved, "active_arch": e.active_arch if not inside else "Museum",
            "active_style": (None if e.restyler.active_style is None else e.restyler.active_style.split("::")[-1]) if not inside else None,
            "worldmem_attn": e.use_worldmem_attn, "stage1_mode": "gallery_ncc_no_odom" if inside else e.stage1_mode,
            "num_edits": len(e.memory.edits), "inside_gallery": inside, "gallery_event": event,
            "can_look": inside and self.looking_at() is not None, "at_exit": inside and self.at_exit(),
        }
