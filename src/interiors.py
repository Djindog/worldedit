"""Doors open into generated interiors (opt-in runtime patch, no team file changed).

Walking up into a door (dark door pixels right above the player), or pressing E in the play UI, enters the building:
  1. the building type is read from the roof colour above the door (shop / home / cabin / lab),
  2. a room map 96x64 latent cells (768x512 px, 2x a screen) is drawn with the team SDXL pixel-art LoRA from a
     code-drawn layout sketch (walls, floor, furniture blocks, door gap at the bottom; img2img, our own simple input),
     snapped to the 2x pixel grid and encoded with the SD2 VAE,
  3. the room is written into an unused zone of the spatial memory canvas as pinned cells, keyed by the door's
     position, so the same door always leads to the same room.
Inside, the world model is not run: on an indoor floor it never saw, it drew a blurred player with a shimmering
patch of outdoor colour around it. Instead every frame is the room view plus the player sprite the world model itself
drew outdoors (captured while walking, per facing direction, up to 4 walking frames each, cut out along its dark
outline). The composite goes through the SD2 VAE (encode, then the active decoder), so presets / styles apply to rooms
too and the latents stay consistent for edits and for leaving. Walking down at the room's door, or E, returns to the
outdoor state saved on entry.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from src.odometry import DELTA_CLASSES

UP, DOWN = 1, 2
MAP_H, MAP_W = 64, 96                 # latent cells of a room
VIEW_H, VIEW_W = 32, 48
HOME_VX, HOME_VY = 22, 10
ZONE_Y, ZONE_X0, ZONE_STEP = 4, 4, 100  # rooms are stored along the top of the 768x512 canvas, far from the spawn

KINDS = {
    "shop": ("small convenience store interior, checkout counter with cash register, tall shelves full of colorful "
             "goods, drink fridges, baskets, light tiled floor", (214, 214, 206), [((60, 70, 160), 0.08), ((200, 60, 60), 0.05)]),
    "home": ("cozy family home interior, wooden plank floor, bed with blanket, dining table with chairs, bookshelf, "
             "kitchen counter, round rug, potted plants", (176, 128, 84), [((150, 60, 50), 0.10), ((90, 120, 60), 0.05)]),
    "cabin": ("rustic log cabin interior, stone fireplace, wooden table, barrels and crates, fur rug, lanterns",
              (150, 104, 66), [((120, 70, 40), 0.10), ((90, 90, 90), 0.06)]),
    "lab": ("research laboratory interior, desks with computers and monitors, big machines with blinking lights, "
            "glass tubes, bookshelves, white tiled floor", (222, 226, 230), [((80, 110, 160), 0.08), ((60, 160, 150), 0.05)]),
}
KINDS["gallery"] = ("art museum gallery interior, white walls with picture frames, polished wooden floor, white "
                    "display wall in the middle of the room, wooden benches, potted plants, ceiling spotlights",
                    (196, 154, 110), [((122, 82, 52), 0.1)])
MUSEUM_WORDS = ("museum", "gallery", "art", "미술관", "박물관", "전시")
# gallery geometry in room pixels (768 x 512 canonical)
TOP_FRAMES = [(x - 36, 22, x + 36, 74) for x in (200, 292, 384, 476, 568)]
WALL_FRAMES = [(x - 32, 186, x + 32, 230) for x in (258, 338, 418, 498)]
PARTITION = (216, 168, 552, 242)           # narrow enough to walk around on both sides
BENCHES = [(250, 296, 310, 318), (458, 296, 518, 318)]
ART_STYLES = [("watercolor", "Watercolor"), ("oil", "Oil paint"), ("ink", "Ink wash"), ("clay", "Clay diorama"),
              ("spring", "Spring"), ("autumn", "Autumn"), ("winter", "Winter"), ("neon", "Neon night"),
              (None, "Pixel original")]
PREFIX = "txm_ortho_rpg, top-down orthographic 16-bit pixel art RPG interior room seen from directly above, "
SUFFIX = ", walls around the room, door at the bottom, clean crisp pixel art game map"
NEGATIVE = "outdoors, grass, trees, sky, road, perspective, 3d render, isometric, blurry, text, watermark, people, character"


def door_score(canon: np.ndarray, vx: int = HOME_VX, vy: int = HOME_VY) -> float:
    """Fraction of door-grey pixels in the strip right above the player's head."""
    x0, y0 = vx * 8, vy * 8
    strip = canon[max(0, y0 - 28):y0 + 14, x0 + 6:x0 + 26].astype(np.int32)
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    grey = (np.abs(r - g) < 16) & (np.abs(g - b) < 22) & (r > 55) & (r < 135)
    return float(grey.mean())


def building_kind(canon: np.ndarray, vx: int = HOME_VX, vy: int = HOME_VY) -> str:
    x0, y0 = vx * 8, vy * 8
    roof = canon[max(0, y0 - 80):max(1, y0 - 24), max(0, x0 - 40):x0 + 72].reshape(-1, 3).astype(np.float32)
    if len(roof) == 0:
        return "home"
    r, g, b = roof.mean(0)
    if b > r + 25 and b > g:
        return "shop"
    if r > g + 35 and r > b + 35:
        return "home"
    if max(r, g, b) - min(r, g, b) < 22:
        return "lab"
    return "cabin"


REJECT: Dict[str, int] = {}
LAST_WHY = [None]                     # reason the last _cut call rejected its piece (debug)
LEFT_, RIGHT_ = 3, 4
# start-up walk in town 42 (open ground, memory valid after the first 8 steps): poses for every facing
SESSION = [(DOWN, 10), (LEFT_, 8), (UP, 14), (RIGHT_, 10), (DOWN, 12)]


def _bob(crop: np.ndarray, mask: np.ndarray, dy: int = 2):
    """The same pose 2 px (one native pixel) lower: the step bob of the game's walk cycle."""
    c, mk = np.zeros_like(crop), np.zeros_like(mask)
    c[dy:], mk[dy:] = crop[:-dy], mask[:-dy]
    return c, mk


def _same(c1: np.ndarray, m1: np.ndarray, c2: np.ndarray, m2: np.ndarray) -> bool:
    """Near-duplicate poses: same silhouette and colours."""
    both = m1 & m2
    return bool((m1 == m2).mean() > 0.97 and both.any()
                and np.abs(c1[both].astype(np.int16) - c2[both].astype(np.int16)).mean() < 10)


def _feet_width(pose) -> int:
    ys, xs = np.nonzero(pose[1])
    low = ys >= ys.max() - 7
    return int(xs[low].max() - xs[low].min())


def _cut(crop: np.ndarray, mask: np.ndarray):
    """Largest 8-connected piece of `mask` with holes filled; None unless it looks like a whole, solid player:
    sprite-sized, tall enough for head and body, with cap, shirt and dark outline pixels (a half-hidden or faded player
    is not kept)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    piece = (lab == k).astype(np.uint8)
    outside = piece.copy()
    ff = np.zeros((piece.shape[0] + 2, piece.shape[1] + 2), np.uint8)
    cv2.floodFill(outside, ff, (0, 0), 2)
    piece = outside != 2                                         # piece plus enclosed holes
    w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
    c = crop.astype(np.int32)
    cap = (np.abs(c - np.array([116, 156, 224])).sum(-1) < 70) & piece
    shirt = (c[..., 0] > 180) & (c[..., 1] > 60) & (c[..., 1] < 170) & (c[..., 2] < 120) & piece
    if cap.sum() >= 10:                                          # nothing of the player sticks out past the cap's sides
        xs = np.nonzero(cap)[1]
        piece[:, :max(0, xs.min() - 4)] = False
        piece[:, xs.max() + 5:] = False
    outline = (c.max(-1) < 75) & piece                      # a faded / half-transparent player has no dark outline
    ys = np.nonzero(piece)[0]
    low = piece.copy()
    low[:ys.min() + int(0.7 * (ys.max() - ys.min()))] = False   # bottom 30 % of the player: legs and shoes
    legs = (c.max(-1) < 110) & low
    below = shirt.any() and cap.any() and np.nonzero(shirt)[0].mean() > np.nonzero(cap)[0].mean() + 4
    why = ("area" if not 550 <= piece.sum() <= 1300 else "size" if not (20 <= w <= 32 and 34 <= h <= 50)
           else "cap" if cap.sum() < 10 else "shirt" if shirt.sum() < 12 or not below
           else "outline" if outline.sum() < 150 else "legs" if legs.sum() < 6 else None)
    LAST_WHY[0] = why
    if why:
        REJECT[why] = REJECT.get(why, 0) + 1
        return None
    return crop.copy(), piece


def extract_sprite(canon: np.ndarray, bg: Optional[np.ndarray] = None, vx: int = HOME_VX, vy: int = HOME_VY):
    """Cut the player out of a canonical frame. With `bg` (the remembered ground under the player, decoded from the
    spatial memory) the player is what differs from it; without it, a palette rule (outline, cap, skin, shirt)."""
    sl = (slice(vy * 8, (vy + 8) * 8), slice(vx * 8, (vx + 4) * 8))
    crop = canon[sl]
    if crop.shape[:2] != (64, 32):
        return None
    c = crop.astype(np.int32)
    if bg is not None:
        mask = np.abs(c - bg[sl].astype(np.int32)).sum(-1) > 70
    else:
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        mask = ((c.max(-1) < 75) | (np.abs(c - np.array([116, 156, 224])).sum(-1) < 70)
                | ((r > 190) & (g > 70) & (g < 160) & (b < 110)) | ((r > 215) & (g > 150) & (g < 205) & (b > 110) & (b < 180)))
    mask &= ~((c[..., 1] > c[..., 0] + 25) & (c[..., 1] > c[..., 2]))      # grass-green pixels: the player has none
    return _cut(crop, mask)


def layout_sketch(kind: str, rng: np.random.Generator, w: int = 1152, h: int = 768) -> np.ndarray:
    """Rough room layout drawn in code: wall band, floor, furniture blocks, door gap at the bottom centre."""
    _, floor, blocks = KINDS[kind]
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = floor
    for y in range(0, h, 24):                                   # floor boards / tiles
        img[y:y + 2] = np.clip(np.array(floor) - 26, 0, 255)
    wall_h, side = int(h * 0.19), int(w * 0.035)
    img[:wall_h] = (196, 176, 150)
    img[wall_h - 10:wall_h] = (120, 96, 72)
    img[:, :side] = img[:, -side:] = (70, 56, 46)
    img[-side:] = (70, 56, 46)
    gap = int(w * 0.07)
    img[-side:, w // 2 - gap:w // 2 + gap] = (170, 60, 60)        # door mat
    placed = 0
    for _ in range(60):                                         # 10 furniture blocks, mostly along the walls,
        if placed >= 10:                                        # none on the entry path at the bottom centre
            break
        colour = blocks[int(rng.integers(len(blocks)))][0]
        bw, bh = int(w * rng.uniform(0.06, 0.13)), int(h * rng.uniform(0.08, 0.15))
        if rng.random() < 0.55:
            x, y = int(rng.uniform(side, w - side - bw)), wall_h
        else:
            x, y = int(rng.uniform(side, w - side - bw)), int(rng.uniform(wall_h, h - side - bh))
        if abs(x + bw / 2 - w / 2) < w * 0.14 and y + bh > h * 0.55:
            continue
        img[y:y + bh, x:x + bw] = colour
        img[y + bh - 6:y + bh, x:x + bw] = np.clip(np.array(colour) - 40, 0, 255)
        placed += 1
    return img


def gallery_sketch(rng: np.random.Generator, w: int = 1152, h: int = 768) -> np.ndarray:
    """Museum layout: cream wall band with room for 5 frames, a free-standing display wall for 4 more, two benches,
    plants, door gap at the bottom. Frames are hung after SDXL (see hang_painting)."""
    k = w / 768.0
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (196, 154, 110)
    for y in range(0, h, 24):
        img[y:y + 2] = (170, 128, 86)

    def box(rect, colour):
        x0, y0, x1, y1 = [int(v * k) for v in rect]
        img[y0:y1, x0:x1] = colour

    wall = int(97 * k)
    img[:wall] = (238, 234, 224)
    img[wall - 10:wall] = (150, 130, 110)
    side = int(w * 0.035)
    img[:, :side] = img[:, -side:] = (70, 56, 46)
    img[-side:] = (70, 56, 46)
    gap = int(w * 0.07)
    img[-side:, w // 2 - gap:w // 2 + gap] = (170, 60, 60)
    x0, y0, x1, y1 = PARTITION
    box((x0, y0, x1, y0 + 14), (246, 242, 234))
    box((x0, y0 + 14, x1, y1), (228, 222, 208))
    box((x0, y1 - 6, x1, y1), (150, 130, 110))
    for b in BENCHES:
        box(b, (122, 82, 52))
    box((128, 104, 152, 128), (64, 122, 62))
    box((616, 104, 640, 128), (64, 122, 62))
    return img


def hang_painting(pix: np.ndarray, rect, art: np.ndarray) -> None:
    """Gold frame drawn in code around a 2x pixel-snapped thumbnail of one of our own renders, plus a blank plaque."""
    x0, y0, x1, y1 = rect
    pix[y0:y1, x0:x1] = (60, 40, 24)
    pix[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = (204, 164, 72)
    pix[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = (120, 88, 40)
    iw, ih = (x1 - x0 - 12) // 2, (y1 - y0 - 12) // 2
    th = cv2.resize(art, (iw, ih), interpolation=cv2.INTER_AREA)
    th = cv2.resize(th, (iw * 2, ih * 2), interpolation=cv2.INTER_NEAREST)
    pix[y0 + 6:y0 + 6 + ih * 2, x0 + 6:x0 + 6 + iw * 2] = th
    cx = (x0 + x1) // 2
    pix[y1 + 3:y1 + 7, cx - 8:cx + 8] = (232, 228, 214)


class Interiors:
    def __init__(self, engine, steps: int = 24, strength: float = 0.95):
        self.e, self.steps, self.strength = engine, steps, strength
        self.enabled = True
        self.inside: Optional[Dict] = None
        self.rooms: Dict = {}
        self.snap: Optional[Dict] = None
        self.last: Dict = {}
        self.sprites = {d: deque(maxlen=8) for d in (1, 2, 3, 4)}   # (crop, mask, from_ground) per facing direction
        self.cycles: Dict[int, list] = {}               # facing -> 4 consecutive poses the world model drew walking
        self.run: Optional[Tuple[int, list]] = None      # current straight walk: (facing, poses so far)
        self.face, self.phase = DOWN, 0
        self.next_kind: Optional[str] = None            # set from the UI; None = museum if a museum edit is above
        self.pos = [0, 0]                                # own world position (latent cells), see track()
        self.prev_view: Optional[np.ndarray] = None
        self.journey: deque = deque(maxlen=80)            # (pos, latent) of screens seen while walking
        e = engine
        self._step, self._reset = e.step, e.reset
        e.step, e.reset = self.step, self.reset
        e.interiors = self

    # ------------------------------------------------------------------ engine hooks
    def reset(self, *a, **kw):
        self.inside, self.snap, self.rooms = None, None, {}
        self.pos, self.prev_view, self.n_out = [0, 0], None, 0
        self.journey.clear()
        res = self._reset(*a, **kw)
        self.prev_view = res.get("canon_frame")
        self.capture(res.get("canon_frame"), DOWN, palette=True)
        return res

    @torch.no_grad()
    def capture(self, canon: Optional[np.ndarray], action: int, palette: bool = False) -> None:
        """Keep the player as the world model drew it this step (no style active). The cut-out uses the remembered ground
        under the player when memory has it, else the palette rule."""
        e, m = self.e, self.e.memory
        if canon is None or action not in self.sprites or e._loaded_decoder_tag is not None:
            return
        bg = None
        y0, x0 = m.cam_y + m.player_vy, m.cam_x + m.player_vx
        if not palette and not self.c_mode and not (m.valid[:, y0:y0 + 8, x0:x0 + 4] < 0.5).any():
            bg = e._decode_active(m.canvas[:, m.cam_y:m.cam_y + VIEW_H, m.cam_x:m.cam_x + VIEW_W].unsqueeze(0))
        sp = extract_sprite(canon, bg, m.player_vx, m.player_vy)
        if sp is None:
            return None
        crop, mask = sp
        out = (crop, mask, bg is not None)
        for c2, m2, _ in self.sprites[action]:                   # skip a near-duplicate of a kept pose
            if _same(c2, m2, crop, mask):
                return out
        self.sprites[action].append(out)
        return out

    def extend_run(self, action: int, sp) -> None:
        """Consecutive poses of one straight walk, cut against the remembered ground, are the world model's own walk
        animation; the last 4 of a run of 5+ (the first frame after a turn is skipped) become that facing's cycle,
        if their sizes agree (no ground leaked into one cut) and they are not all the same pose (a blocked walk)."""
        if sp is None or not sp[2]:
            self.run = None
            return
        if self.run is None or self.run[0] != action:
            self.run = (action, [])
        poses = self.run[1]
        poses.append(sp[:2])
        last = poses[-4:]
        areas = [mk.sum() for _, mk in last]
        steady = max(areas) <= 1.15 * np.median(areas) and min(areas) >= 0.87 * np.median(areas)  # no leaked ground
        if len(poses) >= 5 and steady and any(not _same(*last[0], *p) for p in last[1:]):
            self.cycles[action] = [(c.copy(), mk.copy()) for c, mk in last]
        del poses[:-8]

    @torch.no_grad()
    def photo_session(self, seed: int = 42, path=SESSION) -> Dict[int, int]:
        """Walk a fixed path in a fixed town once (start-up), so every facing has a walk cycle before the first room."""
        on, self.enabled = self.enabled, False
        self.e.reset(seed=seed)
        for d, n in path:
            for _ in range(n):
                self.step(d)
        self.enabled, self.run = on, None
        return {d: len(c) for d, c in self.cycles.items()}

    def step(self, action: int, return_canon: bool = False):
        if self.inside is None:
            if self.enabled and action == UP:
                canon = self.e._decode_canonical(self.e.hist[0])
                sc = door_score(canon, self.e.memory.player_vx, self.e.memory.player_vy)
                self.last = dict(door_score=round(sc, 3))
                if sc >= 0.45:
                    return self.enter(canon)
            res = self._step(action, return_canon)
            self.n_out = getattr(self, "n_out", 0) + 1
            self.track(action, res.get("canon_frame"))
            sp = None
            if (action in self.sprites and res.get("canon_frame") is not None
                    and (self.e.memory.player_vx, self.e.memory.player_vy) == (HOME_VX, HOME_VY)
                    and door_score(res["canon_frame"]) < 0.3):    # at a door the model hides the body (game's door entry)
                sp = self.capture(res["canon_frame"], action)
            self.extend_run(action, sp)
            return res
        m, r = self.e.memory, self.inside
        if action == DOWN and m.cam_y == r["y"] + MAP_H - VIEW_H and abs(m.cam_x - r["x"] - (MAP_W - VIEW_W) // 2) <= 5:
            return self.exit()
        return self.room_step(action)

    @property
    def c_mode(self) -> bool:
        """WorldEdit v3 Strategy C: no odometry and no memory writes, so the engine does not track a position."""
        return bool(getattr(self.e, "use_strategy_c", False))

    def track(self, action: int, view: Optional[np.ndarray]) -> None:
        """Own world position: the memory camera on the memory engines; with Strategy C, the action's cell offset when
        the new frame matches the previous one scrolled by it better than unscrolled. Also keeps journey snapshots."""
        m = self.e.memory
        if not self.c_mode:
            self.pos = [m.cam_x, m.cam_y]
        elif action in (1, 2, 3, 4) and view is not None and self.prev_view is not None:
            dx, dy = DELTA_CLASSES[action]
            a, b = view[32:-32, 32:-32].astype(np.int16), self.prev_view.astype(np.int16)
            moved = np.abs(a - b[32 + 8 * dy:256 - 32 + 8 * dy, 32 + 8 * dx:384 - 32 + 8 * dx]).mean()
            still = np.abs(a - b[32:-32, 32:-32]).mean()
            if moved < still:
                self.pos = [self.pos[0] + dx, self.pos[1] + dy]
        if view is not None:
            self.prev_view = view
        last = self.journey[-1][0] if self.journey else None
        if self.n_out % 6 == 0 and (last is None or abs(last[0] - self.pos[0]) + abs(last[1] - self.pos[1]) >= 8):
            self.journey.append((tuple(self.pos), self.e.hist[0].detach().clone()))

    # ------------------------------------------------------------------ inside
    def _poses(self, d: int):
        """Whole-looking poses for facing `d`: cut-out from remembered ground preferred over the palette rule; poses much
        smaller than the typical one (a half-hidden or half-cut player) dropped; front / back poses must be roughly
        left-right balanced."""
        bank = list(self.sprites[d])
        if any(g for _, _, g in bank):
            bank = [b for b in bank if b[2]]
        areas = [mk.sum() for _, mk, _ in (b for dd in self.sprites.values() for b in dd)]
        if len(areas) >= 3:
            bank = [b for b in bank if b[1].sum() >= 0.8 * np.median(areas)]
        if d in (UP, DOWN):
            keep = []
            for b in bank:
                ys, xs = np.nonzero(b[1])
                cx = (xs.min() + xs.max()) / 2.0
                if abs((xs < cx).sum() - (xs > cx).sum()) <= 0.2 * len(xs):
                    keep.append(b)
            bank = keep
        return [(c, mk) for c, mk, _ in bank]

    def walk_cycle(self, d: int):
        """Frames for walking toward `d`. Missing side = mirror of the other side; a single front / back pose is
        alternated with its mirror image (left / right step) and a one-pixel bob, so the player never slides."""
        cyc = self.cycles.get(d)
        if not cyc and d in (LEFT_, RIGHT_) and self.cycles.get(RIGHT_ if d == LEFT_ else LEFT_):
            cyc = [(c[:, ::-1].copy(), mk[:, ::-1].copy()) for c, mk in self.cycles[RIGHT_ if d == LEFT_ else LEFT_]]
        if cyc:
            return cyc
        poses = self._poses(d)
        if not poses and d in (LEFT_, RIGHT_):
            other = self._poses(RIGHT_ if d == LEFT_ else LEFT_)
            poses = [(c[:, ::-1].copy(), mk[:, ::-1].copy()) for c, mk in other]
        if not poses:
            poses = self._poses(DOWN) or next((self._poses(k) for k in (UP, LEFT_, RIGHT_) if self._poses(k)), [])
        if not poses:
            return []
        if len(poses) == 1:
            c, mk = poses[0]
            mir = (c[:, ::-1].copy(), mk[:, ::-1].copy()) if d in (UP, DOWN) else (c, mk)
            poses = [poses[0], _bob(*mir), mir, _bob(c, mk)]
        return poses

    def sprite(self, moved: bool):
        cyc = self.walk_cycle(self.face)
        if not cyc:
            return None
        if moved:
            return cyc[self.phase % len(cyc)]
        big = np.median([p[1].sum() for p in cyc])
        return min((p for p in cyc if p[1].sum() >= 0.9 * big), key=_feet_width)                            # standing: the pose with the feet closest together

    @torch.no_grad()
    def room_pixels(self) -> np.ndarray:
        """Canonical pixels of the whole room, decoded again after an edit inside the room (2x2 screen tiles)."""
        e, m, r = self.e, self.e.memory, self.inside
        if r.get("n_edits") != len(m.edits):
            tiles = [[e._decode_canonical(m.canvas[:, r["y"] + ty:r["y"] + ty + VIEW_H,
                                                   r["x"] + tx:r["x"] + tx + VIEW_W].unsqueeze(0))
                      for tx in (0, VIEW_W)] for ty in (0, VIEW_H)]
            r["pix"] = np.concatenate([np.concatenate(row, 1) for row in tiles], 0)
            r["n_edits"] = len(m.edits)
        return r["pix"]

    @torch.no_grad()
    def room_step(self, action: int):
        t0 = time.perf_counter()
        e, m, r = self.e, self.e.memory, self.inside
        moved = False
        if action in (1, 2, 3, 4):
            self.face = action
            dx, dy = DELTA_CLASSES[action]
            nx, ny = m.cam_x + dx, m.cam_y + dy
            fx, fy = (nx - r["x"]) * 8 + HOME_VX * 8 + 16, (ny - r["y"]) * 8 + HOME_VY * 8
            feet = (fx - 10, fy + 46, fx + 10, fy + 58)
            hit = any(feet[0] < b[2] and b[0] < feet[2] and feet[1] < b[3] and b[1] < feet[3] for b in r.get("blocked", []))
            if r["x"] <= nx <= r["x"] + MAP_W - VIEW_W and r["y"] <= ny <= r["y"] + MAP_H - VIEW_H and not hit:
                m.cam_x, m.cam_y, moved = nx, ny, True
                self.phase += 1
        pix = self.room_pixels()
        ry, rx = (m.cam_y - r["y"]) * 8, (m.cam_x - r["x"]) * 8
        view = pix[ry:ry + VIEW_H * 8, rx:rx + VIEW_W * 8].copy()
        sp = self.sprite(moved)
        if sp is not None:
            crop, mask = sp[0], sp[1]
            y0, x0 = HOME_VY * 8, HOME_VX * 8
            view[y0:y0 + 64, x0:x0 + 32][mask] = crop[mask]
        z = e._encode_rgb(view)
        frame = e._decode_active(z)
        e.hist = [z, e.hist[0], e.hist[1]]
        e.current_display_rgb, e.current_canon_rgb = frame, view
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        style = e.restyler.active_style
        return {"frame": frame, "canon_frame": view, "latency_ms": round(ms, 2), "fps": round(1000.0 / max(ms, 0.1), 1),
                "cam_pos": (m.cam_x, m.cam_y), "player_vpos": (m.player_vx, m.player_vy), "moved": moved,
                "active_arch": e.active_arch, "active_style": None if style is None else style.split("::")[-1],
                "worldmem_attn": e.use_worldmem_attn, "num_edits": len(m.edits)}

    # ------------------------------------------------------------------ rooms
    @torch.no_grad()
    def make_room(self, kind: str, seed: int) -> Tuple[torch.Tensor, np.ndarray]:
        e = self.e
        e._ensure_shared_sdxl()
        pipe = e.editor._ensure_sdxl_with_lora()
        rng = np.random.default_rng(seed)
        sketch = gallery_sketch(rng) if kind == "gallery" else layout_sketch(kind, rng)
        strength = 0.8 if kind == "gallery" else self.strength          # keep the display wall where we drew it
        out = pipe(prompt=PREFIX + KINDS[kind][0] + SUFFIX, negative_prompt=NEGATIVE, image=Image.fromarray(sketch),
                   strength=strength, num_inference_steps=self.steps, guidance_scale=7.5,
                   generator=torch.Generator(device=e.device).manual_seed(seed)).images[0]
        img = cv2.resize(np.asarray(out), (MAP_W * 4, MAP_H * 4), interpolation=cv2.INTER_AREA)     # native grid
        img = cv2.resize(img, (MAP_W * 8, MAP_H * 8), interpolation=cv2.INTER_NEAREST)             # 2x pixel blocks
        return e._encode_rgb(img), img

    def museum_door(self) -> bool:
        """True if an edit whose prompt names a museum / gallery covers the cells right above the player."""
        m = self.e.memory
        x0, x1 = m.cam_x + m.player_vx - 2, m.cam_x + m.player_vx + 6
        y0, y1 = m.cam_y + m.player_vy - 16, m.cam_y + m.player_vy + 2
        return any(any(w in (rec.prompt or "").lower() for w in MUSEUM_WORDS)
                   and rec.x0 < x1 and x0 < rec.x1 and rec.y0 < y1 and y0 < rec.y1 for rec in m.edits)

    @torch.no_grad()
    def museum_art(self, pos: Tuple[int, int]):
        """Paintings of screens the player saw while walking (journey snapshots, spread out in farthest-point order
        from the museum's own street), each rendered by one Phase 3 preset decoder and one in the original pixel art."""
        e = self.e
        shots = list(self.journey) or [(tuple(pos), e.hist[0].detach().clone())]
        where = np.array([p for p, _ in shots], np.int64)
        picks = [int(np.argmin(np.abs(where - np.array(pos)).sum(1)))]
        mind = np.abs(where - where[picks[0]]).sum(1).astype(np.float64)
        while len(picks) < len(ART_STYLES) and mind.max() > 0:
            j = int(np.argmax(mind))
            picks.append(j)
            mind = np.minimum(mind, np.abs(where - where[j]).sum(1))
        arts = []
        for i, (name, title) in enumerate(ART_STYLES):
            p, z = shots[picks[i % len(picks)]]
            if name is None:
                e._activate_pixelart_decoder()
                img = cv2.resize(e._decode_active(z), (768, 512), interpolation=cv2.INTER_NEAREST)
            else:
                sess = e.restyler.get_preset(name)
                if sess is None:
                    continue
                e._swap_vae_decoder_inplace(sess.decoder_sd, sess.post_quant_sd, tag=f"museum:{name}", hd_sd=sess.hd_head_sd)
                img = e._decode_active(z)
            arts.append(dict(img=img, title=title, where=tuple(int(v) for v in p)))
        e._activate_active_style_decoder()
        return arts

    def hang_art(self, room: Dict, pos: Tuple[int, int]) -> None:
        t = time.perf_counter()
        m = self.e.memory
        arts = self.museum_art(pos)
        pix = room["base"].copy()
        room["art"] = []
        for rect, art in zip(TOP_FRAMES + WALL_FRAMES, arts):
            hang_painting(pix, rect, art["img"])
            room["art"].append((rect, art))
        room["map"] = room["pix"] = pix
        m.canvas[:, room["y"]:room["y"] + MAP_H, room["x"]:room["x"] + MAP_W] = self.e._encode_rgb(pix)[0].to(m.dtype)
        room["n_edits"] = len(m.edits)
        room["art_sec"] = round(time.perf_counter() - t, 2)

    def look(self):
        """The painting the player stands under (gallery only): (rect, art) or None."""
        r, m = self.inside, self.e.memory
        if r is None or not r.get("art"):
            return None
        px = (m.cam_x - r["x"]) * 8 + HOME_VX * 8 + 16
        head = (m.cam_y - r["y"]) * 8 + HOME_VY * 8 + 18
        best, score = None, 1e9
        for rect, art in r["art"]:
            dx, dy = abs((rect[0] + rect[2]) / 2 - px), head - rect[3]
            if dx <= 40 and -24 <= dy <= 90 and dx + dy < score:
                best, score = (rect, art), dx + dy
        return best

    def enter(self, canon: Optional[np.ndarray] = None, kind: Optional[str] = None, key=None):
        t0 = time.perf_counter()
        e, m = self.e, self.e.memory
        canon = e._decode_canonical(e.hist[0]) if canon is None else canon
        if not any(self.sprites.values()):                       # nothing captured yet: last resort
            self.capture(canon, DOWN, palette=True)
        key = key if key is not None else (self.pos[0] // 4, self.pos[1] // 4)
        made = key not in self.rooms
        if made:
            kind = kind or self.next_kind or ("gallery" if self.museum_door() else building_kind(canon, m.player_vx, m.player_vy))
            seed = int(hashlib.md5(str(key).encode()).hexdigest()[:8], 16) % (2 ** 31)
            z, img = self.make_room(kind, seed)
            zx = ZONE_X0 + ZONE_STEP * (len(self.rooms) % 4)
            zy = ZONE_Y + (MAP_H + 4) * (len(self.rooms) // 4)
            m.canvas[:, zy:zy + MAP_H, zx:zx + MAP_W] = z[0].to(m.dtype)
            m.valid[:, zy:zy + MAP_H, zx:zx + MAP_W] = 1
            m.pinned[:, zy:zy + MAP_H, zx:zx + MAP_W] = True
            self.rooms[key] = dict(x=zx, y=zy, kind=kind, seed=seed, map=img, pix=img, base=img, n_edits=len(m.edits),
                                   blocked=[PARTITION] + BENCHES if kind == "gallery" else [])
        room = self.rooms[key]
        if room["kind"] == "gallery":                            # the exhibition follows the journey: re-hung each visit
            self.hang_art(room, tuple(self.pos))
        self.snap = dict(hist=[h.clone() for h in e.hist], cam=(m.cam_x, m.cam_y), pv=(m.player_vx, m.player_vy),
                         prev=e._prev_cam_xy)
        m.cam_x, m.cam_y = room["x"] + (MAP_W - VIEW_W) // 2, room["y"] + MAP_H - VIEW_H
        m.player_vx, m.player_vy = HOME_VX, HOME_VY
        e._prev_cam_xy = None
        self.inside, self.face, self.phase = room, UP, 0
        res = self.room_step(0)
        e.hist = [e.hist[0].clone() for _ in range(3)]
        self.last = dict(entered=room["kind"], made=made, sec=round(time.perf_counter() - t0, 2))
        print(f"interior enter {room['kind']:6s} made={made} {self.last['sec']:.2f} s", flush=True)
        return res

    def exit(self):
        e, m, s = self.e, self.e.memory, self.snap
        e.hist = [h.clone() for h in s["hist"]]
        m.cam_x, m.cam_y = s["cam"]
        m.player_vx, m.player_vy = s["pv"]
        e._prev_cam_xy = s["prev"]
        self.inside, self.snap = None, None
        self.last = dict(exited=True)
        print("interior exit", flush=True)
        torch.cuda.synchronize()
        frame = e._decode_active(e.hist[0])
        canon = frame if e.restyler.active_style is None else e._decode_canonical(e.hist[0])
        e.current_display_rgb, e.current_canon_rgb = frame, canon
        style = e.restyler.active_style
        return {"frame": frame, "canon_frame": canon, "latency_ms": 0.0, "fps": 0.0, "cam_pos": (m.cam_x, m.cam_y),
                "player_vpos": (m.player_vx, m.player_vy), "moved": True, "active_arch": e.active_arch,
                "active_style": None if style is None else style.split("::")[-1],
                "worldmem_attn": e.use_worldmem_attn, "num_edits": len(m.edits)}
