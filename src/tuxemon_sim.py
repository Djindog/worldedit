"""Headless Tuxemon Paper Town renderer & trajectory simulator for training data collection.

STRICT RULE COMPLIANCE (CreativeGen Section 5.3):
This module is used EXCLUSIVELY for offline training data collection and evaluation benchmarks.
It is NEVER imported or called during World Model inference.

Asset attribution:
Tuxemon (GPLv3 code / CC BY-SA 4.0 graphics), https://github.com/Tuxemon/Tuxemon
Exact commit SHA and per-file metadata recorded in data/tuxemon_assets/source_meta.json.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.paths import project_path

# Actions: 0=IDLE, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT
ACTION_IDLE = 0
ACTION_UP = 1
ACTION_DOWN = 2
ACTION_LEFT = 3
ACTION_RIGHT = 4
ACTION_NAMES = ["IDLE", "UP", "DOWN", "LEFT", "RIGHT"]

# Facing indices matching adventurer_overworld.png rows:
# Row 0 = DOWN, Row 1 = LEFT, Row 2 = RIGHT, Row 3 = UP
FACING_DOWN = 0
FACING_LEFT = 1
FACING_RIGHT = 2
FACING_UP = 3

ACTION_TO_FACING = {
    ACTION_DOWN: FACING_DOWN,
    ACTION_LEFT: FACING_LEFT,
    ACTION_RIGHT: FACING_RIGHT,
    ACTION_UP: FACING_UP,
}

ACTION_TO_DIR = {
    ACTION_IDLE: (0, 0),
    ACTION_UP: (0, -1),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_RIGHT: (1, 0),
}

# Tiled GID flip flags
FLIPPED_HORIZONTALLY_FLAG = 0x80000000
FLIPPED_VERTICALLY_FLAG = 0x40000000
FLIPPED_DIAGONALLY_FLAG = 0x20000000
GID_MASK = ~(FLIPPED_HORIZONTALLY_FLAG | FLIPPED_VERTICALLY_FLAG | FLIPPED_DIAGONALLY_FLAG)


@dataclass
class SimState:
    x: int  # player foot-tile top-left x in native map pixels (0..map_w-16)
    y: int  # player foot-tile top-left y in native map pixels (0..map_h-16)
    facing: int  # 0=DOWN, 1=LEFT, 2=RIGHT, 3=UP
    walk_step: int  # rolling animation phase (0..3)
    moving: bool  # whether last step moved
    collided: bool  # whether last movement was blocked


class PaperTownSimulator:
    """Authentic headless simulator for Tuxemon's spyder_paper_town.tmx.

    Resolution & scale design:
    - Native tile size: 16x16 px. Map size: 40x20 tiles = 640x320 native px.
    - Scale factor: 2x -> each tile is 32x32 display px (4x4 SD2 VAE latents).
    - Viewport: 256x256 display px (128x128 native px = 8x8 tiles).
    - Step size: 4 native px = 8 display px = EXACTLY 1 SD2 VAE latent pixel per frame!
      (4 frames per tile -> smooth classic 2D RPG walking animation at 16-20 FPS).
    """

    def __init__(
        self,
        assets_dir: str = project_path('data/tuxemon_assets'),
        viewport_w_native: int = 192,
        viewport_h_native: int = 128,
        scale: int = 2,
        step_native: int = 4,
        map_stack: Optional[List[str]] = None,
    ) -> None:
        self.assets_dir = assets_dir
        self.viewport_w_native = viewport_w_native
        self.viewport_h_native = viewport_h_native
        self.scale = scale
        self.viewport_w = viewport_w_native * scale
        self.viewport_h = viewport_h_native * scale
        self.step_native = step_native

        if map_stack is None:
            map_stack = ["spyder_paper_town.tmx"]
        self.map_stack = list(map_stack)
        tmx_paths = [os.path.join(assets_dir, "maps", m) for m in self.map_stack]
        self._load_stitched_maps(tmx_paths)
        self._load_player_sprites(
            os.path.join(assets_dir, "sprites", "adventurer_overworld.png")
        )
        self._build_walkable_positions()

    def _load_single_map(self, tmx_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
        tree = ET.parse(tmx_path)
        root = tree.getroot()
        map_tiles_w = int(root.attrib["width"])
        map_tiles_h = int(root.attrib["height"])
        tile_w = int(root.attrib["tilewidth"])
        tile_h = int(root.attrib["tileheight"])
        map_w = map_tiles_w * tile_w
        map_h = map_tiles_h * tile_h

        # Load tilesets sorted by descending firstgid for lookup + per-tile enter_from collision metadata
        tilesets = []
        for ts in root.findall("tileset"):
            firstgid = int(ts.attrib["firstgid"])
            tsx_name = os.path.basename(ts.attrib["source"])
            tsx_path = os.path.join(self.assets_dir, "tilesets", tsx_name)
            ts_root = ET.parse(tsx_path).getroot()
            img_el = ts_root.find("image")
            img_name = os.path.basename(img_el.attrib["source"])
            img_path = os.path.join(self.assets_dir, "tilesets", img_name)
            sheet = np.array(Image.open(img_path).convert("RGBA"))
            columns = int(ts_root.attrib.get("columns", sheet.shape[1] // tile_w))
            tile_props: Dict[int, Dict[str, str]] = {}
            for tile_el in ts_root.findall("tile"):
                tid = int(tile_el.attrib["id"])
                pdict: Dict[str, str] = {}
                for p in tile_el.findall(".//property"):
                    pdict[p.attrib["name"]] = p.attrib.get("value", "")
                if pdict:
                    tile_props[tid] = pdict
            tilesets.append((firstgid, columns, sheet, tile_props, tsx_name))
        tilesets.sort(key=lambda item: item[0], reverse=True)

        def decode_tile(raw_gid: int) -> Tuple[Optional[np.ndarray], Dict[str, str], str]:
            gid = raw_gid & GID_MASK
            if gid == 0:
                return None, {}, ""
            fh = bool(raw_gid & FLIPPED_HORIZONTALLY_FLAG)
            fv = bool(raw_gid & FLIPPED_VERTICALLY_FLAG)
            fd = bool(raw_gid & FLIPPED_DIAGONALLY_FLAG)
            for firstgid, cols, sheet, tile_props, tsx_name in tilesets:
                if gid >= firstgid:
                    lid = gid - firstgid
                    r, c = divmod(lid, cols)
                    y0, x0 = r * tile_h, c * tile_w
                    tile = sheet[y0 : y0 + tile_h, x0 : x0 + tile_w]
                    if fd:
                        tile = np.transpose(tile, (1, 0, 2))
                    if fh:
                        tile = tile[:, ::-1, :]
                    if fv:
                        tile = tile[::-1, :, :]
                    return tile, tile_props.get(lid, {}), tsx_name
            return None, {}, ""

        ground = np.zeros((map_h, map_w, 4), dtype=np.uint8)
        ground[..., 3] = 255
        above = np.zeros((map_h, map_w, 4), dtype=np.uint8)
        tile_blocked = np.zeros((map_tiles_h, map_tiles_w), dtype=bool)
        tile_has_bridge = np.zeros((map_tiles_h, map_tiles_w), dtype=bool)

        for layer in root.findall("layer"):
            name = layer.attrib.get("name", "")
            is_above = "above" in name.lower()
            data_el = layer.find("data")
            raw = base64.b64decode(data_el.text.strip())
            if data_el.attrib.get("compression") == "zlib":
                raw = zlib.decompress(raw)
            gids = struct.unpack(f"<{map_tiles_w * map_tiles_h}I", raw)
            target = above if is_above else ground

            for idx, raw_gid in enumerate(gids):
                tile, props, tsx_name = decode_tile(raw_gid)
                if tile is None:
                    continue
                ty, tx = divmod(idx, map_tiles_w)
                y0, x0 = ty * tile_h, tx * tile_w

                if "city_and_country" in tsx_name and "enter_from" in props:
                    dirs = {d.strip() for d in props["enter_from"].split(",") if d.strip()}
                    if "up" in dirs and "down" in dirs:
                        tile_has_bridge[ty, tx] = True
                if "surfable" in props:
                    tile_blocked[ty, tx] = True
                elif "enter_from" in props:
                    ef = props["enter_from"].strip()
                    dirs = {d.strip() for d in ef.split(",") if d.strip()}
                    if len(dirs) < 4:
                        tile_blocked[ty, tx] = True
                elif "water" in tsx_name:
                    tile_blocked[ty, tx] = True

                alpha = tile[..., 3:4].astype(np.float32) / 255.0
                if target is ground:
                    dst = target[y0 : y0 + tile_h, x0 : x0 + tile_w, :3].astype(np.float32)
                    src = tile[..., :3].astype(np.float32)
                    target[y0 : y0 + tile_h, x0 : x0 + tile_w, :3] = np.clip(
                        src * alpha + dst * (1.0 - alpha), 0, 255
                    ).astype(np.uint8)
                else:
                    dst_a = target[y0 : y0 + tile_h, x0 : x0 + tile_w, 3:4].astype(np.float32) / 255.0
                    out_a = alpha + dst_a * (1.0 - alpha)
                    dst_rgb = target[y0 : y0 + tile_h, x0 : x0 + tile_w, :3].astype(np.float32)
                    src_rgb = tile[..., :3].astype(np.float32)
                    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
                    out_rgb = (src_rgb * alpha + dst_rgb * dst_a * (1.0 - alpha)) / safe_a
                    target[y0 : y0 + tile_h, x0 : x0 + tile_w, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
                    target[y0 : y0 + tile_h, x0 : x0 + tile_w, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

        col = np.zeros((map_h, map_w), dtype=bool)
        for ty in range(map_tiles_h):
            for tx in range(map_tiles_w):
                if tile_blocked[ty, tx] and not tile_has_bridge[ty, tx]:
                    col[ty * tile_h : (ty + 1) * tile_h, tx * tile_w : (tx + 1) * tile_w] = True

        for og in root.findall("objectgroup"):
            if og.attrib.get("name", "").lower() == "collisions":
                for obj in og.findall("object"):
                    x = int(round(float(obj.attrib["x"])))
                    y = int(round(float(obj.attrib["y"])))
                    w = int(round(float(obj.attrib.get("width", 16))))
                    h = int(round(float(obj.attrib.get("height", 16))))
                    x0, y0 = max(0, x), max(0, y)
                    x1, y1 = min(map_w, x + w), min(map_h, y + h)
                    col[y0:y1, x0:x1] = True

        return ground[..., :3].copy(), above.copy(), col, map_tiles_w, map_tiles_h, tile_w, tile_h

    def _load_stitched_maps(self, tmx_paths: List[str]) -> None:
        """Stitch one or more vertically adjacent Tuxemon maps into one seamless continuous world."""
        grounds, aboves, cols = [], [], []
        self.zone_y_ranges: List[Tuple[str, int, int]] = []
        y_off_tiles = 0
        for p in tmx_paths:
            g, a, c, tw_n, th_n, tw, th = self._load_single_map(p)
            grounds.append(g)
            aboves.append(a)
            cols.append(c)
            self.zone_y_ranges.append((os.path.basename(p), y_off_tiles, y_off_tiles + th_n))
            y_off_tiles += th_n
            self.map_tiles_w = tw_n
            self.tile_w = tw
            self.tile_h = th

        self.map_tiles_h = y_off_tiles
        self.map_w = self.map_tiles_w * self.tile_w
        self.map_h = self.map_tiles_h * self.tile_h
        self.ground_rgb = np.concatenate(grounds, axis=0)
        self.above_rgba = np.concatenate(aboves, axis=0)
        self.collision_mask = np.concatenate(cols, axis=0)

        # Keep player inside the OUTER world border only (internal map-to-map roads stay 100% seamless & walkable!)
        self.collision_mask[: self.tile_h, :] = True
        self.collision_mask[self.map_h - self.tile_h :, :] = True
        self.collision_mask[:, : self.tile_w] = True
        self.collision_mask[:, self.map_w - self.tile_w :] = True

        # Default spawn: Paper Town central road (always the bottom zone if Paper Town is stacked!)
        paper_y0 = 0
        for name, zy0, _ in self.zone_y_ranges:
            if "paper_town" in name:
                paper_y0 = zy0
                break
        self.default_spawn_tile = (14, paper_y0 + 9)

    def _load_player_sprites(self, sprite_path: str) -> None:
        sheet = np.array(Image.open(sprite_path).convert("RGBA"))
        # 4 rows (DOWN, LEFT, RIGHT, UP) x 3 cols (walk_l, idle, walk_r), each 16x32
        self.sprites: Dict[Tuple[int, int], np.ndarray] = {}
        for row in range(4):
            for col in range(3):
                self.sprites[(row, col)] = sheet[row * 32 : (row + 1) * 32, col * 16 : (col + 1) * 16].copy()

    def _build_walkable_positions(self) -> None:
        """Precompute valid tile-aligned spawn positions reachable via BFS from Paper Town main road."""
        start = self.default_spawn_tile
        visited = set()
        queue = [start]
        visited.add(start)
        while queue:
            tx, ty = queue.pop(0)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = tx + dx, ty + dy
                if 1 <= nx < self.map_tiles_w - 1 and 1 <= ny < self.map_tiles_h - 1:
                    if (nx, ny) not in visited and not self.collides(nx * self.tile_w, ny * self.tile_h):
                        visited.add((nx, ny))
                        queue.append((nx, ny))
        self.walkable_spawns: List[Tuple[int, int]] = sorted(
            (tx * self.tile_w, ty * self.tile_h) for (tx, ty) in visited
        )

    def collides(self, x: int, y: int) -> bool:
        """Check whether a 16x16 player footprint at (x, y) overlaps any collision box."""
        if x < 0 or y < 0 or x + self.tile_w > self.map_w or y + self.tile_h > self.map_h:
            return True
        return bool(self.collision_mask[y : y + self.tile_h, x : x + self.tile_w].any())

    def get_camera(self, x: int, y: int) -> Tuple[int, int]:
        """Compute top-left camera origin (cam_x, cam_y) in native pixels, clamped to map bounds."""
        cx = x + self.tile_w // 2 - self.viewport_w_native // 2
        cy = y + self.tile_h // 2 - self.viewport_h_native // 2
        cx = max(0, min(self.map_w - self.viewport_w_native, cx))
        cy = max(0, min(self.map_h - self.viewport_h_native, cy))
        return int(cx), int(cy)

    def reset(self, x: Optional[int] = None, y: Optional[int] = None, facing: int = FACING_DOWN, rng: Optional[np.random.Generator] = None) -> SimState:
        if x is None or y is None:
            if rng is None:
                # Default central Paper Town road spawn near houses
                x, y = self.default_spawn_tile[0] * self.tile_w, self.default_spawn_tile[1] * self.tile_h
                if self.collides(x, y):
                    x, y = self.walkable_spawns[len(self.walkable_spawns) // 2]
            else:
                idx = int(rng.integers(0, len(self.walkable_spawns)))
                x, y = self.walkable_spawns[idx]
        return SimState(x=x, y=y, facing=facing, walk_step=0, moving=False, collided=False)

    def step(self, state: SimState, action: int) -> SimState:
        if action == ACTION_IDLE:
            return SimState(
                x=state.x,
                y=state.y,
                facing=state.facing,
                walk_step=0,
                moving=False,
                collided=False,
            )

        facing = ACTION_TO_FACING[action]
        dx, dy = ACTION_TO_DIR[action]
        nx = state.x + dx * self.step_native
        ny = state.y + dy * self.step_native

        if not self.collides(nx, ny):
            return SimState(
                x=nx,
                y=ny,
                facing=facing,
                walk_step=(state.walk_step + 1) % 4,
                moving=True,
                collided=False,
            )
        else:
            # Blocked by obstacle: turn to face obstacle, stay in place
            return SimState(
                x=state.x,
                y=state.y,
                facing=facing,
                walk_step=0,
                moving=False,
                collided=True,
            )

    def render_native(
        self,
        state: SimState,
        ground_override: Optional[np.ndarray] = None,
        above_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render a (viewport_h_native, viewport_w_native, 3) uint8 native-res frame."""
        cam_x, cam_y = self.get_camera(state.x, state.y)
        g_src = self.ground_rgb if ground_override is None else ground_override
        a_src = self.above_rgba if above_override is None else above_override

        frame = g_src[
            cam_y : cam_y + self.viewport_h_native,
            cam_x : cam_x + self.viewport_w_native,
        ].copy()

        # Select walk frame: cycle [0, 1, 2, 1] while moving, else 1 (idle)
        walk_cycle = (0, 1, 2, 1)
        col = walk_cycle[state.walk_step] if state.moving else 1
        spr = self.sprites[(state.facing, col)]  # (32, 16, 4)

        # Draw player sprite anchored so bottom 16x16 aligns with foot tile (x, y)
        px = state.x - cam_x
        py = state.y - cam_y - self.tile_h  # sprite is 32px tall, feet in lower 16px

        sx0, sy0 = max(0, -px), max(0, -py)
        dx0, dy0 = max(0, px), max(0, py)
        w = min(16 - sx0, self.viewport_w_native - dx0)
        h = min(32 - sy0, self.viewport_h_native - dy0)
        if w > 0 and h > 0:
            sub = spr[sy0 : sy0 + h, sx0 : sx0 + w]
            mask = sub[..., 3:4] > 127
            dst = frame[dy0 : dy0 + h, dx0 : dx0 + w]
            frame[dy0 : dy0 + h, dx0 : dx0 + w] = np.where(mask, sub[..., :3], dst)

        # Overlay Above-Player layer (rooftops, treetops)
        abv = a_src[
            cam_y : cam_y + self.viewport_h_native,
            cam_x : cam_x + self.viewport_w_native,
        ]
        abv_alpha = abv[..., 3:4] > 127
        frame = np.where(abv_alpha, abv[..., :3], frame)
        return frame

    def render(
        self,
        state: SimState,
        ground_override: Optional[np.ndarray] = None,
        above_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render a (viewport_px, viewport_px, 3) uint8 frame using exact nearest-neighbor pixel scaling."""
        native = self.render_native(state, ground_override=ground_override, above_override=above_override)
        if self.scale == 1:
            return native
        return np.repeat(np.repeat(native, self.scale, axis=0), self.scale, axis=1)

    def render_full_map(self, show_collisions: bool = False) -> np.ndarray:
        """Render the full Paper Town map for inspection."""
        img = self.ground_rgb.copy()
        abv_mask = self.above_rgba[..., 3:4] > 127
        img = np.where(abv_mask, self.above_rgba[..., :3], img)
        if show_collisions:
            red = np.zeros_like(img)
            red[..., 0] = 255
            img = np.where(self.collision_mask[..., None], (0.65 * img + 0.35 * red).astype(np.uint8), img)
        return img


if __name__ == "__main__":
    sim = PaperTownSimulator()
    os.makedirs(project_path('outputs/sim_check'), exist_ok=True)
    full = sim.render_full_map(show_collisions=False)
    full_col = sim.render_full_map(show_collisions=True)
    Image.fromarray(full).save(project_path('outputs/sim_check/paper_town_full.png'))
    Image.fromarray(full_col).save(project_path('outputs/sim_check/paper_town_collisions.png'))
    st = sim.reset()
    frame = sim.render(st)
    Image.fromarray(frame).save(project_path('outputs/sim_check/sample_viewport.png'))
    print(f"Map: {sim.map_w}x{sim.map_h} native ({sim.map_tiles_w}x{sim.map_tiles_h} tiles)")
    print(f"Walkable tile spawns: {len(sim.walkable_spawns)}, default spawn: ({st.x}, {st.y}), cam: {sim.get_camera(st.x, st.y)}")
    print(f"Viewport shape: {frame.shape}")
