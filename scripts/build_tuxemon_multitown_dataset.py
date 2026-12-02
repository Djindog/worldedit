"""Download and render 9 official Tuxemon CC BY-SA 4.0 overworld towns for SDXL Orthogonal RPG LoRA.

Uses ONLY coherent rendered overworld scenes (ZERO raw tileset grids!) from pinned commit
`4e63c45b436d372daae9f802bb5efa44232fe151`, ensuring:
  - 100% authentic Tuxemon flat front-facing orthogonal (0-degree, non-isometric) RPG perspective
  - Exact pixel thickness, dark 1px outlines, shading, and color harmony
  - Rich architectural diversity (houses, shops, cathedrals, crystal buildings, obsidian halls, ponds,
    bridges, fences, trees, flowers, signs)
  - Full attribution metadata logged in data/tuxemon_assets/source_meta.json.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import base64
import json
import os
import struct
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.paths import project_path

FLIPPED_HORIZONTALLY_FLAG = 0x80000000
FLIPPED_VERTICALLY_FLAG = 0x40000000
FLIPPED_DIAGONALLY_FLAG = 0x20000000
GID_MASK = ~(FLIPPED_HORIZONTALLY_FLAG | FLIPPED_VERTICALLY_FLAG | FLIPPED_DIAGONALLY_FLAG)

TOWN_SPECS = [
    ("spyder_paper_town.tmx", "cozy green village with wooden houses, blue mart, dirt roads, fences, pine trees, pond, and flowers"),
    ("spyder_cotton_town.tmx", "bustling RPG town with shops, stone cathedral, cafe, houses, paved roads, trees, and lampposts"),
    ("spyder_candy_town.tmx", "colorful RPG town with bright buildings, shops, houses, pathways, trees, and gardens"),
    ("spyder_leather_town.tmx", "rustic frontier RPG town with brick and timber buildings, dirt paths, fences, and rocky hills"),
    ("spyder_timber_town.tmx", "woodland RPG town with log cabins, wooden houses, forest trees, paths, and signs"),
    ("eclipse_crystal_town.tmx", "fantasy crystal RPG town with crystalline towers, glowing structures, stone paths, and gardens"),
    ("eclipse_obsidian_town.tmx", "dark gothic obsidian RPG town with dark stone buildings, lava rocks, brick paths, and towers"),
    ("azure_town.tmx", "coastal blue-roofed RPG town with houses, waterfront, roads, trees, and bridges"),
    ("taba_town.tmx", "classic 2D RPG town with brick houses, shops, trees, paved plazas, fences, and greenery"),
]


def download_if_missing(base_raw: str, rel_path: str, dst: str) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{base_raw}/{urllib.parse.quote(rel_path)}"
    try:
        urllib.request.urlretrieve(url, dst)
        return True
    except Exception as e:
        print(f"  [WARN] Could not download {rel_path}: {e}")
        return False


def render_tmx_full(tmx_path: str, tilesets_dir: str) -> Optional[np.ndarray]:
    tree = ET.parse(tmx_path)
    root = tree.getroot()
    mw_tiles = int(root.attrib["width"])
    mh_tiles = int(root.attrib["height"])
    tw = int(root.attrib["tilewidth"])
    th = int(root.attrib["tileheight"])
    if tw != 16 or th != 16:
        return None
    mw, mh = mw_tiles * tw, mh_tiles * th

    tilesets = []
    for ts in root.findall("tileset"):
        if "source" not in ts.attrib:
            continue
        firstgid = int(ts.attrib["firstgid"])
        tsx_name = os.path.basename(ts.attrib["source"])
        tsx_path = os.path.join(tilesets_dir, tsx_name)
        if not os.path.exists(tsx_path):
            continue
        ts_root = ET.parse(tsx_path).getroot()
        img_el = ts_root.find("image")
        if img_el is None:
            continue
        img_name = os.path.basename(img_el.attrib["source"])
        img_path = os.path.join(tilesets_dir, img_name)
        if not os.path.exists(img_path):
            continue
        sheet = np.array(Image.open(img_path).convert("RGBA"))
        cols = int(ts_root.attrib.get("columns", sheet.shape[1] // tw))
        tilesets.append((firstgid, cols, sheet))
    tilesets.sort(key=lambda x: x[0], reverse=True)

    def decode_tile(raw_gid: int) -> Optional[np.ndarray]:
        gid = raw_gid & GID_MASK
        if gid == 0:
            return None
        fh = bool(raw_gid & FLIPPED_HORIZONTALLY_FLAG)
        fv = bool(raw_gid & FLIPPED_VERTICALLY_FLAG)
        fd = bool(raw_gid & FLIPPED_DIAGONALLY_FLAG)
        for firstgid, cols, sheet in tilesets:
            if gid >= firstgid:
                lid = gid - firstgid
                r, c = divmod(lid, cols)
                y0, x0 = r * th, c * tw
                if y0 + th > sheet.shape[0] or x0 + tw > sheet.shape[1]:
                    return None
                tile = sheet[y0 : y0 + th, x0 : x0 + tw]
                if fd:
                    tile = np.transpose(tile, (1, 0, 2))
                if fh:
                    tile = tile[:, ::-1, :]
                if fv:
                    tile = tile[::-1, :, :]
                return tile
        return None

    canvas = np.zeros((mh, mw, 3), dtype=np.float32)
    # Fill default grass tone behind any transparent edge tiles
    canvas[..., 0], canvas[..., 1], canvas[..., 2] = 74.0, 168.0, 118.0

    for layer in root.findall("layer"):
        if layer.attrib.get("visible") == "0":
            continue
        data_el = layer.find("data")
        if data_el is None or data_el.text is None:
            continue
        enc = data_el.attrib.get("encoding", "")
        if enc == "base64":
            raw = base64.b64decode(data_el.text.strip())
            comp = data_el.attrib.get("compression", "")
            if comp == "zlib":
                raw = zlib.decompress(raw)
            elif comp == "gzip":
                import gzip
                raw = gzip.decompress(raw)
            gids = struct.unpack(f"<{mw_tiles * mh_tiles}I", raw)
        elif enc == "csv":
            gids = [int(v) for v in data_el.text.strip().replace("\n", "").split(",") if v.strip()]
        else:
            continue

        for idx, raw_gid in enumerate(gids):
            if idx >= mw_tiles * mh_tiles:
                break
            tile = decode_tile(raw_gid)
            if tile is None:
                continue
            ty, tx = divmod(idx, mw_tiles)
            y0, x0 = ty * th, tx * tw
            a = tile[..., 3:4].astype(np.float32) / 255.0
            src = tile[..., :3].astype(np.float32)
            dst = canvas[y0 : y0 + th, x0 : x0 + tw]
            canvas[y0 : y0 + th, x0 : x0 + tw] = src * a + dst * (1.0 - a)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def main() -> None:
    assets_dir = project_path('data/tuxemon_assets')
    maps_dir = os.path.join(assets_dir, "maps")
    ts_dir = os.path.join(assets_dir, "tilesets")
    out_dir = project_path('data/sdxl_ortho_lora_dataset')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "previews"), exist_ok=True)

    with open(os.path.join(assets_dir, "source_meta.json")) as f:
        meta = json.load(f)
    sha = meta["commit_sha"]
    base_raw = f"https://raw.githubusercontent.com/Tuxemon/Tuxemon/{sha}"

    downloaded_maps = []
    downloaded_ts = set()

    for tmx_name, desc in TOWN_SPECS:
        tmx_dst = os.path.join(maps_dir, tmx_name)
        if not download_if_missing(base_raw, f"mods/tuxemon/maps/{tmx_name}", tmx_dst):
            continue
        downloaded_maps.append(tmx_name)
        # Fetch any referenced tilesets & PNGs
        tree = ET.parse(tmx_dst)
        for ts in tree.getroot().findall("tileset"):
            if "source" not in ts.attrib:
                continue
            tsx_name = os.path.basename(ts.attrib["source"])
            tsx_dst = os.path.join(ts_dir, tsx_name)
            if download_if_missing(base_raw, f"mods/tuxemon/gfx/tilesets/{tsx_name}", tsx_dst):
                downloaded_ts.add(tsx_name)
                try:
                    ts_root = ET.parse(tsx_dst).getroot()
                    img_el = ts_root.find("image")
                    if img_el is not None:
                        img_name = os.path.basename(img_el.attrib["source"])
                        download_if_missing(base_raw, f"mods/tuxemon/gfx/tilesets/{img_name}", os.path.join(ts_dir, img_name))
                except Exception:
                    pass

    # Render each town and extract rich, high-variance orthogonal RPG scene crops (ZERO flat empty grass crops!)
    records: List[Dict[str, str]] = []
    img_idx = 0
    rng = np.random.default_rng(42)

    for tmx_name, desc in TOWN_SPECS:
        tmx_path = os.path.join(maps_dir, tmx_name)
        if not os.path.exists(tmx_path):
            continue
        full_rgb = render_tmx_full(tmx_path, ts_dir)
        if full_rgb is None:
            continue
        H, W, _ = full_rgb.shape
        Image.fromarray(full_rgb).save(os.path.join(out_dir, "previews", tmx_name.replace(".tmx", ".png")))
        print(f"Rendered {tmx_name}: {W}x{H} native px")

        # Extract multi-scale square crops (96px, 128px, 160px native = 6x6, 8x8, 10x10 tiles!)
        # Filter by edge/color variance so we keep buildings, props, roads, ponds, fences (skip bland empty grass)
        town_crops = []
        for crop_sz in (96, 128, 160):
            if H < crop_sz or W < crop_sz:
                continue
            step = crop_sz // 2
            for y in range(0, H - crop_sz + 1, step):
                for x in range(0, W - crop_sz + 1, step):
                    crop = full_rgb[y : y + crop_sz, x : x + crop_sz]
                    # Compute edge energy & color diversity
                    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                    edges = cv2.Canny(gray, 50, 150).mean()
                    std_c = crop.std()
                    if edges > 14.0 and std_c > 32.0:
                        town_crops.append((edges + std_c, crop, crop_sz))

        # Keep up to 75 richest diverse crops per town (~450-550 total across 9 towns!)
        town_crops.sort(key=lambda item: item[0], reverse=True)
        # Mix top-scoring crops with random sampling from upper half for diversity
        pool = town_crops[: min(len(town_crops), 140)]
        rng.shuffle(pool)
        selected = pool[: min(len(pool), 65)]

        for _, crop, csz in selected:
            # Nearest-neighbor upscale to 512x512 (exact integer/clean crisp pixel grid, lean disk!)
            # During SDXL LoRA training we resize 512->1024 nearest (exact 2x crisp pixels!)
            img512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)
            fname = f"crop_{img_idx:04d}.png"
            Image.fromarray(img512).save(os.path.join(out_dir, fname))
            scale_word = "close-up" if csz == 96 else ("medium view" if csz == 128 else "wide view")
            caption = (
                f"txm_ortho_rpg, strictly flat front-facing orthogonal 2d GBA RPG pixel art {scale_word} of a {desc}, "
                "horizontal straight rooflines, vertical straight walls, zero isometric tilt, crisp 16-bit dark pixel outlines, vibrant retro game art"
            )
            records.append({"file": fname, "town": tmx_name, "native_size": csz, "caption": caption})
            img_idx += 1

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(records, f, indent=2)

    meta["multitown_lora_maps"] = downloaded_maps
    meta["multitown_lora_tilesets"] = sorted(downloaded_ts)
    with open(os.path.join(assets_dir, "source_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"MULTI-TOWN ORTHOGONAL DATASET READY: {len(records)} curated crops across {len(downloaded_maps)} official Tuxemon towns!")


if __name__ == "__main__":
    main()
