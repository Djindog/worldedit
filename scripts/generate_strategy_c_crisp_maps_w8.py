"""Generate Wave 8 full-map teachers and aligned Strategy C latents."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_strategy_c_data import DATA, encode, load_sd2, pose_metadata, trajectories
from scripts.generate_strategy_c_maps import NEGATIVE, THEME_ROWS, build_theme_inputs, load_pipeline, translate
from src.tuxemon_sim import PaperTownSimulator
from src.unseen_benchmarks import audit_wave8_prompts, audit_teacher_prompts

OLD = DATA / "maps_24"
SEEN = DATA / "maps_24_crisp_w8"
QA = ROOT / "outputs/wave8"
CACHE = Path("/tmp/w8_fullmaps_rgb")
LATENT = (4, 32, 48)
MAP = (320, 640, 3)
SUFFIX = ("16-bit SNES RPG town map, strictly flat top-down orthogonal pixel art, "
          "horizontal rooflines, zero isometric tilt, crisp dark pixel outlines")


@dataclass(frozen=True)
class World:
    family: str
    town: str
    buildings: str
    roads: str
    plants: str
    palette: tuple
    clean_green: bool = False
    snow: bool = False
    is_aqua: bool = False

    @property
    def teacher(self):
        return f"txm_ortho_rpg, {self.town}, {self.buildings}, {self.roads}, {self.plants}, {SUFFIX}"

    @property
    def prompts(self):
        t, b, r, p = self.town, self.buildings, self.roads, self.plants
        return (f"{t} with {b}, {r}, and {p}, 16-bit SNES RPG top-down pixel art",
                f"16-bit orthogonal RPG pixel art {t}, {b} along {r}, {p}",
                f"{p.capitalize()}, {r}, and {b} define this {t}, 16-bit pixel art",
                f"Transform the town into a {t} with {b}, {r}, and {p}.")


@dataclass(frozen=True)
class Family:
    name: str
    town: str
    buildings: tuple
    streets: tuple  # Each road surface is paired with its bordering ground cover.
    palette: tuple
    clean_green: bool = False
    snow: bool = False
    is_aqua: bool = False


FAMILIES = (
    Family("arid_sandstone", "dry sandstone trading post",
           ("adobe barrel vaults", "ochre rock arcades", "clay bell towers", "sunbaked brick inns", "striped rammed earth homes"),
           (("rippled sand walks", "bare dune banks"), ("buff stone ramps", "ochre agave beds"),
            ("ochre gravel trails", "tawny yucca spears"), ("clay cart tracks", "blond tussocks"),
            ("red slab terraces", "dry salt flats"), ("worn brick alleys", "russet thorn scrub")),
           ((194, 139, 87), (217, 174, 116), (226, 192, 137)), True),
    Family("frost_polar", "Polar timber lodge village",
           ("steep fir gables", "frosted log bunkhouses", "blue shingle shelters", "white birch cottages", "rime capped halls"),
           (("packed snow trails", "silver firs"), ("ice slab walks", "snowdrift banks"),
            ("frosted plank roads", "white willow thickets"), ("blue gravel tracks", "powdered spruce"),
            ("frozen creek crossings", "rimy sedges"), ("snowy stone stairs", "windblown snowfields")),
           ((142, 121, 104), (166, 194, 216), (235, 241, 250)), True, snow=True),
    Family("lagoon_aqua", "tidal lagoon settlement",
           ("scalloped shell huts", "driftwood stilt homes", "sea glass domes", "pearl tiled cabins", "wave crest pavilions"),
           (("pebble causeways", "turquoise shallows"), ("shell grit walks", "cobalt sea fans"),
            ("plank bridges", "blue tidal pools"), ("wet stone steps", "teal eelgrass"),
            ("rope boardwalks", "pale sponge beds"), ("tidal gravel bars", "sapphire anemones")),
           ((118, 177, 195), (158, 198, 204), (65, 151, 174)), True, is_aqua=True),
    Family("volcanic_forge", "caldera forge district",
           ("black pumice kilns", "basalt smithies", "scoria furnace sheds", "obsidian smelters", "cinder block foundries"),
           (("clinker walks", "orange ember crust"), ("scorched iron ramps", "glowing lava rills"),
            ("pumice steps", "red ash banks"), ("slag wagonways", "sulfur terraces"),
            ("basalt causeways", "burnt thorn scrub"), ("cracked firebrick roads", "molten seams")),
           ((79, 65, 72), (162, 85, 54), (111, 57, 44)), True),
    Family("east_asian_blossom", "blossom garden hamlet",
           ("lacquered tea houses", "curved blue tile halls", "cedar gate lodges", "vermilion pavilions", "black tiled inns"),
           (("pale gravel walks", "green lawns under cherry boughs"), ("slate stepping stones", "moss and flowering plum"),
            ("clay brick terraces", "willow lawns"), ("pebble mosaic courts", "pink azaleas in turf"),
            ("gray garden stairs", "camellia hedges"), ("timber footways", "bamboo and white petals")),
           ((133, 92, 72), (191, 182, 159), (83, 144, 91))),
    Family("scifi_cyber", "electric transit district",
           ("neon grid towers", "violet alloy pods", "cyan antenna blocks", "chrome relay stations", "backlit glass arcades"),
           (("graphite panel walks", "cyan diode beds"), ("magnetic tram lanes", "violet light strips"),
            ("alloy grid ramps", "fiber optic reeds"), ("rubberized avenues", "blue signal pylons"),
            ("lit glass bridges", "magenta solar fins"), ("steel service alleys", "indigo cable coils")),
           ((108, 87, 154), (64, 65, 89), (100, 82, 159)), True, is_aqua=True),
    Family("stone_marble_abbey", "hilltop abbey close",
           ("limestone cloisters", "white marble chapels", "granite chapter houses", "slate roofed dormitories", "chalk ashlar halls"),
           (("worn flagstones", "cypress rows"), ("limestone steps", "boxwood knots"),
            ("gray mosaic walks", "ivy borders"), ("gravel courts", "rosemary mounds"),
            ("slate causeways", "yew hedges"), ("chert cobbles", "sage beds")),
           ((162, 158, 151), (184, 176, 160), (88, 122, 81))),
    Family("metal_industrial", "rolling mill quarter",
           ("riveted iron sheds", "corrugated zinc depots", "copper sawtooth mills", "red brick engine houses", "steel truss workshops"),
           (("iron rail crossings", "scruffy nettle beds"), ("gritted service roads", "oily gravel lots"),
            ("concrete ramps", "birch saplings"), ("brick cartways", "scrap yards"),
            ("worn asphalt strips", "tall dock weeds"), ("steel plate alleys", "rusted pipe stacks")),
           ((151, 108, 83), (107, 105, 103), (106, 119, 88))),
    Family("amethyst_prism", "prism cutters quarter",
           ("amethyst shard halls", "violet geode domes", "quartz ribbed ateliers", "faceted lilac towers", "purple glass vaults"),
           (("mica flake roads", "violet shard beds"), ("polished quartz steps", "lilac crystal fans"),
            ("banded agate walks", "indigo splinters"), ("opal mosaic courts", "lavender fluorite clusters"),
            ("smoky glass ramps", "purple geodes"), ("chipped jasper lanes", "silvery druse fields")),
           ((151, 100, 184), (169, 151, 187), (131, 93, 164)), True),
    Family("autumn_woodland", "harvest woodland hamlet",
           ("oak frame cottages", "russet shingle lodges", "bark clad granaries", "cedar shake barns", "chestnut timber inns"),
           (("leaf strewn tracks", "red maples"), ("packed loam roads", "golden beeches"),
            ("timber steps", "rust bracken"), ("acorn gravel walks", "amber hazel copses"),
            ("brick winding lanes", "bronze oak leaves"), ("fieldstone trails", "rowan berry groves")),
           ((145, 96, 65), (180, 139, 91), (179, 92, 49))),
    Family("pastel_painted", "painted artists colony",
           ("peach plaster studios", "lilac clapboard shops", "butter yellow cottages", "powder blue ateliers", "rose enamel kiosks"),
           (("chalk mosaic walks", "lavender beds"), ("cream brick courts", "soft mint lawns"),
            ("pale tile steps", "apricot rose bushes"), ("painted boardwalks", "blue hydrangeas")),
           ((211, 162, 178), (214, 197, 171), (148, 178, 153))),
)

# Five building materials, two roads, four biomes. Keep each material's tint
# with its phrase so mixed-biome conditioning follows the actual caption.
HYBRID_ROOFS = (("ochre tile arcades", (191, 133, 87)), ("pewter roof inns", (143, 148, 159)),
                ("teak shingle homes", (143, 102, 76)), ("blue ceramic halls", (91, 122, 164)),
                ("white chalk cottages", (206, 202, 184)))
HYBRID_ROADS = (("red brick walks", (182, 127, 104)), ("pale gravel trails", (198, 190, 174)))
HYBRID_GROUNDS = (("windblown dune grass", (213, 188, 134), True, False),
                  ("snowy juniper flats", (233, 240, 249), True, True),
                  ("violet shard fields", (144, 110, 173), True, False),
                  ("mossy fern banks", (85, 136, 92), False, False))


def open_worlds():
    worlds = [World(f.name, f.town, b, road, ground, f.palette, f.clean_green, f.snow, f.is_aqua)
              for f in FAMILIES for b in f.buildings for road, ground in f.streets]
    for roof, roof_rgb in HYBRID_ROOFS:
        for road, road_rgb in HYBRID_ROADS:
            for ground, ground_rgb, clean, snow in HYBRID_GROUNDS:
                worlds.append(World("cross_biome_hybrid", "upland market borough", roof, road, ground,
                                    (roof_rgb, road_rgb, ground_rgb), clean, snow))
    return worlds


def seen_worlds():
    worlds = {}
    for key, town, buildings, roads, plants, palette, _ in THEME_ROWS[1:]:
        if key == "edo_sakura":
            plants = "green lawns dotted with pink flowering cherry trees"
        if key == "cyberpunk_neon":
            palette = (*palette[:2], (48, 145, 180))
        if key == "arabian_sandstone":
            palette = (*palette[:2], (211, 179, 123))
        clean = key in {"arabian_sandstone", "volcanic_obsidian", "cyberpunk_neon",
                        "crystal_arcane", "gothic_vampire"}
        worlds[key] = World(key, town, buildings, roads, plants, palette, clean,
                            is_aqua=(key == "cyberpunk_neon"))
    return worlds


def check_bank(worlds, seen):
    counts = {f.name: 30 for f in FAMILIES}
    counts.update(pastel_painted=20, cross_biome_hybrid=40)
    assert len(counts) == 12 and Counter(w.family for w in worlds) == counts
    assert len(worlds) == len({w.teacher for w in worlds}) == 360 and len(seen) == 23
    captions = [p for w in worlds for p in w.prompts]
    assert len(set(captions)) == len(captions) == 1440
    all_worlds = [*worlds, *seen.values()]
    audit_wave8_prompts(captions + [p for w in seen.values() for p in w.prompts])
    audit_teacher_prompts(w.teacher for w in all_worlds)


def outline_geometry(orig, blocked):
    assert orig.shape == MAP and orig.dtype == np.uint8 and blocked.shape == MAP[:2]
    gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    near = cv2.dilate(blocked.astype(np.uint8), np.ones((3, 3), np.uint8))
    return (gray < 95) & (cv2.magnitude(dx, dy) > 95) & (near > 0)


def pixel_snap_map(rgb_1280, orig_640, blocked_640, outline_mask, *, clean_green=False,
                   target_ground_rgb=None, is_aqua=False, unsharp_amt=0.85, outline_dark=0.72,
                   n_colors=64, snow=False):
    assert rgb_1280.shape == (640, 1280, 3) and rgb_1280.dtype == np.uint8
    rgb = cv2.resize(rgb_1280, (640, 320), interpolation=cv2.INTER_AREA)
    return snap_native_640(rgb, orig_640, blocked_640, outline_mask, clean_green=clean_green,
                           target_ground_rgb=target_ground_rgb, is_aqua=is_aqua, unsharp_amt=unsharp_amt,
                           outline_dark=outline_dark, n_colors=n_colors, snow=snow)


def snap_native_640(rgb, orig_640, blocked_640, outline_mask, *, clean_green=False,
                    target_ground_rgb=None, is_aqua=False, unsharp_amt=0.85, outline_dark=0.72,
                    n_colors=64, snow=False):
    assert rgb.shape == MAP and rgb.dtype == np.uint8
    assert orig_640.shape == MAP and blocked_640.shape == outline_mask.shape == MAP[:2]
    assert outline_mask.dtype == np.bool_
    rgb = cv2.bilateralFilter(rgb, d=3, sigmaColor=24, sigmaSpace=1.5)
    rgb = cv2.addWeighted(rgb, 1 + unsharp_amt, cv2.GaussianBlur(rgb, (0, 0), 0.55), -unsharp_amt, 0)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 4))
    lab[:, :, 0] = np.clip(0.60 * lab[:, :, 0] + 0.40 * clahe.apply(lab[:, :, 0]), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb = np.array(
        Image.fromarray(rgb).quantize(
            colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        ).convert("RGB")
    )
    rgb[outline_mask] = (rgb[outline_mask].astype(np.float32) * outline_dark).clip(0, 255).astype(np.uint8)
    if clean_green:
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        green = (h >= 34) & (h <= (82 if is_aqua else 92)) & (s >= 28)
        floor = 0.72 if snow else 0.45
        rgb[green] = (floor + (1 - floor) * (v[green, None] / 255.0)) * np.array(target_ground_rgb)
    assert rgb.shape == MAP and rgb.dtype == np.uint8 and rgb.std() >= 10.0
    return rgb


def load_teacher(lora_scale):
    from src.object_editor import _set_peft_lora_scale

    pipe, state = load_pipeline()
    _set_peft_lora_scale(pipe.unet, lora_scale)
    return pipe, state


def crisp_map(pipe, state, world, seed, orig, blocked, outline):
    struct, init = build_theme_inputs(orig, blocked, world.palette, size=(1280, 640), snow=world.snow)
    rgb_1280 = translate(
        pipe, state, struct, init, {"prompt": world.teacher, "negative_prompt": NEGATIVE}, seed,
        strength=0.80, pnp_frac=0.28, num_steps=24, guidance_scale=8.5, full_resolution=True,
    )
    return pixel_snap_map(rgb_1280, orig, blocked, outline, clean_green=world.clean_green,
                          target_ground_rgb=world.palette[2], is_aqua=world.is_aqua, snow=world.snow)


def route_bank(sim, length, seed):
    episodes, actions = trajectories(sim, 24, length, np.random.default_rng(seed))
    meta = pose_metadata(sim, episodes, actions)
    assert actions.shape == (24, length) and np.all(actions <= 4)
    assert len({(ep[0].x, ep[0].y) for ep in episodes}) == 24
    for ep in episodes:
        assert len(ep) == length
        for s in ep:
            assert not sim.collides(s.x, s.y) and 0 <= s.facing < 4 and 0 <= s.walk_step < 4
    assert np.all((0 <= meta["cam_x"]) & (meta["cam_x"] <= sim.map_w - sim.viewport_w_native))
    assert np.all((0 <= meta["cam_y"]) & (meta["cam_y"] <= sim.map_h - sim.viewport_h_native))
    boxes = meta["player_box"]
    assert boxes.shape == (24, length, 4)
    assert (boxes[..., :2] >= 0).all() and (boxes[..., :2] < boxes[..., 2:]).all()
    assert (boxes[..., 2:] <= [48, 32]).all()
    return episodes, meta


def seen_routes(sim, keys):
    episodes, meta = route_bank(sim, 120, 2026)
    old_lat = np.load(DATA / "traj_latents.npy", mmap_mode="r")
    assert old_lat.shape == (24, 24, 120, *LATENT) and old_lat.dtype == np.float16
    with np.load(DATA / "traj_meta.npz") as saved:
        assert saved["theme_keys"].tolist() == keys
        for name, value in meta.items():
            old = saved[name]
            assert old.shape == value.shape and old.dtype == value.dtype and old.tobytes() == value.tobytes(), name
    return episodes


def canonical_map(sim):
    ground = np.load(OLD / "original_ground.npy", mmap_mode="r")
    alpha = sim.above_rgba[..., 3:4].astype(np.float32) / 255
    assert np.array_equal(ground, np.rint(alpha * sim.above_rgba[..., :3] + (1 - alpha) * sim.ground_rgb))
    return ground


def check_pixels(orig, blocked):
    outline = outline_geometry(orig, blocked)
    dummy = np.full(MAP, 160, np.uint8)
    dummy[:, :320] = 40
    obstacle = np.zeros(MAP[:2], np.uint8)
    obstacle[20:80, 318] = 1
    expected = np.zeros_like(obstacle, dtype=bool)
    expected[19:81, 319] = True
    assert np.array_equal(outline_geometry(dummy, obstacle), expected)
    for rgb, mask, edges in [(dummy, obstacle, expected), (orig, blocked, outline)]:
        assert edges.any() and not edges.all()
        enlarged = cv2.resize(rgb, (1280, 640), interpolation=cv2.INTER_NEAREST)
        base = snap_native_640(rgb, rgb, mask, edges, outline_dark=1.0)
        snapped = snap_native_640(rgb, rgb, mask, edges)
        assert np.array_equal(pixel_snap_map(enlarged, rgb, mask, edges), snapped)
        assert np.array_equal(snapped[~edges], base[~edges])
        assert np.array_equal(snapped[edges], (base[edges].astype(np.float32) * 0.72).astype(np.uint8))
    h, s, v = cv2.split(cv2.cvtColor(snapped, cv2.COLOR_RGB2HSV))
    for aqua, snow, target in [(True, False, (65, 151, 174)), (False, True, (235, 241, 250))]:
        green = (h >= 34) & (h <= (82 if aqua else 92)) & (s >= 28)
        assert green.any()
        cleaned = pixel_snap_map(enlarged, orig, blocked, outline, clean_green=True,
                                 target_ground_rgb=target, is_aqua=aqua, snow=snow)
        floor = 0.72 if snow else 0.45
        values = (floor + (1 - floor) * (v[green, None] / 255.0)) * np.array(target)
        assert np.array_equal(cleaned[green], values.astype(np.uint8))
        assert np.array_equal(cleaned[~green], snapped[~green])


def center_crop(rgb):
    return cv2.resize(rgb[96:224, 224:416], (384, 256), interpolation=cv2.INTER_NEAREST)


def sharpness(crop):
    assert crop.shape == (256, 384, 3)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return {"lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "sobel_p95": float(np.percentile(np.hypot(dx, dy), 95))}


def save_grid(path, cells, columns):
    """Each cell contains an image and two lines of descriptive text."""
    cell_w, cell_h = cells[0][0].shape[1], cells[0][0].shape[0] + 44
    sheet = Image.new("RGB", (columns * cell_w, ((len(cells) + columns - 1) // columns) * cell_h), "#20242a")
    draw = ImageDraw.Draw(sheet)
    for i, (rgb, title, detail) in enumerate(cells):
        x, y = (i % columns) * cell_w, (i // columns) * cell_h
        sheet.paste(Image.fromarray(rgb), (x, y))
        draw.multiline_text((x + 4, y + rgb.shape[0] + 3), f"{title}\n{detail}", fill="white")
    sheet.save(path)


def metric_label(scores):
    return f"lap_var {scores['lap_var']:.2f}   sobel_p95 {scores['sobel_p95']:.2f}"


def roundtrip(vae, crop):
    import torch

    with torch.inference_mode():
        z = torch.from_numpy(encode(vae, [crop])).to(vae.device, vae.dtype)
        rec = vae.decode(z / vae.config.scaling_factor).sample.float()
        assert torch.isfinite(rec).all()
        return ((rec[0].permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()


def prototype(sim, orig, seen, worlds, scale):
    import torch
    from src.object_editor import _set_peft_lora_scale

    frost = next(w for w in worlds if w.family == "frost_polar")
    selected = {k: seen[k] for k in ("medieval_stone", "cyberpunk_neon", "edo_sakura")}
    selected["frost_polar"] = frost
    pipe, state = load_teacher(scale)
    blocked = sim.collision_mask
    outline = outline_geometry(orig, blocked)
    crops, sources = {}, {}
    for key, world in selected.items():
        if world is frost:
            seed = 82026 + worlds.index(frost)
            sources[key] = "legacy recipe generated for polar prototype"
            _set_peft_lora_scale(pipe.unet, 0.45)
            struct, init = build_theme_inputs(orig, blocked, world.palette, snow=True)
            old = translate(pipe, state, struct, init, {"prompt": world.teacher, "negative_prompt": NEGATIVE}, seed)
            _set_peft_lora_scale(pipe.unet, scale)
        else:
            seed = 77 + 101 * (list(seen).index(key) + 1)
            sources[key] = str((OLD / f"{key}_ground.npy").relative_to(ROOT))
            old = np.load(OLD / f"{key}_ground.npy")
        crisp = crisp_map(pipe, state, world, seed, orig, blocked, outline)
        crops[key] = [center_crop(rgb) for rgb in (orig, old, crisp)]
    del pipe, state
    gc.collect()
    torch.cuda.empty_cache()
    vae = load_sd2()
    decoder = ROOT / "checkpoints/vae_decoder_pixelart/decoder_strategy_c_fp16.pt"
    weights = torch.load(decoder, weights_only=True, map_location="cpu")
    for name in ("decoder", "post_quant_conv"):
        getattr(vae, name).load_state_dict(weights[name])
    cells, results = [], {}
    for key, row in crops.items():
        row.append(roundtrip(vae, row[-1]))
        scores = {}
        for label, img in zip(("Original", "Old Teacher", "New Crisp Teacher", "New Crisp Teacher + VAE"), row):
            scores[label] = sharpness(img)
            title = f"{key} | {label}"
            if key == "frost_polar" and label == "Old Teacher":
                title += " (legacy recipe)"
            cells.append((img, title, metric_label(scores[label])))
        results[key] = scores
    with TemporaryDirectory(dir=QA) as temp:
        stage = Path(temp)
        save_grid(stage / "qa_w8_crisp_teacher_prototype.png", cells, 4)
        report = dict(lora_scale=scale, decoder=decoder.name, old_teacher_source=sources, worlds=results,
                      crop_xyxy=[224, 96, 416, 224], nearest_scale=2)
        (stage / "prototype_sharpness.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(QA / path.name)


def encode_route(out, sim, states, ground, above, vae):
    assert out.shape == (len(states), *LATENT)
    for j in range(0, len(states), 8):
        frames = [sim.render(s, ground, above) for s in states[j:j + 8]]
        out[j:j + len(frames)] = encode(vae, frames)


def generate_seen(sim, orig, seen, scale, *, snap_existing=False):
    keys = ["original", *seen]
    episodes = seen_routes(sim, keys)
    outline = outline_geometry(orig, sim.collision_mask)
    with TemporaryDirectory(dir=DATA) as temp, TemporaryDirectory(dir=QA) as preview:
        stage, qa_stage = Path(temp), Path(preview)
        maps = stage / SEEN.name
        maps.mkdir()
        for name in ("original_ground.npy", "themes_meta.json"):
            shutil.copyfile(OLD / name, maps / name)
        if not snap_existing:
            pipe, state = load_teacher(scale)
        scores, cells = {}, []
        for i, key in enumerate(keys):
            old_rgb = np.load(OLD / f"{key}_ground.npy", mmap_mode="r")
            if not i:
                rgb = orig
            elif snap_existing:
                rgb = snap_native_640(old_rgb, orig, sim.collision_mask, outline, clean_green=False)
            else:
                rgb = crisp_map(pipe, state, seen[key], 77 + 101 * i, orig, sim.collision_mask, outline)
            if i:
                np.save(maps / f"{key}_ground.npy", rgb)
            Image.fromarray(rgb).save(maps / f"{key}_map.png")
            crop = center_crop(rgb)
            scores[key] = {"crisp": sharpness(crop), "old": sharpness(center_crop(old_rgb))}
            cells.append((crop, key, metric_label(scores[key]["crisp"])))
            print(f"Rendered {key}", flush=True)
        if not snap_existing:
            del pipe, state
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        save_grid(qa_stage / "qa_w8_seen24_crisp.png", cells, 4)
        (qa_stage / "seen24_sharpness.json").write_text(json.dumps(scores, indent=2) + "\n")
        _publish_seen_maps_and_latents(sim, keys, episodes, maps, qa_stage)


def _publish_seen_maps_and_latents(sim, keys, episodes, maps, qa_stage):
    vae = load_sd2()
    zero_above = np.zeros_like(sim.above_rgba)
    path = maps.parent / "traj_latents_crisp_w8.npy"
    latents = np.lib.format.open_memmap(path, "w+", np.float16, shape=(24, 24, 120, *LATENT))
    for i, key in enumerate(keys):
        ground = np.load(maps / f"{key}_ground.npy", mmap_mode="r")
        for j, episode in enumerate(episodes):
            encode_route(latents[i, j], sim, episode, ground, zero_above if i else sim.above_rgba, vae)
        print(f"Encoded {key}", flush=True)
    latents.flush()
    del latents
    SEEN.mkdir(exist_ok=True)
    for item in maps.iterdir():
        item.replace(SEEN / item.name)
    for item in qa_stage.iterdir():
        item.replace(QA / item.name)
    path.replace(DATA / path.name)


def checked_map(path):
    rgb = np.load(path, mmap_mode="r")
    if rgb.shape != MAP or rgb.dtype != np.uint8 or rgb.std() < 10:
        raise ValueError(f"Invalid RGB cache entry {path}")
    return rgb


def fill_cache(worlds, sim, orig, scale):
    # Publish each map by rename. A recipe or scale change invalidates the cache
    # before any new map is committed, including when a process was interrupted.
    CACHE.mkdir(mode=0o700, exist_ok=True)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(orig)
    digest.update(sim.collision_mask)
    for world in worlds:
        digest.update(repr(world).encode())
    signature = f"{scale.hex()} {digest.hexdigest()}\n"
    manifest = CACHE / "recipe.sha256"
    if not manifest.exists() or manifest.read_text() != signature:
        manifest.unlink(missing_ok=True)
        for i in range(len(worlds)):
            (CACHE / f"{i:03}.npy").unlink(missing_ok=True)
        temp = CACHE / "recipe.partial"
        temp.write_text(signature)
        temp.replace(manifest)
    outline = outline_geometry(orig, sim.collision_mask)
    pipe = None
    for i, world in enumerate(worlds):
        path = CACHE / f"{i:03}.npy"
        if path.exists():
            try:
                checked_map(path)
                continue
            except (ValueError, EOFError, OSError):
                pass
        if pipe is None:
            pipe, state = load_teacher(scale)
        rgb = crisp_map(pipe, state, world, 82026 + i, orig, sim.collision_mask, outline)
        temp = CACHE / "map.partial.npy"
        np.save(temp, rgb)
        temp.replace(path)
        print(f"Rendered {i + 1}/{len(worlds)} ({world.family})", flush=True)


def sample_grid(path, worlds):
    cells = []
    for family in dict.fromkeys(w.family for w in worlds):
        indices = [i for i, w in enumerate(worlds) if w.family == family]
        for i in (indices[0], indices[-1]):
            rgb = checked_map(CACHE / f"{i:03}.npy")
            stats = sharpness(center_crop(rgb))
            cells.append((rgb, f"{i:03} {family} | {worlds[i].buildings}", metric_label(stats)))
    assert len(cells) == 24
    save_grid(path, cells, 4)


def verify_fullmaps(path, metadata):
    shapes = {"z_canon": (24, 48, *LATENT), "z_trans": (360, 48, *LATENT)}
    with np.load(path) as saved:
        assert set(saved.files) == shapes.keys() | metadata.keys()
        for key, expected in metadata.items():
            actual = saved[key]
            assert actual.dtype == expected.dtype and np.array_equal(actual, expected), key
        audit_wave8_prompts(saved["prompts"].flat)
    # NpzFile loads a whole array on indexing. Read NPY headers and at most one
    # trajectory at a time, all the way through the ZIP member's CRC check.
    with ZipFile(path) as archive:
        for key, shape in shapes.items():
            with archive.open(key + ".npy") as stream:
                assert np.lib.format.read_magic(stream) == (1, 0)
                dims, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                assert dims == shape and not fortran and dtype == np.float16
                row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
                for i in range(shape[0]):
                    raw = stream.read(row_bytes)
                    assert len(raw) == row_bytes and np.isfinite(np.frombuffer(raw, dtype)).all(), (key, i)
                assert not stream.read(1)


def generate_open(sim, orig, worlds, scale):
    episodes, meta = route_bank(sim, 48, 82026)
    fill_cache(worlds, sim, orig, scale)
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    # Every trajectory has 15 translated worlds. Metadata is keyed by
    # trajectory, so z_trans[w,t] is paired with z_canon[traj_idx[w],t].
    traj_idx = np.arange(len(worlds), dtype=np.int32) % len(episodes)
    metadata = dict(traj_idx=traj_idx, actions=meta["actions"], player_box=meta["player_box"],
                    prompts=np.array([w.prompts for w in worlds]), families=np.array([w.family for w in worlds]))
    with TemporaryDirectory(dir=DATA) as temp, TemporaryDirectory(dir=QA) as preview:
        stage = Path(temp)
        grid = Path(preview) / "qa_w8_fullmaps_sample.png"
        sample_grid(grid, worlds)
        vae = load_sd2()
        zero_above = np.zeros_like(sim.above_rgba)
        # Disk-backed C-contiguous arrays also let savez stream its ZIP members.
        canon = np.lib.format.open_memmap(stage / "canon.npy", "w+", np.float16, shape=(24, 48, *LATENT))
        trans = np.lib.format.open_memmap(stage / "trans.npy", "w+", np.float16, shape=(360, 48, *LATENT))
        for k, ep in enumerate(episodes):
            encode_route(canon[k], sim, ep, orig, sim.above_rgba, vae)
        for i, k in enumerate(traj_idx):
            ground = checked_map(CACHE / f"{i:03}.npy")
            encode_route(trans[i], sim, episodes[k], ground, zero_above, vae)
        canon.flush()
        trans.flush()
        archive = stage / "open_vocab_fullmaps_w8.npz"
        np.savez(archive, z_canon=canon, z_trans=trans, **metadata)
        del canon, trans
        verify_fullmaps(archive, metadata)
        archive.replace(DATA / archive.name)
        grid.replace(QA / grid.name)
    # Only remove files owned by this generator and only after publication.
    for i in range(len(worlds)):
        (CACHE / f"{i:03}.npy").unlink()
    (CACHE / "recipe.sha256").unlink()
    CACHE.rmdir()


@contextmanager
def generation_lock():
    # Serialize writers on this dataset without creating a persistent lock file.
    import os
    fd = os.open(DATA, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("check-cpu", "prototype", "seen-only", "snap-existing-seen", "openvocab-only", "all"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--lora-scale", type=float, default=0.55)
    args = parser.parse_args()
    if not np.isfinite(args.lora_scale):
        parser.error("--lora-scale must be finite")
    worlds, seen = open_worlds(), seen_worlds()
    check_bank(worlds, seen)
    sim = PaperTownSimulator()
    orig = canonical_map(sim)
    keys = ["original", *seen]
    assert list(json.loads((OLD / "themes_meta.json").read_text())["themes"]) == keys
    if args.check_cpu:
        cv2.setNumThreads(1)
        check_pixels(orig, sim.collision_mask)
        route_bank(sim, 48, 82026)
        seen_routes(sim, keys)
        assert "torch" not in sys.modules and "diffusers" not in sys.modules
        print("CPU preflight passed: 360 worlds in 12 families, 1,440 unique open-vocabulary prompts, "
              "23 Seen worlds, zero leakage across all audited captions and teacher prompts.\n"
              "Native and downsampled pixel snaps and outline geometry passed. "
              "24 distinct 48-step trajectories, zero invalid states.\n"
              "Legacy latent shape/dtype and 24 x 120 trajectory metadata verified byte-for-byte.")
        return
    QA.mkdir(parents=True, exist_ok=True)
    with generation_lock():
        if args.prototype:
            prototype(sim, orig, seen, worlds, args.lora_scale)
        if args.seen_only or args.snap_existing_seen or args.all:
            generate_seen(sim, orig, seen, args.lora_scale, snap_existing=args.snap_existing_seen)
        if args.openvocab_only or args.all:
            generate_open(sim, orig, worlds, args.lora_scale)


if __name__ == "__main__":
    main()
