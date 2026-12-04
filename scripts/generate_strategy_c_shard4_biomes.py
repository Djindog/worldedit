"""Generate Wave 4 Paper Town biome and twilight blossom pairs."""
import gc
import shutil
import sys
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.collect_strategy_c_data import DATA, ROOT, encode, load_sd2, player_box
from scripts.generate_strategy_c_maps import NEGATIVE, build_theme_inputs
from scripts.generate_strategy_c_open_vocab_pairs import Crop, composite, load_batched_pipeline, translate
from scripts.generate_strategy_c_polish_pairs import BANNED, PALETTES, check_leakage
from scripts.generate_strategy_c_primitive_pairs import BANNED as PRIMITIVE_BANNED
from scripts.generate_strategy_c_primitive_pairs import PALETTES as PRIMITIVE_PALETTES, pattern
from scripts.generate_strategy_c_shard3_tree_polish import terrain, window
from src.tuxemon_sim import PaperTownSimulator, SimState

SHARD = DATA / "open_vocab_pairs_shard4_biomes.npz"
PREVIEW = ROOT / "outputs/wave4/qa_w4_shard4_preview.png"
DESERT, SNOW, AQUA, DUSK = ("desert_full_yards", "snow_full_yards", "aquatic_full_yards", "dusk_blossom_trees")
BANK = {
    DESERT: (("Warm sandstone halls", "Carved ochre sandstone cottages"),
             ("beside golden sand yards", "along wind-rippled dunes", "above sunlit sand courts", "around dry sandy lanes")),
    SNOW: (("Deep white snowfields beneath weathered dark timber eaves", "Snowbound yards below dark wooden rafters"),
           ("beside snow-laden evergreens", "along powder-covered fences", "around thickly frosted shrubs", "beside snowbanks and timber signs")),
    AQUA: (("Luminous shallow aqua seabed around bleached stone halls", "Clear cyan shallows beside pale coral masonry"),
           ("over seafoam courts", "between submerged reef gardens", "along pale turquoise channels", "above rippled seabed paths")),
    DUSK: (("Bright rose-pink cherry blossom trees", "Vivid pink flowering cherry canopies"),
           ("scattering petals on dark slate beside timber halls", "over petal-strewn twilight flagstones and wooden gates",
            "dropping pink petals near dark timber and slate paths", "framing dark wooden roofs and petal-dusted twilight paving")),
}
FORBIDDEN = {
    DESERT: BANNED["desert"] + " " + PRIMITIVE_BANNED["desert"],
    SNOW: PRIMITIVE_BANNED["snow"] + " alpine",
    AQUA: PRIMITIVE_BANNED["ocean"] + " atlantis",
    DUSK: BANNED["sakura"],
}
SLATE = (74, 78, 96)
ROSE = (255, 110, 190)
COLORS = {
    DESERT: PALETTES["desert"],
    SNOW: ((86, 67, 58), *PRIMITIVE_PALETTES["snow"][1:]),
    AQUA: ((208, 221, 203), (144, 215, 223), (121, 226, 220)),
    DUSK: ((64, 48, 49), (108, 112, 132), SLATE),
}
REGIONS = {
    DESERT: ("north", "pond", "fence", "west"),
    AQUA: ("north", "pond", "fence", "west"),
    SNOW: ("north", "pond", "fence", "west", "center", "sign"),
    DUSK: ("center", "north", "west"),
}
# Camera origins, in native pixels. Jitter keeps each landmark inside the crop.
ANCHORS = {"north": (400, 0), "pond": (48, 192), "fence": (368, 144),
           "west": (0, 32), "center": (232, 192), "sign": (144, 48)}


def prompts():
    rows = [(group, f"{feature} {detail}, 16-bit SNES RPG town, flat top-down pixel art")
            for group, (features, details) in BANK.items() for feature in features for detail in details]
    assert len({p for _, p in rows}) == 32
    for group, p in rows:
        assert len(p) <= 211 and not pattern(FORBIDDEN[group]).search(p)
    return rows


def plan_crops(sim, trees, rows):
    rng = np.random.default_rng(4301)
    spawns = np.array([(x, y) for x, y in sim.walkable_spawns if not sim.collides(x, y)
                       and not sim.above_rgba[y-16:y+16, x:x+16, 3].any()])
    pools = {}
    for region, (ax, ay) in ANCHORS.items():
        pool = []
        for y in range(max(0, ay-24), min(sim.map_h-128, ay+24)+1, 8):
            for x in range(max(0, ax-32), min(sim.map_w-192, ax+32)+1, 8):
                xy = spawns - (x, y)
                valid = spawns[((xy >= (20, 28)) & (xy <= (156, 104))).all(axis=1)]
                if len(valid):
                    pool.append(((x, y), valid, trees[window((x, y))].mean()))
        pools[region] = pool

    plan, labels = [], []
    for pid, (group, _) in enumerate(rows):
        regions = REGIONS[group]
        used = set()
        for k in range(4):
            facing = (k + pid) % 4
            region = regions[(facing + pid % 8) % len(regions)]
            candidates = [(cam, valid) for cam, valid, frac in pools[region]
                          if cam not in used and (group != DUSK or frac >= .12)]
            cam, valid = candidates[rng.integers(len(candidates))]
            used.add(cam)
            x, y = valid[rng.integers(len(valid))]
            state = SimState(int(x), int(y), facing, (k+2*pid)%4, moving=True, collided=False)
            c = Crop(state, cam, pid, int(rng.integers(2**62)))
            x1, y1, x2, y2 = player_box(state, cam)
            assert 0 <= x1 < x2 <= 48 and 0 <= y1 < y2 <= 32
            plan.append(c)
            labels.append(region)
    for group, regions in REGIONS.items():
        actual = [(r, c.state.facing) for r, c in zip(labels, plan) if rows[c.pid][0] == group]
        assert len(actual) == 32 and set(actual) == {(r, f) for r in regions for f in range(4)}
    return plan, labels


def map_masks(sim):
    bg, blocked, trees, lawn = terrain(sim)
    # Fence strips in Paper Town, including the pickets bounding the southeast yard.
    fence = np.zeros(lawn.shape, bool)
    for x, y, w, h in ((96, 0, 272, 16), (336, 0, 128, 16), (336, 64, 128, 16),
                       (448, 0, 16, 80), (336, 128, 176, 16), (496, 128, 16, 128),
                       (192, 240, 320, 16), (192, 240, 16, 48)):
        fence[y:y+h, x:x+w] = True
    return bg, blocked, trees, lawn, fence


def inputs(maps, c, group):
    bg, blocked, tree, lawn, fence = (m[window(c.camera)] for m in maps)
    _, init = build_theme_inputs(bg, blocked, COLORS[group], size=(192, 128), snow=group == SNOW)
    value = bg.max(axis=2) / 255
    vegetation = tree | lawn
    mask = vegetation | fence if group in (AQUA, SNOW) else vegetation
    color = np.array(COLORS[group][2])
    shade = .56 + .50 * value
    if group == SNOW:
        shade = .83 + .19 * value
    init[mask] = (shade[mask, None] * color).clip(0, 255)
    if group == DUSK:
        init[tree] = (shade[tree, None] * ROSE).clip(0, 255)
        rng = np.random.default_rng(c.seed)
        petals = lawn & (rng.random(lawn.shape) < .006)
        init[petals] = (211, 127, 163)
    return tuple(cv2.resize(im, (768, 512), interpolation=cv2.INTER_NEAREST) for im in (bg, init))


def clean(rgb, group, tree):
    # Clean at composite's native resolution so downsampling cannot reintroduce green.
    rgb = cv2.resize(rgb, (192, 128), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    green = (h >= (34 if group == DESERT else 35)) & (h <= 92) & (s >= 28)
    value = v / 255
    if group == DUSK:
        rgb[green & tree] = (.48 + .52 * value[green & tree, None]) * ROSE
        green &= ~tree
    color = {DESERT: (255, 220, 143), SNOW: (235, 244, 255), AQUA: (161, 225, 235), DUSK: SLATE}[group]
    floor = {DESERT: 0, SNOW: .78, AQUA: .56, DUSK: .48}[group]
    rgb[green] = (floor + (1-floor)*value[green, None]) * color
    h, s, _ = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    assert not ((h >= (34 if group == DESERT else 35)) & (h <= 92) & (s >= 28)).any()
    return rgb


def preview(frames, rows, plan, labels):
    sheet = Image.new("RGB", (1536, 4*356), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for row, group in enumerate(BANK):
        for col in range(2):
            i = row*32 + (0 if col == 0 else 19)
            x, y = col*768, row*356
            title = group.replace("_", " ").title()
            for side, name in enumerate(("Canonical", "Translated")):
                left = x + side*384
                draw.text((left+6, y+4), f"{name} | {title}", font=font)
                sheet.paste(Image.fromarray(frames[i, side]), (left, y+30))
            caption = f"{labels[i].title()} yard | {rows[plan[i].pid][1]}"
            draw.multiline_text((x+6, y+294), textwrap.fill(caption, 77), font=font)
    return sheet


SCHEMA = {"z_canon": ((4, 32, 48), "float16"), "z_trans": ((4, 32, 48), "float16"),
          "prompts": ((), "U211"), "prompt_ids": ((), "int32"), "player_box": ((4,), "uint8")}


def audit(captions, staged=None):
    corpus = []
    names = ["shard0_of_1", "shard1_primitives", "shard2_polish", "shard3_polish"]
    paths = [DATA / f"open_vocab_pairs_{name}.npz" for name in names]
    if staged:
        paths.append(staged)
    for path, count in zip(paths, [1280, 448, 144, 64, 128]):
        with np.load(path) as shard:
            assert set(shard.files) == set(SCHEMA)
            for key, (shape, dtype) in SCHEMA.items():
                arr = shard[key]
                assert arr.shape == (count, *shape) and arr.dtype == np.dtype(dtype)
                if path == staged:
                    print(key, arr.shape, arr.dtype)
                    if key.startswith("z_"):
                        assert np.isfinite(arr).all()
            corpus.extend(shard["prompts"].tolist())
            if path == staged:
                assert shard["prompts"].tolist() == captions
                assert np.array_equal(shard["prompt_ids"], np.repeat(np.arange(32), 4))
    if not staged:
        corpus.extend(captions)
    assert len(corpus) == 2064
    check_leakage(corpus)


def main():
    import torch

    if shutil.disk_usage("/root").free < 2.5 * 1024**3:
        raise RuntimeError("Shard generation requires 2.5 GiB available on /root")
    cv2.setNumThreads(1)
    rows = prompts()
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    maps = map_masks(sim)
    plan, labels = plan_crops(sim, maps[2], rows)
    captions = [rows[c.pid][1] for c in plan]
    audit(captions)
    frames = np.empty((128, 2, 256, 384, 3), np.uint8)
    pipe, state = load_batched_pipeline()
    for i in range(0, len(plan), 2):
        crops = plan[i:i+2]
        group = rows[crops[0].pid][0]
        decoded = translate(pipe, state, [inputs(maps, c, group) for c in crops],
                            ["txm_ortho_rpg, " + rows[c.pid][1] for c in crops], [c.seed for c in crops],
                            guidance_scale=7.8, strength=.53 if group == DUSK else .68,
                            negative=NEGATIVE + ", green lawn, green needles, green bushes" +
                            (", pink paving, magenta ground wash" if group == DUSK else ""))
        for j, (c, rgb) in enumerate(zip(crops, decoded, strict=True)):
            if rgb.std() < 3:
                raise ValueError(f"Degenerate SDXL frame {i+j}")
            rgb = clean(rgb, group, maps[2][window(c.camera)])
            frames[i+j] = composite(sim, c, rgb)
        if (i+2) % 16 == 0:
            print(f"Rendered {i+2}/128", flush=True)
    del pipe, state
    gc.collect()
    torch.cuda.empty_cache()
    vae = load_sd2()
    z = np.empty((2, 128, 4, 32, 48), np.float16)
    for side in range(2):
        for i in range(0, 128, 16):
            z[side, i:i+16] = encode(vae, frames[i:i+16, side])
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as tmp, TemporaryDirectory(dir=PREVIEW.parent) as dest:
        staged, png = Path(tmp)/SHARD.name, Path(dest)/PREVIEW.name
        np.savez(staged, z_canon=z[0], z_trans=z[1], prompts=np.array(captions, dtype="U211"),
                 prompt_ids=np.int32([c.pid for c in plan]),
                 player_box=np.uint8([player_box(c.state, c.camera) for c in plan]))
        audit(captions, staged)
        preview(frames, rows, plan, labels).save(png)
        staged.replace(SHARD)
        png.replace(PREVIEW)
    print(f"Five-shard leakage audit passed: 2,064 pairs, zero exact or forbidden combination matches.")
    print(f"{SHARD.name}: {SHARD.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
