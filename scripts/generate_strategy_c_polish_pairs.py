"""Generate 144 aligned desert, cherry blossom and lava pairs from Paper Town."""

import argparse
import ast
from dataclasses import replace
import gc
import json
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
from scripts.generate_strategy_c_open_vocab_pairs import (
    composite, crop_plan, layers, load_batched_pipeline, translate,
)
from scripts.generate_strategy_c_primitive_pairs import COMBINATIONS, pattern
from src.tuxemon_sim import PaperTownSimulator

SHARD = DATA / "open_vocab_pairs_shard2_polish.npz"
PREVIEW = ROOT / "outputs/wave2/qa_w2_shard2_preview.png"
PALETTES = {
    "desert": ((202, 156, 94), (220, 192, 144), (232, 202, 138)),
    "sakura": ((118, 94, 80), (206, 190, 160), (92, 150, 86)),
    "lava": ((58, 52, 64), (238, 124, 34), (96, 54, 42)),
}
BANNED = {
    "desert": "edo japan japanese pagoda crimson cherry sakura lantern winter snow ice frost underwater coral kelp medieval castle lava magma cyberpunk",
    "sakura": "cyberpunk neon hologram holographic futuristic steel sci-fi towers winter snow ice frost lava magma underwater desert sand",
    "lava": "medieval castle fortress watchtower european knight snow winter ice sakura cherry cyberpunk edo pagoda roman underwater desert",
}
NEGATIVES = {
    "desert": ", green grass, green lawn, green bush, green hedge, green leaves, moss, lush lawn",
    "sakura": ", magenta tint, purple sky, pink lawn",
    "lava": ", pale terracotta, faded brown road, green grass",
}
FEATURES = {
    "desert": ("Dry carved sandstone halls", "Sunlit adobe courtyards", "Slender desert obelisks"),
    "sakura": ("Blooming bright pink cherry blossom trees", "Rose pink flowering sakura crowns",
               "Dense pastel pink cherry blossom canopies"),
    "lava": ("Glowing molten orange lava streams", "White-hot orange magma fissures",
             "Incandescent orange lava rivers"),
}
DETAILS = {
    "desert": ("amid bare golden dunes and sunlit sand lanes", "along treeless dune trails and ochre sandbanks",
               "beside wind-rippled golden sand and flagstones", "above bare sand courts with carved palm silhouettes"),
    "sakura": ("beside dark timber pavilions on green garden lawns", "above fallen pink petals on pale gravel and green lawns",
               "along stone paths between green lawns and tiled pavilions", "over moss-green lawns framing dark wooden garden gates"),
    "lava": ("past dark basalt workshops and black stone bridges", "between charcoal basalt halls on dark ember crust",
             "under basalt footbridges amid volcanic ash", "through dark cinder terraces beside basalt forges"),
}
LABELS = {"desert": "Arid Desert", "sakura": "Vivid Sakura", "lava": "Glowing Lava"}


def prompt_bank():
    rows = []
    for group, features in FEATURES.items():
        for feature in features:
            for detail in DETAILS[group]:
                caption = f"{feature} {detail}, 16-bit SNES RPG town, flat top-down pixel art"
                if pattern(BANNED[group]).search(caption) or (
                    group == "sakura" and any(p in caption.lower() for p in ("magenta tint", "purple sky"))
                ):
                    raise ValueError(f"Forbidden {group} wording in {caption}")
                rows.append((group, caption))
    assert len(rows) == len({p for _, p in rows}) == 36 and max(len(p) for _, p in rows) <= 211
    return rows


def check_leakage(prompts):
    # Read the training benchmark table without starting torch during CPU preflight.
    tree = ast.parse((ROOT / "scripts/train_strategy_c_translator.py").read_text())
    bench = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == "UNSEEN")
    assert set(bench) == {"unseen_comp_" + key for key in COMBINATIONS} | {
        "unseen_winter_alpine", "unseen_egypt_pyramid", "unseen_atlantis_coral"}
    corpus = set(prompts)
    themes = json.loads((DATA / "maps_24/themes_meta.json").read_text())["themes"]
    assert len(themes) == 24
    for key, item in themes.items():
        fields = [key.replace("_", " "), item["prompt"], *item["variants"].values()]
        corpus.update(fields)
        corpus.add(" ".join(fields))
    for name, count in (("open_vocab_pairs_shard0_of_1.npz", 1280),
                        ("open_vocab_pairs_shard1_primitives.npz", 448)):
        with np.load(DATA / name) as archive:
            captions = archive["prompts"]
            assert captions.shape == (count,)
            corpus.update(captions.tolist())
    exact = {" ".join(p.casefold().split()) for p in bench.values()}
    pairs = [(key, pattern(a), pattern(b)) for key, (a, b) in COMBINATIONS.items()]
    for caption in corpus:
        if " ".join(caption.casefold().split()) in exact:
            raise ValueError(f"Held-out exact match: {caption}")
        for key, a, b in pairs:
            if a.search(caption) and b.search(caption):
                raise ValueError(f"Held-out combination {key}: {caption}")


def foliage_mask(bg, blocked):
    h, s, v = cv2.split(cv2.cvtColor(bg, cv2.COLOR_RGB2HSV))
    return blocked & (h >= 36) & (h <= 90) & (s >= 85) & (v >= 45)


def tinted(bg, blocked, group, size):
    struct, init = build_theme_inputs(bg, blocked, PALETTES[group], size=size)
    if group == "sakura":
        v = bg.max(axis=-1)
        foliage = foliage_mask(bg, blocked)
        mask = cv2.resize(foliage.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        shade = cv2.resize(v, size, interpolation=cv2.INTER_NEAREST)[mask] / 255
        init[mask] = (0.55 + 0.45 * shade[:, None]) * np.array([236, 154, 186])
    return struct, init


def inputs(sim, crop, group):
    ground, above = layers(sim, crop)
    visible = above[..., 3] > 127
    bg = np.where(visible[..., None], above[..., :3], ground)
    cx, cy = crop.camera
    blocked = visible | sim.collision_mask[cy:cy+128, cx:cx+192]
    return tinted(bg, blocked, group, (768, 512))


def preflight(rows):
    check_leakage([caption for _, caption in rows])
    # Check the actual tint path on known roof, path, grass and blocked shrub pixels.
    bg = np.uint8([[[130, 130, 130], [192, 168, 106], [50, 175, 60], [50, 175, 60]]])
    blocked = np.array([[True, False, False, True]])
    for group, palette in PALETTES.items():
        _, result = tinted(bg, blocked, group, (64, 16))
        for i, color in enumerate((*palette, (236, 154, 186) if group == "sakura" else palette[0])):
            pixel = result[8, 8 + 16*i].astype(float)
            assert np.max(abs(pixel / pixel.max() - np.array(color) / max(color))) < 0.24
        assert result[8, 40].argmax() == (1 if group == "sakura" else 0)
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    plan = crop_plan(sim, list(enumerate(rows)), 4, 3103)
    # Reuse feasible cameras and clear sprite positions, keeping each planned pose.
    # Require a visible grove as well as open space for green lawn and paths.
    candidates = []
    for c in plan:
        g, a = layers(sim, c)
        x, y = c.camera
        visible = a[..., 3] > 127
        blocked = sim.collision_mask[y:y+128, x:x+192] | visible
        fraction = foliage_mask(np.where(visible[..., None], a[..., :3], g), blocked).mean()
        if 0.18 <= fraction <= 0.55:
            candidates.append(replace(c))
    for pid, (group, _) in enumerate(rows):
        if group != "sakura":
            continue
        rng = np.random.default_rng([3103, pid])
        chosen = []
        for c in plan[pid*4:pid*4+4]:
            # Randomize within the well-separated candidates for each prompt.
            options = [v for v in candidates if all(
                (v.camera[0]-x)**2 + (v.camera[1]-y)**2 >= 80**2 for x, y in chosen)]
            v = options[rng.integers(len(options))]
            c.camera, c.state = v.camera, replace(c.state, x=v.state.x, y=v.state.y)
            chosen.append(c.camera)
    counts = np.zeros((4, 4), int)
    for pid in range(len(rows)):
        crops = plan[pid*4:pid*4+4]
        assert all(c.pid == pid for c in crops) and len({c.camera for c in crops}) == 4
        for c in crops:
            s = c.state
            counts[s.facing, s.walk_step] += 1
            assert s.moving and not sim.collides(s.x, s.y)
            assert not sim.above_rgba[s.y-16:s.y+16, s.x:s.x+16, 3].any()
            x1, y1, x2, y2 = player_box(s, c.camera)
            assert 0 <= x1 < x2 <= 48 and 0 <= y1 < y2 <= 32
    assert (counts == 9).all()
    print("Passed: 9 exact benchmarks, 6 forbidden combinations, 3 palettes, 144 crops and 16 poses.", flush=True)
    return sim, plan


def preview(frames, rows):
    sheet = Image.new("RGB", (3072, 3*352), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for row in range(3):
        for col, offset in enumerate((0, 4, 8, 11)):
            pid = row*12 + offset
            group, caption = rows[pid]
            x, y = col*768, row*352
            draw.text((x+6, y+3), LABELS[group], font=font)
            for side, label in enumerate(("Canonical", "Translated")):
                left = x + 384*side
                sheet.paste(Image.fromarray(frames[pid*4+col, side]), (left, y+25))
                draw.text((left+5, y+283), label, font=font, fill="#abd8fc")
            draw.multiline_text((x+5, y+307), textwrap.fill(caption, 82), font=font)
    return sheet


def generate(sim, plan, rows, batch_size):
    import torch

    with TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        frames = np.memmap(stage/"frames", "uint8", "w+", shape=(144, 2, 256, 384, 3))
        pipe, state = load_batched_pipeline()
        for start in range(0, 144, 48):
            group = rows[plan[start].pid][0]
            for i in range(start, start+48, batch_size):
                crops = plan[i:min(i+batch_size, start+48)]
                decoded = translate(pipe, state, [inputs(sim, c, group) for c in crops],
                                    ["txm_ortho_rpg, " + rows[c.pid][1] for c in crops],
                                    [c.seed for c in crops], guidance_scale=7.8,
                                    strength=0.53 if group == "sakura" else 0.78,
                                    negative=NEGATIVE + NEGATIVES[group])
                for j, (crop, rgb) in enumerate(zip(crops, decoded, strict=True)):
                    if rgb.std() < 3:
                        raise ValueError(f"Degenerate SDXL frame {i+j}")
                    frames[i+j] = composite(sim, crop, rgb)
            print(f"Rendered {start+48}/144", flush=True)
        del pipe, state
        gc.collect()
        torch.cuda.empty_cache()
        vae = load_sd2()
        z = np.empty((2, 144, 4, 32, 48), np.float16)
        for side in range(2):
            for i in range(0, 144, 16):
                z[side, i:i+16] = encode(vae, frames[i:i+16, side])
        np.savez(stage/SHARD.name, z_canon=z[0], z_trans=z[1],
                 prompts=np.array([rows[c.pid][1] for c in plan], dtype="U211"),
                 prompt_ids=np.int32([c.pid for c in plan]),
                 player_box=np.uint8([player_box(c.state, c.camera) for c in plan]))
        PREVIEW.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=PREVIEW.parent) as dest:
            png = Path(dest)/PREVIEW.name
            preview(frames, rows).save(png)
            (stage/SHARD.name).replace(SHARD)
            png.replace(PREVIEW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Expected positive batch size")
    cv2.setNumThreads(1)
    rows = prompt_bank()
    sim, plan = preflight(rows)
    if not args.check_cpu:
        generate(sim, plan, rows, args.batch_size)
        from scripts.train_strategy_c_translator import Sources
        sources = Sources(DATA)
        assert sources.ends.tolist() == [1280, 1728, 1872]
        shard = sources.shards[-1]
        for ref in sources.shards[:-1]:
            assert shard.keys() == ref.keys()
            assert all(shard[k].dtype == ref[k].dtype for k in shard)
        for k in ("z_canon", "z_trans"):
            assert shard[k].shape == (144, 4, 32, 48) and np.isfinite(shard[k]).all()
        check_leakage(shard["prompts"].tolist())
        print("Verified saved shard and Sources: 1280 + 448 + 144 = 1872 pairs.", flush=True)


if __name__ == "__main__":
    main()
