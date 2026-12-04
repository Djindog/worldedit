"""Generate aligned Paper Town pairs for atomic biome and material prompts."""

import argparse
import ast
import gc
import json
import re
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
    composite,
    crop_plan,
    layers,
    load_batched_pipeline,
    translate,
)
from src.tuxemon_sim import PaperTownSimulator

SHARD = DATA / "open_vocab_pairs_shard1_primitives.npz"
PREVIEW = ROOT / "outputs/strategy_c/qa_phase_c_primitives_preview.png"
PALETTES = {
    "snow": ((148, 124, 106), (185, 202, 218), (236, 242, 250)),
    "desert": ((198, 152, 92), (218, 190, 142), (228, 198, 138)),
    "ocean": ((112, 180, 198), (128, 196, 204), (56, 138, 154)),
    "basalt": ((74, 60, 72), (168, 86, 48), (110, 64, 46)),
    "amethyst": ((148, 96, 192), (178, 166, 204), (86, 126, 96)),
    "clockwork": ((176, 120, 66), (110, 100, 90), (80, 128, 88)),
}
BANNED = {
    "snow": "edo japan japanese pagoda sakura cherry shrine torii cyberpunk neon holographic lava magma volcanic roman marble column egypt pyramid obelisk desert sand palm oasis atlantis underwater coral kelp",
    "desert": "edo japan japanese pagoda sakura shrine winter snow snowy ice icy frost alpine underwater coral kelp atlantis lava magma medieval castle cyberpunk",
    "ocean": "roman ivory marble villa travertine cypress winter snow ice frost desert sand pyramid edo japan pagoda sakura medieval castle lava cyberpunk",
    "basalt": "medieval castle fortress watchtower roman edo cyberpunk snow underwater",
    "amethyst": "steampunk brass copper gear clockwork medieval snow desert",
    "clockwork": "crystal amethyst quartz gem lavender purple lava snow",
}

# Vary both the defining feature and the smaller architectural or landscape detail.
BANK = {
    "snow": (
        (
            "snowy timber cabins",
            "frosted stone cottages",
            "snow-laden steep roofs",
            "ice-brick lodges",
            "frozen pine glades",
            "arctic stone halls",
            "glacier stone paths",
            "winter lamp posts",
        ),
        (
            "beside a white snowfield",
            "along icy cobblestone lanes",
            "around a snowy pine clearing",
            "edged by low snowbanks",
            "beside a frost-covered footbridge",
        ),
    ),
    "desert": (
        (
            "sandstone adobe houses",
            "golden obelisk plazas",
            "stepped sun-baked mudbrick towers",
            "palm courtyard oases",
            "arid canyon flagstones",
            "sandstone temple courts",
            "ochre desert arcades",
            "wind-carved sandstone wells",
        ),
        (
            "beside terraced dunes",
            "along a dry wash",
            "around a shaded desert spring",
            "above buff sandstone steps",
        ),
    ),
    "ocean": (
        (
            "sunken shell pavilions",
            "reef coral cottages",
            "sea-floor limestone walkways",
            "kelp gardens",
            "pearlescent aquatic domes",
            "tidepool plaza tiles",
            "aqua seabed footpaths",
        ),
        (
            "beside scalloped reef walls",
            "along clear turquoise channels",
            "around deep teal seaweed beds",
            "bordered by rounded ocean pebbles",
        ),
    ),
    "basalt": (
        ("volcanic basalt halls",),
        (
            "with thin magma seams",
            "along ember-lined basalt lanes",
            "beside glowing magma channels",
            "on terraces of red volcanic clinker",
        ),
    ),
    "amethyst": (
        ("amethyst crystal guildhalls",),
        (
            "with faceted lintels",
            "around violet shard gardens",
            "along quartz mosaic paths",
            "with translucent vaulted roofs",
        ),
    ),
    "clockwork": (
        ("copper and brass clockwork workshops",),
        (
            "with exposed gear wheels",
            "along iron tram rails",
            "beside riveted boilers",
            "with patinated metal awnings",
        ),
    ),
}

# Word stems match inflections such as frosted, Japanese, columned or pagodas.
COMBINATIONS = {
    "snowy_edo": (
        "snow frost winter icy ice glacier frozen arctic alpine blizzard",
        "edo japan pagoda sakura cherry shrine torii",
    ),
    "underwater_roman": (
        "underwater atlantis coral kelp sunken aquatic seabed reef tidepool ocean sea-floor seafloor",
        "roman ivory marble villa travertine cypress column",
    ),
    "medieval_lava": ("medieval castle fortress watchtower", "lava magma volcanic basalt obsidian"),
    "cyber_sakura": ("cyber neon holograph sci-fi", "sakura cherry"),
    "steampunk_crystal": ("steampunk brass copper gear clockwork", "crystal amethyst quartz gem"),
    "desert_pagoda": (
        "desert sand palm oasis oases arid dune obelisk egypt pyramid",
        "pagoda edo japan torii",
    ),
}


def pattern(words):
    return re.compile(r"\b(?:" + "|".join(map(re.escape, words.split())) + ")", re.IGNORECASE)


def prompt_bank():
    rows = []
    for group, (features, details) in BANK.items():
        banned = pattern(BANNED[group])
        for feature in features:
            for detail in details:
                prompt = f"{feature.capitalize()} {detail}, 16-bit SNES RPG town, flat top-down orthogonal pixel art, crisp outlines"
                if banned.search(prompt):
                    raise ValueError(f"Forbidden {group} wording in {prompt}")
                rows.append((group, prompt))
    assert len(rows) == len({prompt for _, prompt in rows}) == 112
    return rows


def exact_benchmarks():
    # Read the literal benchmark tables without importing torch in the CPU check.
    scripts = ROOT / "scripts"
    train = ast.parse((scripts / "train_strategy_c_translator.py").read_text())
    base = next(
        n.value
        for n in train.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "UNSEEN"
    )
    prompts = ast.literal_eval(base)
    town = ast.parse((scripts / "eval_strategy_c_town_center.py").read_text())
    extra = next(
        n.value.args[0]
        for n in town.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "UNSEEN.update"
    )
    prompts["unseen_comp_steampunk_crystal"] = ast.literal_eval(extra)["unseen_comp_steampunk_crystal"]
    return prompts


def check_leakage(prompts, extra=None):
    themes = json.loads((DATA / "maps_24/themes_meta.json").read_text())["themes"]
    corpus = set(prompts)
    for key, theme in themes.items():
        fields = [key.replace("_", " "), theme["prompt"], *theme["variants"].values()]
        corpus.update(fields)
        corpus.add(" ".join(fields))
    with np.load(DATA / "open_vocab_pairs_shard0_of_1.npz") as first:
        assert first.files == ["z_canon", "z_trans", "prompts", "prompt_ids", "player_box"]
        corpus.update(first["prompts"].tolist())
    benchmarks = exact_benchmarks()
    expected = {"unseen_comp_" + key for key in COMBINATIONS} | {
        "unseen_winter_alpine",
        "unseen_egypt_pyramid",
        "unseen_atlantis_coral",
    }
    if extra:
        supplied = json.loads(extra.read_text())
        for key, caption in supplied.items():
            if key not in expected or not isinstance(caption, str) or not caption.strip():
                raise ValueError(f"Invalid benchmark entry: {key}")
            if benchmarks.setdefault(key, caption) != caption:
                raise ValueError(f"Conflicting benchmark entry: {key}")
    missing = expected.difference(benchmarks)
    if missing:
        print("Literal captions unavailable for " + ", ".join(sorted(missing)), flush=True)

    def normalize(s):
        return " ".join(s.casefold().split())

    exact = {normalize(s) for s in benchmarks.values()}
    combos = [(key, pattern(a), pattern(b)) for key, (a, b) in COMBINATIONS.items()]
    for caption in sorted(corpus):
        if normalize(caption) in exact:
            raise ValueError(f"Exact benchmark match: {caption}")
        for name, a, b in combos:
            if a.search(caption) and b.search(caption):
                raise ValueError(f"Held-out {name}: {caption}")
    print(
        f"Leakage check passed: {len(benchmarks)} benchmark strings, {len(combos)} concept pairs.", flush=True
    )


def inputs(sim, crop, row):
    group, prompt = row
    ground, above = layers(sim, crop)
    visible = above[..., 3] > 127
    bg = np.where(visible[..., None], above[..., :3], ground)
    cx, cy = crop.camera
    blocked = sim.collision_mask[cy : cy + 128, cx : cx + 192] | visible
    roof, road, grass = PALETTES[group]
    if group == "snow" and re.search(r"\b(frost|ice|icy|glacier)", prompt, re.IGNORECASE):
        roof = (190, 208, 224)
    if group == "ocean" and crop.pid % 2:
        roof = (172, 138, 186)
    return build_theme_inputs(bg, blocked, (roof, road, grass), size=(768, 512), snow=group == "snow")


def validate(sim, plan, rows):
    counts = np.zeros((4, 4), int)
    for pid in range(len(rows)):
        crops = plan[4 * pid : 4 * pid + 4]
        assert {c.pid for c in crops} == {pid} and len({c.camera for c in crops}) == 4
        for c in crops:
            s = c.state
            assert (
                not sim.collides(s.x, s.y)
                and not sim.above_rgba[s.y - 16 : s.y + 16, s.x : s.x + 16, 3].any()
            )
            box = player_box(s, c.camera)
            assert 0 <= box[0] < box[2] <= 48 and 0 <= box[1] < box[3] <= 32
            counts[s.facing, s.walk_step] += 1
    assert (counts == 28).all()
    for group in BANK:
        pid = next(i for i, row in enumerate(rows) if row[0] == group)
        c = plan[pid * 4]
        struct, tinted = inputs(sim, c, rows[pid])
        assert struct.shape == tinted.shape == (512, 768, 3) and not np.array_equal(struct, tinted)
        canon, trans = composite(sim, c, struct)
        assert np.array_equal(canon, trans)
    # Known grass, path and blocked pixels test classifier semantics and the snow curve.
    ground = np.array([[[45, 120, 55], [50, 175, 60], [192, 168, 106], [45, 120, 55]]], np.uint8)
    mask = np.array([[0, 0, 0, 1]], np.uint8)
    for group, palette in PALETTES.items():
        _, tint = build_theme_inputs(ground, mask, palette, (64, 16), snow=group == "snow")
        left, right, path, roof = tint[8, [8, 24, 40, 56]]
        assert not np.array_equal(path, roof) and not np.array_equal(left, right)
        if group == "snow":
            assert left.min() >= 215 and right.max() <= 248 and (right > left).all()


def preview(frames, rows):
    sheet = Image.new("RGB", (4 * 768, 4 * 330), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for slot, pid in enumerate((0, 7, 16, 34, 40, 47, 53, 65, 72, 79, 85, 94, 100, 103, 105, 109)):
        idx = pid * 4 + slot % 4
        x, y = (slot % 4) * 768, (slot // 4) * 330
        for side, name in enumerate(("Canonical", "Translated")):
            left = x + side * 384
            sheet.paste(Image.fromarray(frames[idx, side]), (left, y))
            draw.text((left + 5, y + 258), name, font=font, fill="#abd8fc")
        draw.multiline_text((x + 5, y + 281), textwrap.fill(rows[pid][1], 86), font=font, fill="white")
    return sheet


def generate(sim, plan, rows, batch_size):
    import torch

    with TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        frames = np.memmap(stage / "frames", "uint8", "w+", shape=(448, 2, 256, 384, 3))
        pipe, state = load_batched_pipeline()
        start = 0
        while start < len(plan):
            group = rows[plan[start].pid][0]
            crops = [c for c in plan[start : start + batch_size] if rows[c.pid][0] == group]
            ocean = group == "ocean"
            decoded = translate(
                pipe,
                state,
                [inputs(sim, c, rows[c.pid]) for c in crops],
                ["txm_ortho_rpg, " + rows[c.pid][1] for c in crops],
                [c.seed for c in crops],
                strength=0.74 if ocean else 0.78,
                guidance_scale=7.0 if ocean else 8.5,
                negative=NEGATIVE
                + (
                    ", blown out neon, blinding glare, blurry soup, illegible walls, magenta cast"
                    if ocean
                    else ""
                ),
            )
            for j, (c, rgb) in enumerate(zip(crops, decoded)):
                if rgb.std() < 3:
                    raise ValueError(f"Degenerate SDXL image at {start + j}")
                frames[start + j] = composite(sim, c, rgb)
            start += len(crops)
            if start % 32 == 0:
                print(f"Rendered {start}/448", flush=True)
        del pipe, state
        gc.collect()
        torch.cuda.empty_cache()
        vae = load_sd2()
        z = np.empty((2, 448, 4, 32, 48), np.float16)
        for side in range(2):
            for i in range(0, 448, 16):
                z[side, i : i + 16] = encode(vae, frames[i : i + 16, side])
        ids = np.array([c.pid for c in plan], np.int32)
        np.savez(
            stage / SHARD.name,
            z_canon=z[0],
            z_trans=z[1],
            prompts=np.array([rows[c.pid][1] for c in plan], dtype="U211"),
            prompt_ids=ids,
            player_box=np.array([player_box(c.state, c.camera) for c in plan], np.uint8),
        )
        PREVIEW.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=PREVIEW.parent) as preview_tmp:
            png = Path(preview_tmp) / PREVIEW.name
            preview(frames, rows).save(png)
            (stage / SHARD.name).replace(SHARD)
            png.replace(PREVIEW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cpu", action="store_true")
    parser.add_argument(
        "--benchmark-json", type=Path, help="Additional exact held-out captions by benchmark ID"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Expected positive batch size")
    cv2.setNumThreads(1)
    rows = prompt_bank()
    check_leakage([p for _, p in rows], args.benchmark_json)
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    plan = crop_plan(sim, list(enumerate(rows)), 4, 3102)
    validate(sim, plan, rows)
    print("Validated 112 prompts, 448 crops, 16 balanced sprite poses and six semantic palettes.", flush=True)
    if not args.check_cpu:
        generate(sim, plan, rows, args.batch_size)


if __name__ == "__main__":
    main()
