"""Generate focused Paper Town desert yards and cherry-blossom canopy pairs."""
import argparse
import gc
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
from scripts.generate_strategy_c_primitive_pairs import pattern
from src.tuxemon_sim import PaperTownSimulator, SimState

SHARD = DATA / "open_vocab_pairs_shard3_polish.npz"
PREVIEW = ROOT / "outputs/wave3/qa_w3_shard3_preview.png"
# North turn of the Wave 2 town-center square, in native map pixels.
NORTH_TURN = (200, 40)
DESERT, SAKURA = "desert_yard", "sakura_canopy"
NEGATIVES = {
    DESERT: "green grass, green lawn, green pine, green bush, green hedge, lush green trees, emerald foliage",
    SAKURA: "magenta ground, pink grass, purple cast, cyberpunk, neon, sci-fi",
}
FEATURES = {
    DESERT: ("Sun-bleached desert dunes and dry date palms", "Carved sandstone ruins and dusty palm groves"),
    SAKURA: ("Lush vivid pink cherry blossom trees", "Bright pink sakura petal canopies"),
}
DETAILS = {
    DESERT: ("across open golden sand courtyards", "beside bare sand lanes and sunlit sandstone outcrops",
             "around wind-rippled sand yards and ochre stone halls", "bordering golden dunes and pale sandstone paths"),
    SAKURA: ("bordering dark wood shrines and green grassy lanes", "above spring green lawns and pale garden paths",
             "arching over timber gates beside fresh green lawns", "framing dark wooden roofs across green garden courts"),
}


def prompt_bank():
    rows = [(group, f"{feature} {detail}, 16-bit SNES RPG town, flat top-down pixel art")
            for group in FEATURES for feature in FEATURES[group] for detail in DETAILS[group]]
    assert len(rows) == len({p for _, p in rows}) == 16
    for group, p in rows:
        assert len(p) <= 211 and not pattern(BANNED["desert" if group == DESERT else "sakura"]).search(p)
    return rows


def audit(captions):
    with np.load(DATA / "open_vocab_pairs_shard2_polish.npz") as old:
        assert old["prompts"].shape == (144,)
        check_leakage([*old["prompts"].tolist(), *captions])


def terrain(sim):
    visible = sim.above_rgba[..., 3] > 127
    bg = np.where(visible[..., None], sim.above_rgba[..., :3], sim.ground_rgb)
    blocked = visible | sim.collision_mask
    h, s, v = cv2.split(cv2.cvtColor(bg, cv2.COLOR_RGB2HSV))
    green = (h >= 36) & (h <= 90) & (s >= 45) & (v >= 35)
    # Bright mint greens are the lawn tiles, including those under a collision border.
    # Evergreen needles use darker greens, including branches on walkable tiles.
    tree = green & (visible | (v <= 148))
    lawn = green & ~tree
    return bg, blocked, tree, lawn


def window(camera):
    x, y = camera
    return np.s_[y:y+128, x:x+192]


def inputs(terrain_maps, crop, group):
    bg, blocked, tree, lawn = (m[window(crop.camera)] for m in terrain_maps)
    palette = PALETTES["desert" if group == DESERT else "sakura"]
    _, tinted = build_theme_inputs(bg, blocked, palette, size=(192, 128))
    shade = 0.51 + 0.49 * bg.max(axis=-1) / 210
    for mask, color in ((tree, (182, 154, 96) if group == DESERT else (252, 142, 190)),
                        (lawn, palette[2])):
        tinted[mask] = np.clip(shade[mask, None] * color, 0, 255)
    return tuple(cv2.resize(im, (768, 512), interpolation=cv2.INTER_NEAREST) for im in (bg, tinted))


def select(sim, terrain_maps, rows):
    _, _, tree, lawn = terrain_maps
    spawns = np.array([(x, y) for x, y in sim.walkable_spawns if not sim.collides(x, y)
                       and not sim.above_rgba[y-16:y+16, x:x+16, 3].any()])
    candidates, positions, fractions = [], [], []
    for y in range(0, min(sim.map_h//2, sim.map_h-128)+1, 8):
        for x in range(0, sim.map_w-192+1, 8):
            local = spawns - [x, y]
            valid = np.flatnonzero(((local >= [24, 32]) & (local <= [152, 104])).all(axis=1))
            if valid.size:
                area = window((x, y))
                candidates.append((x, y))
                positions.append(valid)
                fractions.append((tree[area].mean(), lawn[area].mean()))
    anchor = candidates.index(NORTH_TURN)
    cameras = np.array(candidates)
    trees, lawns = np.array(fractions).T
    rng = np.random.default_rng(3301)
    plan = []
    for pid, (group, _) in enumerate(rows):
        # Each prompt gets all four directions. Cycle the phase independently.
        choices = []
        for k, facing in enumerate(rng.permutation(4)):
            if group == DESERT and k == 0 and pid % 2 == 0:
                index = anchor
            else:
                favor_lawn = group == DESERT and k % 2 == 0
                score = 0.8*lawns + 0.2*trees if favor_lawn else 0.85*trees + 0.15*lawns
                valid = (lawns >= 0.06) & (trees >= 0.08)
                for prev in choices:
                    valid &= ((cameras-cameras[prev])**2).sum(axis=1) >= 84**2
                eligible = np.flatnonzero(valid)
                top = eligible[np.argsort(score[eligible])[-16:]]
                index = rng.choice(top)
            choices.append(index)
            x, y = spawns[rng.choice(positions[index])]
            state = SimState(int(x), int(y), int(facing), (int(facing)+pid)%4, moving=True, collided=False)
            crop = Crop(state, candidates[index], pid, int(rng.integers(2**62)))
            x1, y1, x2, y2 = player_box(state, crop.camera)
            assert 0 <= x1 < x2 <= 48 and 0 <= y1 < y2 <= 32
            plan.append(crop)
    assert len(plan) == 64 and len({c.camera for c in plan}) >= 32
    for group in FEATURES:
        fractions = [tuple(m[window(c.camera)].mean() for m in (tree, lawn))
                     for c in plan if rows[c.pid][0] == group]
        print(f"{group}: mean evergreen/lawn fractions {np.mean(fractions, axis=0).round(3)}")
    return plan


def preview(frames, rows):
    sheet = Image.new("RGB", (3072, 720), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for row, label in enumerate(("Desert Tree-Yard", "Sakura Canopy")):
        for col in range(4):
            pid = 8*row + 2*col
            x, y = 768*col, 360*row
            for side, name in enumerate(("Canonical", "Translated")):
                left = x + 384*side
                draw.text((left+5, y+3), f"{label}  |  {name}", font=font)
                sheet.paste(Image.fromarray(frames[pid*4+col, side]), (left, y+27))
            draw.multiline_text((x+5, y+292), textwrap.fill(rows[pid][1], 78), font=font)
    return sheet


def generate(sim, terrain_maps, plan, rows, batch_size):
    import torch

    with TemporaryDirectory(dir=DATA) as tmp:
        frames = np.empty((64, 2, 256, 384, 3), np.uint8)
        pipe, state = load_batched_pipeline()
        for start in (0, 32):
            group = rows[plan[start].pid][0]
            for i in range(start, start+32, batch_size):
                crops = plan[i:min(i+batch_size, start+32)]
                decoded = translate(pipe, state, [inputs(terrain_maps, c, group) for c in crops],
                                    ["txm_ortho_rpg, " + rows[c.pid][1] for c in crops],
                                    [c.seed for c in crops], guidance_scale=7.8,
                                    strength=0.72 if group == DESERT else 0.60,
                                    negative=NEGATIVE + ", " + NEGATIVES[group])
                for j, (c, rgb) in enumerate(zip(crops, decoded, strict=True)):
                    if rgb.std() < 3:
                        raise ValueError(f"Degenerate SDXL frame {i+j}")
                    # Remove residual green background before adding the shared sprite.
                    if group == DESERT:
                        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
                        mask = (h >= 35) & (h <= 90) & (s >= 35)
                        rgb[mask] = (v[mask, None]/255) * np.array([255, 222, 152])
                    frames[i+j] = composite(sim, c, rgb)
            print(f"Rendered {start+32}/64", flush=True)
        del pipe, state
        gc.collect()
        torch.cuda.empty_cache()
        vae = load_sd2()
        z = np.empty((2, 64, 4, 32, 48), np.float16)
        for side in range(2):
            for i in range(0, 64, 16):
                z[side, i:i+16] = encode(vae, frames[i:i+16, side])
        ids = np.int32([c.pid for c in plan])
        staged = Path(tmp) / SHARD.name
        np.savez(staged, z_canon=z[0], z_trans=z[1], prompts=np.array([p for _, p in rows], dtype="U211")[ids],
                 prompt_ids=ids, player_box=np.uint8([player_box(c.state, c.camera) for c in plan]))
        PREVIEW.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=PREVIEW.parent) as dest:
            png = Path(dest) / PREVIEW.name
            preview(frames, rows).save(png)
            staged.replace(SHARD)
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
    audit([p for _, p in rows])
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    terrain_maps = terrain(sim)
    plan = select(sim, terrain_maps, rows)
    for c in (plan[0], plan[32]):
        _, rgb = inputs(terrain_maps, c, rows[c.pid][0])
        tree, lawn = (m[window(c.camera)] for m in terrain_maps[2:])
        native = rgb[::4, ::4]
        for mask in (tree, lawn):
            pixels = native[mask]
            if c.pid == 0:
                assert (pixels[:, 0] > pixels[:, 1]).all()
            elif mask is tree:
                assert (pixels[:, 2] > pixels[:, 1]).all()
            else:
                assert (pixels[:, 1] > pixels[:, 0]).all()
    print("CPU checks passed: 16 prompts, 64 northern crops, 9 held-out prompts, 6 forbidden combinations.", flush=True)
    if args.check_cpu:
        return
    generate(sim, terrain_maps, plan, rows, args.batch_size)
    from scripts.train_strategy_c_translator import Sources
    sources = Sources(DATA)
    assert sources.ends.tolist() == [1280, 1728, 1872, 1936]
    shard = sources.shards[-1]
    for ref in sources.shards[:-1]:
        assert shard.keys() == ref.keys() and all(shard[k].dtype == ref[k].dtype for k in shard)
    for key in ("z_canon", "z_trans"):
        assert shard[key].shape == (64, 4, 32, 48) and np.isfinite(shard[key]).all()
    assert np.array_equal(shard["prompt_ids"], np.repeat(np.arange(16), 4))
    assert shard["prompts"].tolist() == [rows[c.pid][1] for c in plan]
    audit(shard["prompts"].tolist())
    print("Verified four shards, 1936 pairs, matching schema and finite fp16 latents.")


if __name__ == "__main__":
    main()
