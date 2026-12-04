"""Generate Edo candidates for visual QA, or install an approved full-resolution PNG."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_strategy_c_data import DATA, encode, load_sd2
from scripts.generate_strategy_c_maps import (
    EDO_THEME as THEME, FORBIDDEN, build_theme_inputs, check_rgb, load_pipeline, translate,
)
from src.tuxemon_sim import ACTION_IDLE, PaperTownSimulator, SimState

KEY = "edo_sakura"
K = 2
MAPS = DATA / "maps_24"
MAP = MAPS / f"{KEY}_map.png"
BACKUP = MAPS / f"{KEY}_map_v3_pink_backup.png"
OUTPUT = ROOT / "outputs/strategy_c"
SIZE = (1280, 640)


def check_wording():
    for wording in (KEY, THEME["prompt"], THEME["negative_prompt"], *THEME["variants"].values()):
        lower = wording.casefold()
        hits = sorted(w for w in FORBIDDEN | {"lava"} if w in lower)
        if hits or ("cyberpunk" in lower and "sakura" in lower):
            raise ValueError(f"Held-out wording in {wording!r}: {hits}")
    print("Held-out check passed for generation prompts and all five variants.", flush=True)


def make_grid(images):
    sheet = Image.new("RGB", (1616, 960), "#20242a")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    xs = (16, 416, 816, 1216)
    for x, name in zip(xs, ("Full Map", "West center", "Town center", "East center")):
        draw.text((x, 8), name, font=font, fill="white")
    for i, (label, im) in enumerate(images):
        y = 44 + i * 304
        draw.text((16, y), label, font=font, fill="white")
        sheet.paste(im.resize((384, 192), Image.Resampling.BOX), (16, y + 64))
        for x, (left, top) in zip(xs[1:], ((224, 160), (448, 192), (704, 224))):
            sheet.paste(im.crop((left, top, left + 384, top + 256)), (x, y + 32))
    sheet.save(OUTPUT / "qa_phase_c_edo_before_after.png")


def generate():
    import torch

    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    alpha = sim.above_rgba[..., 3:4].astype(np.float32) / 255
    full = np.rint(alpha * sim.above_rgba[..., :3] + (1 - alpha) * sim.ground_rgb).astype(np.uint8)
    struct, init = build_theme_inputs(full, sim.collision_mask, THEME["palette"])
    with Image.open(BACKUP if BACKUP.exists() else MAP) as im:
        images = [("Old Pink edo_sakura", im.convert("RGB").resize(SIZE, Image.Resampling.NEAREST))]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipe, state = load_pipeline()
    for seed in (102, 202):
        pipe.vae.to(torch.float32)
        rgb = translate(pipe, state, struct, init, THEME, seed, full_resolution=True)
        check_rgb(rgb, (640, 1280, 3))
        im = Image.fromarray(rgb)
        path = OUTPUT / f"edo_cand_{seed}.png"
        im.save(path)
        print(f"Saved {path}", flush=True)
        images.append((f"Cand {seed} Clean Green", im))
    make_grid(images)


def encode_edo(ground, theme_keys):
    """Replay the collector's saved poses, including idle and blocked sprite frames."""
    with np.load(DATA / "traj_meta.npz") as meta:
        if meta["theme_keys"].tolist() != theme_keys:
            raise ValueError("Trajectory theme order differs from the map manifest")
        fields = [meta[name] for name in ("x", "y", "facing", "walk_step", "actions", "collided")]
        assert all(a.shape == (24, 120) for a in fields)
    poses = [
        SimState(int(x), int(y), int(facing), int(step), action != ACTION_IDLE and not blocked, bool(blocked))
        for x, y, facing, step, action, blocked in zip(*(a.flat for a in fields))
    ]
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    above = np.zeros_like(sim.above_rgba)
    samples = np.linspace(0, len(poses) - 1, 60, dtype=int)
    rgb = np.empty((60, 256, 384, 3), dtype=np.uint8)
    latents = np.empty((len(poses), 4, 32, 48), dtype=np.float16)
    vae = load_sd2()
    for start in range(0, len(poses), 16):
        frames = [sim.render(s, ground, above) for s in poses[start:start + 16]]
        assert all(frame.shape == (256, 384, 3) and frame.dtype == np.uint8 for frame in frames)
        stop = start + len(frames)
        latents[start:stop] = encode(vae, frames)
        for index in np.flatnonzero((samples >= start) & (samples < stop)):
            rgb[index] = frames[samples[index] - start]
    assert np.isfinite(latents).all()
    return latents.reshape(24, 120, 4, 32, 48), rgb


def install(candidate):
    # Stage and validate every derived artifact before touching the live dataset.
    latent_path = DATA / "traj_latents.npy"
    with latent_path.open("r+b") as lock, TemporaryDirectory(dir=DATA) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(temp)
        shutil.copyfile(candidate, stage / MAP.name)
        with Image.open(stage / MAP.name) as im:
            if (im.format, im.mode, im.size) != ("PNG", "RGB", SIZE):
                raise ValueError("Expected a 1280×640 RGB PNG candidate")
            ground = cv2.resize(np.asarray(im), (640, 320), interpolation=cv2.INTER_AREA)
        check_rgb(ground, (320, 640, 3))
        ground_path = MAPS / f"{KEY}_ground.npy"
        np.save(stage / ground_path.name, ground)

        manifest = MAPS / "themes_meta.json"
        meta = json.loads(manifest.read_text())
        keys = list(meta["themes"])
        assert len(keys) == 24 and keys[K] == KEY
        meta["themes"][KEY].update(THEME)
        (stage / manifest.name).write_text(json.dumps(meta, indent=2) + "\n")
        lat = np.load(latent_path, mmap_mode="r+")
        assert lat.shape == (24, 24, 120, 4, 32, 48) and lat.dtype == np.float16
        new_lat, samples = encode_edo(ground, keys)
        assert new_lat.shape == lat[K].shape and new_lat.dtype == lat.dtype
        targets = [MAP, ground_path, manifest]
        archive = DATA / "vae_rgb_24themes.npz"
        if archive.exists():
            with np.load(archive) as stored:
                if stored.files != ["frames"]:
                    raise ValueError("Unexpected RGB archive layout")
                frames = stored["frames"]
            assert frames.shape == (1440, 256, 384, 3) and frames.dtype == np.uint8
            frames[K * 60:(K + 1) * 60] = samples
            np.savez(stage / archive.name, frames=frames)
            targets.append(archive)

        # Hard links retain the original files across atomic renames. The large
        # latent file keeps its inode and only the Edo view is ever writable here.
        for path in targets:
            (stage / ("old_" + path.name)).hardlink_to(path)
        if not BACKUP.exists():
            BACKUP.hardlink_to(MAP)
        old_lat = lat[K].copy()
        replaced = []
        try:
            lat[K] = new_lat
            lat.flush()
            for path in targets:
                (stage / path.name).replace(path)
                replaced.append(path)
        except BaseException:
            lat[K] = old_lat
            lat.flush()
            for path in replaced:
                (stage / ("old_" + path.name)).replace(path)
            raise
    print(f"Installed {candidate} and refreshed Edo samples and latent slice {K}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate-candidates", action="store_true")
    mode.add_argument("--install", type=Path, metavar="CAND_PNG_PATH")
    args = parser.parse_args()
    check_wording()
    if args.generate_candidates:
        generate()
    else:
        install(args.install)


if __name__ == "__main__":
    main()
