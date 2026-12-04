"""Wave 3 paired held-out and live speed/quality comparisons."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from scripts import train_stage1_ncc_mem as heldout
from scripts.eval_stage1_no_odom import STRIP_TIMES
from src import world_engine
from src.latent_ncc import DATA, two_pass_step

OUT = ROOT / "outputs/wave3"


@contextmanager
def generation_steps(module, count):
    """Override only the second sampler call within a real NCC step."""
    def evaluate(memory, previous, action, sample, *args, **kwargs):
        def sample_pass(mem, mask, steps):
            assert steps in (1, 3)
            return sample(mem, mask, count if steps == 3 else steps)
        return two_pass_step(memory, previous, action, sample_pass, *args, **kwargs)
    with patch.object(module, "two_pass_step", evaluate):
        yield


def offline():
    snap = heldout.pretrained_snapshot("sd2")
    model = heldout.EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(heldout.CKPT))
    model.cuda().eval()
    vae = heldout.load_vae(snap).cuda()
    frames = np.load(DATA / "latents.npy", mmap_mode="c")
    rows, images = {}, {}
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    for count in (3, 2):
        with generation_steps(heldout, count):
            rows[count], images[count] = heldout.evaluate(
                model, vae, frames, meta, record_events=True, protect=True)
        for ep, row in rows[count]["per_episode"].items():
            events = row.pop("events")
            if count == 3 and ep == 95:
                diagnostic = next(event for event in events if event["t"] == 40)
            for metric in ("camera", "collision"):
                total = row[metric + "_total"]
                row[metric + "_accuracy"] = row[metric + "_correct"] / total if total else None
        print("held-out", count, rows[count]["mean"], flush=True)
    return rows, images, diagnostic


def comparison_strip(images, runs, generations):
    from PIL import Image, ImageDraw, ImageFont

    # Native-resolution frames, paired horizontally within each time column.
    width, height, gutter = 384, 256, 238
    times = (0, 15, 30, 60)
    top_rows = 4
    canvas = Image.new("RGB", (gutter + 8*(width+3), 90 + (top_rows + 5*len(generations))*(height+4)), "#182129")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)

    def label(x, y, value):
        draw.text((x, y), value, font=font, fill="white")

    for block, ep in enumerate((92, 94)):
        x = gutter + 4*block*(width+3)
        for col, name in enumerate(("GT", "NCC gen=3", "NCC gen=2")):
            label(x + col*(width+3), 8, f"Ep {ep}   {name}")
        for i, t in enumerate(STRIP_TIMES):
            y = 40 + i*(height+4)
            label(x-105, y+110, f"t={t}")
            frames = [images[3][ep][0][i], images[3][ep][1][i], images[2][ep][1][i]]
            for col, frame in enumerate(frames):
                canvas.paste(Image.fromarray(frame), (x+col*(width+3), y))
    y = 40 + top_rows*(height+4)
    label(10, y+8, "Unseen / CFG 1.8")
    for j, t in enumerate(times):
        for k, steps in enumerate((3, 2)):
            label(gutter+(2*j+k)*(width+3), y+8, f"t={t}   walk_steps={steps}")
    y += 44
    for count in generations:
        for theme, pair in runs[count].items():
            label(8, y+90, theme.replace("unseen_comp_", ""))
            label(8, y+120, f"NCC gen={count}")
            for j, t in enumerate(times):
                for k, steps in enumerate((3, 2)):
                    canvas.paste(Image.fromarray(pair[steps][t]), (gutter+(2*j+k)*(width+3), y))
            y += height+4
    canvas.save(OUT/"qa_w3_speed_quality.png")


@torch.no_grad()
def episode_live_fps(engine, rows):
    """Replay each held-out action sequence through the warmed live display path."""
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    for count, config in rows.items():
        with generation_steps(world_engine, int(count)):
            for episode, row in config["per_episode"].items():
                ep = int(episode)
                engine.reset(seed=42)
                bank = engine.memory
                bank.reset()
                bank.player_vx = int(meta["x"][ep, 0] - meta["cam_x"][ep, 0]) // 4
                bank.player_vy = int(meta["y"][ep, 0] - meta["cam_y"][ep, 0] - 16) // 4
                seed = torch.from_numpy(latents[ep, :3]).to(engine.device, engine.dtype)
                for t in range(3):
                    if t:
                        bank.advance_pose(*heldout.gt_delta(meta, ep, t))
                    bank.write_observation(seed[t:t+1])
                engine.hist = list(seed.flip((0,)).split(1))
                engine._gen.manual_seed(42)
                torch.cuda.synchronize()
                start = perf_counter()
                for action in meta["actions"][ep, 3:63]:
                    engine.step(int(action))
                torch.cuda.synchronize()
                row["live_canonical_fps"] = 60 / (perf_counter() - start)
        config["mean"]["live_canonical_fps"] = float(np.mean(
            [row["live_canonical_fps"] for row in config["per_episode"].values()]))


def walk_gate(baseline, candidate):
    edge_drop = baseline["edge_cos"] - candidate["edge_cos"]
    clip_drop = baseline["clip_cos"] - candidate["clip_cos"]
    return dict(edge_drop=edge_drop, clip_drop=clip_drop,
                passed=edge_drop <= .01 and clip_drop <= .005)


def live(rows, images, diagnostic):
    from scripts.eval_wave3_multiseed import ACTIONS, PROTOCOL, clip_scorer, prompt_for, walk
    from src.paths import strategy_c_translator_path

    themes = ("winter_alpine", "egypt_pyramid", "atlantis_coral",
              "unseen_comp_medieval_lava", "unseen_comp_snowy_edo")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache()
    path = strategy_c_translator_path()
    extra = torch.load(path, mmap=True, weights_only=True, map_location="cpu")["extra"]
    assert extra["step"] == 38500
    engine = world_engine.WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom")
    engine.warmup()
    episode_live_fps(engine, rows)
    score = clip_scorer()
    mean = rows[2]["mean"]
    eligible = mean["rgb_psnr_db"] >= 32
    gates = dict(psnr_at_least_32=eligible, camera_at_least_98pct=mean["camera_accuracy"] >= .98,
                 collision_at_least_90pct=mean["collision_accuracy"] >= .90)
    generations = (3, 2) if eligible else (3,)
    stage2, frames = {}, {}
    for count in (3, 2):
        with generation_steps(world_engine, count):
            canon, _ = walk(engine, 42, "original", score, ())
            rows[count]["live_canonical_fps"] = canon["fps"]
            if count not in generations:
                continue
            stage2[count], frames[count] = {}, {theme: {} for theme in themes}
            for steps in (3, 2):
                runs = {}
                with patch.object(engine, "_unseen_walk", (True, steps, 1.8)):
                    for theme in themes:
                        runs[theme], frames[count][theme][steps] = walk(engine, 42, theme, score, (0, 15, 30, 60))
                means = {}
                for metric in ("fps", "switch_ms", "edge_cos", "clip_cos", "revisit_mae"):
                    values = [r[metric] for r in runs.values() if r[metric] is not None]
                    means[metric] = float(np.mean(values)) if values else None
                stage2[count][steps] = dict(runs=runs, mean=means)
            base, fast = (stage2[count][s]["mean"] for s in (3, 2))
            stage2[count]["walk2_gate"] = walk_gate(base, fast)
            stage2[count]["per_prompt_gates"] = {
                theme: walk_gate(stage2[count][3]["runs"][theme], stage2[count][2]["runs"][theme])
                for theme in themes}
            print("walk_steps=2 gate", count, stage2[count]["walk2_gate"], flush=True)
    print("gen=2 gate", all(gates.values()), gates, flush=True)
    report = dict(seed=42, actions=ACTIONS, prompts={k: prompt_for(k) for k in themes},
                  stage1=rows, stage1_gen2_gate=dict(**gates, passed=all(gates.values())),
                  stage1_protocol="Episode RGB PSNR from pooled uint8 RGB MSE. Mean episode dB; "
                                  "pooled camera and collision accuracy. Live canonical FPS from "
                                  "a separate warm noise-start original walk; per-episode live FPS replays the held-out seed frames and actions.",
                  diagnostic_ep95_t40=diagnostic, stage2=stage2, walk_cfg=1.8,
                  translator=str(path.relative_to(ROOT)), translator_step=extra["step"],
                  stage1_checkpoint=str(heldout.CKPT.relative_to(ROOT)),
                  offline_decoder="decoder_fp16_papertown_only.pt", live_protocol=PROTOCOL)
    (OUT/"speed_quality_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    comparison_strip(images, frames, generations)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(4)
    live(*offline())
