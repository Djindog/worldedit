"""Live Gaussian-start Phase A benchmark. Run with --verify-default after selecting a policy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/strategy_c"
METRICS = OUT / "phase_a_metrics.json"
TIMES = (0, 15, 30, 45, 60)
ACTIONS = [4]*16 + [1]*12 + [3]*16 + [2]*12 + [4]*4
UNSEEN = {
    "unseen_cyber_sakura": "futuristic cyberpunk neon megacity blended with pink cherry blossom trees, dark steel sci-fi towers, cyan holographic shrines, 16-bit SNES RPG top-down pixel art",
    "unseen_medieval_lava": "medieval European stone castle fortress surrounded by glowing orange volcanic lava rivers, dark basalt bridges, and ember-lit watchtowers, 16-bit SNES RPG top-down pixel art",
    "unseen_winter_alpine": "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, warm glowing lantern windows, and icy cobblestone paths, 16-bit SNES RPG top-down pixel art",
}
THEMES = ["original", "medieval_stone", "chinese_imperial", *UNSEEN]
CONFIGS = {"cfg15_2step": (True, 2, 1.5), "cfg18_3step": (True, 3, 1.8),
           "stateless_4step": (False, 4, 2.0)}
BASE = "cfg15_2step"


class ReplayCounter:
    def __init__(self, graph):
        assert graph is not None
        self.graph = graph
        self.count = 0

    def replay(self):
        self.graph.replay()
        self.count += 1


def edge_map(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1))


def aligned_mae(old, new, dx, dy):
    h, w = old.shape[:2]
    ox, oy = max(dx, 0), max(dy, 0)
    nx, ny = max(-dx, 0), max(-dy, 0)
    w, h = w - abs(dx), h - abs(dy)
    return np.abs(old[oy:oy+h, ox:ox+w].astype(np.float32) - new[ny:ny+h, nx:nx+w]).mean()


def rollout(engine, theme):
    reset = engine.reset(seed=42)
    assert reset["stage1_mode"] == engine.stage1_mode
    assert bool(engine.memory.valid.any()) == (engine.stage1_mode == "canon_mem")
    graphs = (engine._trans_graph_b1, engine._trans_graph_b2)
    counts = [g.count for g in graphs]
    prompt = UNSEEN.get(theme, theme)
    _, text = engine._strategy_prompt(prompt)
    if text:
        engine._seq_cache.pop(text, None)
    cached = text in engine._seq_cache
    torch.cuda.synchronize()
    start = perf_counter()
    first = engine.set_world_architecture(prompt, seed=42)
    torch.cuda.synchronize()
    switch_ms = (perf_counter()-start)*1000
    frames = [first["frame"]]
    prev = first["frame"]
    pos = (engine.memory.cam_x, engine.memory.cam_y)
    first_at = {pos: prev}
    def latent():
        z = engine._z_trans_prev if engine._z_trans_prev is not None else engine.hist[0]
        return z[0].permute(1, 2, 0).cpu().numpy()
    prev_z = latent()
    digest = hashlib.sha256()
    elapsed = 0.0
    stops = 0
    screen_pixels, screen_latents = [], []
    pix, lat, edge, sharp, revisit, poses = [], [], [], [], [], [pos]
    for t, action in enumerate(ACTIONS, 1):
        start = perf_counter()
        result = engine.step(action)
        torch.cuda.synchronize()
        elapsed += perf_counter()-start
        rgb = result["frame"]
        assert rgb.std() > 1
        z = latent()
        canon = result["canon_frame"]
        if canon is None:
            canon = engine._decode_canonical(engine.hist[0])
        digest.update(engine.hist[0].cpu().numpy().tobytes())
        new = result["cam_pos"]
        dx, dy = new[0]-pos[0], new[1]-pos[1]
        screen_pixels.append(aligned_mae(prev, rgb, 0, 0)/255)
        screen_latents.append(aligned_mae(prev_z, z, 0, 0))
        pix.append(aligned_mae(prev, rgb, dx*8, dy*8)/255)
        lat.append(aligned_mae(prev_z, z, dx, dy))
        e, c = edge_map(rgb), edge_map(canon)
        edge.append(np.sum(e*c)/np.sqrt(np.sum(e*e)*np.sum(c*c)))
        sharp.append(e.mean())
        if new in first_at and new != pos:
            revisit.append(aligned_mae(first_at[new], rgb, 0, 0)/255)
        first_at.setdefault(new, rgb)
        poses.append(new)
        stops += int(not result["moved"])
        prev_z, prev, pos = z, rgb, new
        if t in TIMES:
            frames.append(rgb)
    calls = [g.count-n for g, n in zip(graphs, counts)]
    assert sum(calls) or theme == "original"
    metrics = dict(fps=len(ACTIONS)/elapsed, switch_ms=switch_ms, prompt_cached=cached,
                   screen_pixel_mae=float(np.mean(screen_pixels)), screen_latent_mae=float(np.mean(screen_latents)),
                   pixel_mae=float(np.mean(pix)), latent_mae=float(np.mean(lat)), edge_cos=float(np.mean(edge)),
                   edge_strength=float(np.mean(sharp)), revisit_mae=float(np.mean(revisit)) if revisit else None,
                   revisits=len(revisit), stopped_steps=stops, camera_xy=poses,
                   canon_sha256=digest.hexdigest(), graph_replays_b1_b2=calls)
    print(engine.stage1_mode, theme, f"{metrics['fps']:.3f} FPS", flush=True)
    return metrics, frames


def contact_sheet(images):
    rows = [(theme, mode, BASE) for theme in THEMES for mode in ("raw_no_odom", "canon_mem")]
    rows += [(theme, "canon_mem", cfg) for theme in ("unseen_winter_alpine", "unseen_medieval_lava")
             for cfg in CONFIGS]
    w, h, left = 240, 160, 225
    canvas = Image.new("RGB", (left+5*(w+2), 44+len(rows)*(h+3)), "#17212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for i, t in enumerate(TIMES):
        draw.text((left+i*(w+2)+w//2, 22), f"t = {t}", font=font, anchor="mm")
    for j, (theme, mode, cfg) in enumerate(rows):
        y = 44+j*(h+3)
        name = theme.removeprefix("unseen_").replace("_", " ").title()
        label = cfg if j >= 2*len(THEMES) else ("Old Mode C" if mode=="raw_no_odom" else "Fixed canon_mem")
        draw.multiline_text((10, y+52), name+"\n"+label, font=font, spacing=6)
        for i, rgb in enumerate(images[mode, theme, cfg]):
            canvas.paste(Image.fromarray(rgb).resize((w,h), Image.Resampling.NEAREST), (left+i*(w+2), y))
    canvas.save(OUT / "qa_phase_a_live_rollout.png")


def score_prompts(images, runs):
    model_id = "openai/clip-vit-base-patch32"
    opts = dict(revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", local_files_only=True)
    clip = CLIPModel.from_pretrained(model_id, **opts).eval()
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False, **opts)
    for (mode, theme, cfg), frames in images.items():
        if theme in UNSEEN:
            batch = processor(text=[UNSEEN[theme]], images=frames[1:], return_tensors="pt", padding=True)
            scores = clip(**batch).logits_per_image / clip.logit_scale.exp()
            runs[mode][theme][cfg]["clip_cos"] = scores.mean().item()


@torch.no_grad()
def main(verify):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    engine = WorldEditEngine(use_strategy_c=True)
    engine.warmup()
    engine._trans_graph_b1 = ReplayCounter(engine._trans_graph_b1)
    engine._trans_graph_b2 = ReplayCounter(engine._trans_graph_b2)
    OUT.mkdir(parents=True, exist_ok=True)
    if verify:
        data = json.loads(METRICS.read_text())
        assert engine.stage1_mode == "canon_mem" and engine._unseen_walk == CONFIGS[data["winner"]]
        verification = {}
        for theme in ["medieval_stone", *UNSEEN]:
            m, _ = rollout(engine, theme)
            cfg = data["winner"] if theme in UNSEEN else BASE
            reference = data["runs"]["canon_mem"][theme][cfg]
            for key in ("canon_sha256", "pixel_mae", "latent_mae", "edge_cos", "revisit_mae"):
                assert m[key] == reference[key], (theme, key)
            assert m["graph_replays_b1_b2"] == ([0, 4+60*engine._unseen_walk[1]] if theme in UNSEEN else [124, 0])
            assert m["fps"] >= 12
            verification[theme] = m
        engine.reset(seed=42)
        views = engine._generate_self_lookahead_views()
        for _ in range(18):
            engine.step(4)
        assert torch.equal(engine.hist[0], views[0][0])
        assert np.array_equal(engine.current_display_rgb, views[0][1])
        data["lookahead_first_branch_matches_live"] = True
        data["final_default_verification"] = verification
    else:
        runs, images = {}, {}
        for mode in ("raw_no_odom", "canon_mem"):
            engine.stage1_mode = mode
            runs[mode] = {}
            for theme in THEMES:
                runs[mode][theme] = {}
                configs = CONFIGS if theme in UNSEEN and mode == "canon_mem" else [BASE]
                for cfg in configs:
                    engine._unseen_walk = CONFIGS[cfg]
                    m, images[mode, theme, cfg] = rollout(engine, theme)
                    runs[mode][theme][cfg] = m
                    assert m["canon_sha256"] == runs[mode]["original"][BASE]["canon_sha256"]
        score_prompts(images, runs)
        contact_sheet(images)
        summary = {}
        for cfg in CONFIGS:
            rows = [runs["canon_mem"][theme][cfg] for theme in UNSEEN]
            summary[cfg] = {k: float(np.mean([r[k] for r in rows])) for k in
                            ("fps", "edge_cos", "edge_strength", "pixel_mae", "latent_mae", "revisit_mae", "clip_cos")}
            summary[cfg]["min_fps"] = min(r["fps"] for r in rows)
        eligible = [cfg for cfg in CONFIGS if summary[cfg]["min_fps"] >= 12]
        # Equal-weight ordinal ranks across fidelity, structure, crispness, continuity and revisit.
        ranks = {cfg: 0 for cfg in eligible}
        for key, sign in (("clip_cos",-1), ("edge_strength",-1), ("edge_cos",-1), ("pixel_mae",1), ("revisit_mae",1)):
            for rank, cfg in enumerate(sorted(eligible, key=lambda c: sign*summary[c][key])):
                ranks[cfg] += rank
        winner = min(eligible, key=lambda c: (ranks[c], -summary[c]["fps"])) if eligible else None
        data = dict(seed=42, actions=ACTIONS, prompts=UNSEEN, configs=CONFIGS, runs=runs,
                    unseen_means=summary, quality_rank_sum=ranks, winner=winner,
                    protocol="Host-visible step FPS excludes QA. Pixel [0,1] and latent MAE compare overlap aligned by each mode’s reported pose. The screen_* metrics use fixed screen coordinates in both modes. Revisit MAE uses first view at a re-entered camera pose. Edge cosine and mean strength use grayscale Sobel magnitudes. CLIP ViT-B/32 prompt cosine averages t=15,30,45,60.")
        print(json.dumps(summary, indent=2), "winner", winner)
    METRICS.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-default", action="store_true")
    main(parser.parse_args().verify_default)
