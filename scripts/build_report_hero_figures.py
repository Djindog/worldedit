"""Build the report plates from benchmark frames, preserving native pixel crops.

Hero 2 expects the same town-center evaluation for both checkpoints. Run the
baseline with --out-dir outputs/wave3/baseline_v3 --suffix _v3 and the same
CFG and walk steps as the final evaluation. Hero 3 also runs two live edits.
"""
import io
import json
import sys
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/wave3"
W2 = ROOT / "outputs/wave2"
SHOW = ROOT / "docs/showcase"
INK, MUTED, ACCENT = "#192d32", "#435c60", "#09655b"
BG, RULE = "#f7f7f1", "#bacac5"
W, H = 384, 256


def read(path):
    return json.loads(path.read_text())


def label(page, x, y, value, size, width, color=INK, bold=False):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    draw = ImageDraw.Draw(page)
    box = draw.textbbox((x, y), value, font=font, anchor="lt")
    if box[2] > min(x + width, page.width) or box[3] > page.height:
        raise ValueError(f"Text exceeds its cell: {value!r} {box}")
    draw.text((x, y), value, font=font, fill=color, anchor="lt")


def plate(width, height, kicker, title, caption):
    page = Image.new("RGB", (width, height), BG)
    label(page, 24, 18, kicker, 19, width-48, ACCENT, True)
    label(page, 24, 53, title, 42, width-48, bold=True)
    label(page, 26, 114, caption, 23, width-52, MUTED)
    ImageDraw.Draw(page).line((24, 156, width-24, 156), fill=RULE, width=2)
    return page


def cell(page, frame, x, y):
    assert frame.size == (W, H) and x+W < page.width and y+H < page.height
    ImageDraw.Draw(page).rectangle((x-1, y-1, x+W, y+H), outline=RULE)
    page.paste(frame, (x, y))


def crop(source, x, y):
    assert x >= 0 and y >= 0 and x+W <= source.width and y+H <= source.height
    return source.crop((x, y, x+W, y+H))


def publish(name, page):
    page.save(OUT / f"{name}.png")
    for scale in (1.0, 0.9, 0.8, 0.7, 0.6):
        size = tuple(round(n * scale) for n in page.size)
        preview = page if scale == 1 else page.resize(size, Image.Resampling.LANCZOS)
        for quality in range(94, 75, -2):
            buf = io.BytesIO()
            preview.save(buf, "JPEG", quality=quality, optimize=True, subsampling=0)
            if buf.tell() < 900_000:
                (SHOW / f"{name}.jpg").write_bytes(buf.getvalue())
                return
    raise ValueError(f"JPEG exceeds budget: {name}")


def hero1():
    controls = read(ROOT/"outputs/strategy_c/stage1_odometry_free_ablation.json")["modes"]
    ncc = read(W2/"stage1_ncc_mem_w2_eval.json")["final"]["mean"]
    source = Image.open(W2/"qa_w2_ncc_stage1_strip.png")
    page = plate(1776, 2180, "FIGURE 1   /   CANONICAL WORLD MODEL",
                 "How much does odometry contribute?",
                 "Selected frames from two Paper Town episodes. Scores average all four held-out episodes, 60 steps each.")
    headings = [("Ground Truth", "(Tuxemon Sim)", "VAE-decoded reference"),
                ("No Odom / No Mem", "Mode C", f"{controls['C_pt_v1_action_shift_no_mem']['mean']['rgb_psnr_db']:.2f} dB"),
                ("Learned Odom + Mem", "Mode E", f"{controls['E_ref_with_odom_mem']['mean']['rgb_psnr_db']:.2f} dB"),
                ("Zero-Odom Self-NCC + Mem", "Ours", f"{ncc['rgb_psnr_db']:.2f} dB | {ncc['camera_accuracy']:.2%} Cam | {ncc['collision_accuracy']:.0%} Coll")]
    for col, (name, method, score) in enumerate(headings):
        x = 170 + col*398
        label(page, x, 177, name, 23, W, bold=True)
        label(page, x, 214, method, 21, W, MUTED)
        label(page, x, 250, score, 20, W, ACCENT, True)
        for row, idx in enumerate([0, 1, 2, 3, 4, 6, 7]):
            y = 290 + row*267
            if col == 0:
                label(page, 24, y+98, f"Ep {92 if idx < 4 else 94}", 24, 140, bold=True)
                label(page, 24, y+139, f"t = {(3, 18, 38, 62)[idx % 4]}", 21, 140, MUTED)
            cell(page, crop(source, 112+388*col, 60+260*idx), x, y)
    publish("hero1_odometry_ablation_q1", page)


def town(directory, tag, step):
    data = read(directory/f"eval_town_center_metrics_{tag}.json")
    assert data["checkpoint"]["step"] == step
    grids = {key: Image.open(directory/f"eval_{name}_{tag}.png")
             for key, name in [("seen", "seen_8themes"), ("unseen", "unseen_comp")]}
    return data, grids


def town_frame(data, grids, key, t):
    if key in data["seen"]:
        group, row, col = "seen", list(data["seen"]).index(key), {0: 1, 28: 3, 56: 4}[t]
    else:
        group, col = "unseen", {0: 0, 28: 2, 56: 4}[t]
        row = 0 if key == "canonical" else 1 + list(data[group]).index(key)
    return crop(grids[group], 225+col*387, 40+row*259)


def hero2():
    base = town(OUT/"baseline_v3", "v3", 30000)
    final = town(OUT, "w3", 41500)
    for field in ("trajectory", "seed", "prompts", "switch_steps", "seen_walk_steps",
                  "unseen_walk_steps", "seen_cfg", "unseen_switch_cfg", "unseen_walk_cfg"):
        assert base[0][field] == final[0][field], field
    gain = final[0]["seen"]["edo_sakura"]["gt_psnr_db"] - base[0]["seen"]["edo_sakura"]["gt_psnr_db"]
    page = plate(2610, 2218, "FIGURE 2   /   PIXEL TRANSLATOR",
                 "Architecture translation across two checkpoints",
                 f"Matched simulator inputs, prompts, seed and sampler. Edo Sakura gains {gain:.2f} dB against its paired target over 60 frames.")
    rows = [("Canonical", "canonical"), ("Edo Sakura", "edo_sakura"),
            ("Winter Alpine", "unseen_winter_alpine"), ("Egypt Pyramid", "unseen_egypt_pyramid"),
            ("Medieval Lava", "unseen_comp_medieval_lava"), ("Snowy Edo", "unseen_comp_snowy_edo"),
            ("Underwater Roman", "unseen_comp_underwater_roman")]
    for j, (t, title) in enumerate([(0, "Switch"), (28, "North yard"), (56, "Revisit")]):
        x = 214+j*800
        label(page, x, 178, f"t = {t}   /   {title}", 28, 780, bold=True)
        for arm, (run, name) in enumerate([(base, "Baseline v3  ·  30,000"), (final, "Final v3.3  ·  41,500")]):
            left = x+arm*392
            label(page, left, 226, name, 22, W, ACCENT, True)
            for i, (theme, key) in enumerate(rows):
                y = 271+268*i
                frame = town_frame(*run, key, t)
                if key == "canonical":
                    assert frame.tobytes() == town_frame(*base, key, t).tobytes()
                if j == arm == 0:
                    label(page, 18, y+101, theme, 17, 192, bold=True)
                    kind = "Shared input" if i == 0 else ("Seen" if i == 1 else ("Composition" if i > 3 else "Unseen"))
                    label(page, 18, y+136, kind, 18, 192, MUTED)
                cell(page, frame, left, y)
    label(page, 24, 2160, "At t = 28, Alpine snow and orange lava cover the paths. The Egyptian north yard retains green ground around the building.", 23, page.width-48, MUTED)
    publish("hero2_iterative_evolution_v3_to_v3_3", page)


def hero3():
    import torch
    from scripts.eval_wave2_edit_visibility import PROMPTS, PUMPKIN, rollout
    from src.world_engine import WorldEditEngine

    torch.manual_seed(42)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    assert engine.stage1_mode == "ncc_no_odom" and engine._unseen_walk == (True, 2, 1.8)
    engine.warmup()
    page = plate(1860, 2040, "FIGURE 3   /   LIVE WORLD EDITING",
                 "Architecture, medium, movement and persistent edits",
                 "Seed 42 starts from Gaussian noise, with zero real frames at t = 0. Each architecture and medium shares the same starting scene.")
    matrix = Image.open(OUT/"strategy_c_4x3_disentanglement_w3.png")
    for col, medium in enumerate(["Pixel Art", "HD Watercolor", "HD Clay Diorama"]):
        x = 249+col*554
        label(page, x, 185, medium, 26, W, ACCENT, True)
        for row, arch in enumerate(["Original", "Edo Sakura", "Winter Alpine", "Medieval Lava"]):
            y = 237+row*265
            if col == 0:
                label(page, 24, y+95, arch, 24, 220, bold=True)
                if row == 3:
                    label(page, 24, y+133, "Composition", 21, 220, MUTED)
            cell(page, crop(matrix, col*W, row*284+28), x, y)
    label(page, 24, 1330, "A pumpkin edit leaves the viewport and returns", 32, 1800, bold=True)
    cases = read(W2/"edit_visibility_final_metrics.json")["cases"]
    before, after = (mean(r[arm]["revisit_psnr"] for r in cases) for arm in ("before", "after"))
    label(page, 24, 1380, f"Wave 2 seven-case edit-box PSNR: {before:.2f} dB without pin guidance, {after:.2f} dB with feathering. Wave 3 examples below.", 22, 1800, MUTED)
    evidence = {}
    columns = ["Original (before edit)", "After feathered edit-pin", "Off-screen at t = 28", "Revisit at t = 56"]
    for i, title in enumerate(columns):
        label(page, 249+396*i, 1435, title, 23, W, ACCENT, True)
    for row, (theme, title) in enumerate([("winter_alpine", "Winter Alpine"), ("chinese_imperial", "Chinese Imperial")]):
        engine.reset(seed=42)
        original = engine.set_world_architecture(PROMPTS.get(theme, theme))["frame"].copy()
        metrics, frames = rollout(engine, theme, PUMPKIN, True)
        evidence[theme] = metrics
        assert 28 in metrics["offscreen_steps"]
        y = 1480 + 273*row
        label(page, 22, y+74, title, 22, 220, bold=True)
        label(page, 22, y+117, f"{len(metrics['offscreen_steps'])} frames off-screen", 18, 220, MUTED)
        label(page, 22, y+150, f"{metrics['revisit_psnr']:.2f} dB revisit", 19, 220, ACCENT)
        for col, frame in enumerate([original, frames["edit"], frames["offscreen"], frames["revisit"]]):
            cell(page, Image.fromarray(frame), 249+396*col, y)
    (OUT/"hero3_edit_metrics_w3.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n")
    publish("hero3_unified_4axis_showcase", page)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SHOW.mkdir(parents=True, exist_ok=True)
    hero1()
    hero2()
    hero3()
