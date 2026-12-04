"""Build the report plates from benchmark frames, preserving native pixel crops.

Hero 2 expects the same town-center evaluation for both checkpoints. Run the
baseline with --out-dir outputs/wave3/baseline_v3 --suffix _v3 and the same
CFG and walk steps as the final evaluation. Heroes 1 and 3 run live rollouts.
"""
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/wave4"
W3 = ROOT / "outputs/wave3"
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
    from scripts.train_stage1_ncc_mem import CKPT, DATA, evaluate, load_vae
    from src.paths import pretrained_snapshot
    from src.world_model import EditableWorldModel

    controls = read(ROOT/"outputs/strategy_c/stage1_odometry_free_ablation.json")["modes"]
    report = read(OUT/"stage1_ncc_mem_w4_eval.json")
    promoted = next(r for r in report["history"] if r["step"] == report["promoted_step"] and r["checkpoint_updated"])
    ncc, counts = promoted["mean"], promoted["pooled"]
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    model.cuda().eval()
    vae = load_vae(snap).cuda()
    latents = np.load(DATA/"latents.npy", mmap_mode="c")
    with np.load(DATA/"meta.npz") as archive:
        measured, strips = evaluate(model, vae, latents, dict(archive), **report["inference"])
    assert round(measured["mean"]["rgb_psnr_db"], 2) == round(ncc["rgb_psnr_db"], 2)
    for key, expected in counts.items():
        assert sum(row[key] for row in measured["per_episode"].values()) == expected, key
    print("Reloaded Stage 1 checkpoint:", measured["mean"], flush=True)
    predictions = strips[92][1] + strips[94][1]
    source = Image.open(W2/"qa_w2_ncc_stage1_strip.png")
    page = plate(1776, 2180, "FIGURE 1   /   CANONICAL WORLD MODEL",
                 "How much does odometry contribute?",
                 "Selected frames from two Paper Town episodes. Scores average all four held-out episodes, 60 steps each.")
    headings = [("Ground Truth", "(Tuxemon Sim)", "VAE-decoded reference"),
                ("No Odom / No Mem", "Mode C", f"{controls['C_pt_v1_action_shift_no_mem']['mean']['rgb_psnr_db']:.2f} dB"),
                ("Learned Odom + Mem", "Mode E", f"{controls['E_ref_with_odom_mem']['mean']['rgb_psnr_db']:.2f} dB"),
                ("Zero-Odom Self-NCC + Mem",
                 f"{counts['camera_correct']}/{counts['camera_total']} cam  ·  {counts['collision_correct']}/{counts['collision_total']} coll",
                 f"{ncc['rgb_psnr_db']:.2f} dB | {ncc['camera_accuracy']:.0%} Cam | {ncc['collision_accuracy']:.0%} Coll")]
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
            frame = Image.fromarray(predictions[idx]) if col == 3 else crop(source, 112+388*col, 60+260*idx)
            cell(page, frame, x, y)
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
    base = town(W3/"baseline_v3", "v3", 30000)
    final = town(OUT, "w4", 45000)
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
        for arm, (run, name) in enumerate([(base, "Baseline v3  ·  30,000"), (final, "Final v3.4  ·  45,000")]):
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
    coverage = []
    for theme, key in (rows[3], rows[5], rows[6]):
        r, g, b = np.asarray(town_frame(*final, key, 28), dtype=np.int16).transpose(2, 0, 1)
        green = (g >= r + 20) & (g >= b + 20)
        coverage.append(f"{green.mean():.2%} of {theme}")
    label(page, 24, 2160, f"At t = 28, the Egyptian yard is olive. Strong green covers {coverage[0]}, "
          f"{coverage[1]} and {coverage[2]} in the final frames.", 23, page.width-48, MUTED)
    publish("hero2_iterative_evolution_v3_to_v3_4", page)


def hero3():
    import torch
    from scripts.eval_wave4_arch_edit_harmony import PUMPKIN, border_mae, edit, psnr, switch, walk
    from src.world_engine import WorldEditEngine

    torch.manual_seed(42)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    assert engine.stage1_mode == "ncc_no_odom" and engine._unseen_walk == (True, 2, 1.8)
    engine.warmup()
    page = plate(1860, 2040, "FIGURE 3   /   LIVE WORLD EDITING",
                 "Architecture, medium, movement and persistent edits",
                 "Seed 42 starts from Gaussian noise, with zero real frames at t = 0. Each architecture and medium shares the same starting scene.")
    matrix = Image.open(OUT/"strategy_c_4x3_disentanglement_w4.png")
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
    cases = read(OUT/"arch_edit_harmony_metrics.json")["cases"]
    native = [r for r in cases if " -> " not in r["route"]]
    before, after = (mean(r[k] for r in native) for k in ("wave3_border_harmony_mae", "border_harmony_mae"))
    revisit = mean(r["revisit_psnr"] for r in cases)
    label(page, 24, 1380, f"Mean revisit PSNR across {len(cases)} cases is {revisit:.2f} dB. "
          f"Across {len(native)} native edits, mean border MAE fell from {before:.2f} to {after:.2f}.", 22, 1800, MUTED)
    evidence = dict(source="arch_edit_harmony_metrics.json", case_count=len(cases), mean_revisit_psnr_db=revisit,
                    native_case_count=len(native), wave3_native_border_mae=before, wave4_native_border_mae=after,
                    examples={})
    columns = ["Before edit", "Architecture-pinned edit", "Off-screen at t = 28", "Revisit at t = 56"]
    for i, title in enumerate(columns):
        label(page, 249+396*i, 1435, title, 23, W, ACCENT, True)
    for row, (theme, title) in enumerate([("winter_alpine", "Winter Alpine"), ("chinese_imperial", "Chinese Imperial")]):
        engine.reset(seed=42)
        original = switch(engine, theme).copy()
        edited, foreground = edit(engine, PUMPKIN)
        initial, box = edited["frame"], edited["box_px"]
        metrics, midpoint, final = walk(engine)
        assert metrics["returned_to_origin"] and metrics["offscreen_20_to_28"] and metrics["pinned_cells_revisit"] > 0
        metrics.update(edit=PUMPKIN, box_px=box, localization=edited["loc_method"],
                       border_harmony_mae=border_mae(original, initial, box, foreground),
                       revisit_psnr=psnr(initial, final, box))
        evidence["examples"][theme] = metrics
        y = 1480 + 273*row
        label(page, 22, y+74, title, 22, 220, bold=True)
        label(page, 22, y+117, f"{len(metrics['offscreen_steps'])} frames off-screen", 18, 220, MUTED)
        label(page, 22, y+150, f"{metrics['revisit_psnr']:.2f} dB revisit", 19, 220, ACCENT)
        for col, frame in enumerate([original, initial, midpoint, final]):
            cell(page, Image.fromarray(frame), 249+396*col, y)
    (OUT/"hero3_edit_metrics_w4.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n")
    publish("hero3_unified_4axis_showcase", page)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SHOW.mkdir(parents=True, exist_ok=True)
    # Release the offline evaluator's model and CUDA allocator before loading the live editor.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        worker.submit(hero1).result()
    hero2()
    hero3()
