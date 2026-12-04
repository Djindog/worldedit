"""Exercise the live engine from Gaussian noise and measure synchronized, host-frame timings."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_strategy_c_translator import UNSEEN
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/strategy_c_v3_1"
WINTER = UNSEEN["unseen_winter_alpine"]
LAVA = UNSEEN["unseen_comp_medieval_lava"]
SNOWY_EDO = UNSEEN["unseen_comp_snowy_edo"]
ARCHES = ["original", "edo_sakura", "chinese_imperial", WINTER, LAVA, SNOWY_EDO]
NAMES = {WINTER: "Winter Alpine", LAVA: "Medieval Lava [Comp]", SNOWY_EDO: "Snowy Edo [Comp]"}
STYLES = {"HD Watercolor": "delicate watercolor painting on textured paper with soft ink washes",
          "HD Clay Diorama": "handcrafted miniature clay diorama with warm studio lighting"}
WALK = [4]*5 + [1]*5 + [3]*5 + [2]*5


def disk_check(out):
    required = 500 * 1024**2
    if shutil.disk_usage(out).free < required:
        raise OSError(f"Need {required} free bytes for showcase artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--tag", default="v3_1")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    disk_check(out)
    torch.manual_seed(42)
    engine = WorldEditEngine(num_steps=3, compile_fast_path=True)
    assert engine.use_strategy_c and not engine.use_worldmem_attn
    assert engine.stage1_mode == "ncc_no_odom" and not hasattr(engine, "odometry")
    assert engine._unseen_walk == (True, 2, 1.8)
    engine.warmup()
    assert engine._trans_graph_b1 and engine._trans_graph_b2
    metrics = dict(walk_fps={}, switch_ms={}, cached_switch_ms={}, hd_walk_fps={}, hd_adapt_sec={})
    video = out / f"worldedit_{args.tag}_showcase.mp4"
    matrix = Image.new("RGB", (3*384, 4*284))
    draw = ImageDraw.Draw(matrix)
    count = 0

    def walk(actions, surface, switch_ms, writer, edit_label="", visible_cells=None):
        nonlocal count
        elapsed = 0
        positions = []
        for action in actions:
            t = perf_counter()
            result = engine.step(action)
            elapsed += perf_counter() - t
            positions.append(result["cam_pos"])
            if visible_cells is not None:
                _, mask = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
                visible_cells.append(int(mask.count_nonzero().item()))
            rgb = result["frame"]
            if surface.startswith("HD"):
                assert rgb.shape == (512, 768, 3)
            assert rgb.std() > 1
            canvas = np.zeros((560, 768, 3), np.uint8)
            canvas[:512] = cv2.resize(rgb, (768, 512), interpolation=cv2.INTER_NEAREST)
            arch = engine.active_arch
            label = NAMES.get(arch, arch.replace("_", " ").title())
            cv2.putText(canvas, f"World: {label}   |   Surface: {surface}", (10, 532),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Walk {result['fps']:.1f} FPS   |   Architecture switch {switch_ms:.1f} ms{edit_label}",
                        (10, 553), cv2.FONT_HERSHEY_SIMPLEX, .52, (140, 225, 255), 1, cv2.LINE_AA)
            writer.append_data(canvas)
            count += 1
        disk_check(out)
        return round(len(actions)/elapsed, 3), positions, rgb

    with imageio.get_writer(video, fps=15, codec="libx264", macro_block_size=1) as writer:
        for arch in ARCHES:
            start = engine.reset(seed=42)
            assert not engine.memory.edits and engine.memory.valid.any()
            metrics["start_ms"] = start["latency_ms"]
            z = engine.hist[0].clone()
            res = engine.set_world_architecture(arch)
            assert torch.equal(z, engine.hist[0])
            ms = round(res["switch_sec"]*1000, 3)
            metrics["switch_ms"][arch] = ms
            cached = engine.set_world_architecture(arch)
            assert np.array_equal(cached["frame"], res["frame"])
            metrics["cached_switch_ms"][arch] = round(cached["switch_sec"]*1000, 3)
            fps, _, _ = walk(WALK, "16-bit Pixel Art", ms, writer)
            metrics["walk_fps"][arch] = fps
            if arch == "original":
                reference_latent = engine.hist[0].clone()
            assert torch.equal(reference_latent, engine.hist[0])
            print(arch, fps, ms, flush=True)

        matrix_arches = ["original", "edo_sakura", WINTER, LAVA] if args.tag in ("w3", "w4") else ["original", "edo_sakura", LAVA, SNOWY_EDO]
        for row, arch in enumerate(matrix_arches):
            for col, (label, prompt) in enumerate([("16-bit Pixel Art", ""), *STYLES.items()]):
                start = engine.reset(seed=42)
                if row == col == 0:
                    scene = start["frame"].copy()
                assert np.array_equal(start["frame"], scene)
                res = engine.set_world_architecture(arch)
                rgb = res["frame"]
                if col:
                    styled = engine.set_global_style(prompt)
                    rgb = styled["frame"]
                    assert rgb.shape == (512, 768, 3)
                    cross = engine.set_world_architecture(arch)
                    assert cross["frame"].shape == rgb.shape and cross["active_style"] == prompt
                    key = f"{arch} / {label}"
                    fps, _, _ = walk(WALK[:10], label, cross["switch_sec"]*1000, writer)
                    metrics["hd_walk_fps"][key] = fps
                    metrics["hd_adapt_sec"][key] = styled["switch_sec"]
                    print(key, fps, "peak GB", torch.cuda.max_memory_allocated()/1e9, flush=True)
                x, y = col*384, row*284
                matrix.paste(Image.fromarray(rgb).resize((384, 256), Image.Resampling.LANCZOS), (x, y+28))
                draw.text((x+6, y+6), f"{NAMES.get(arch, arch.replace('_',' ').title())}  /  {label}", fill="white")
        matrix.save(out / f"strategy_c_4x3_disentanglement_{args.tag}.png")
        engine.reset(seed=42)
        res = engine.set_world_architecture("chinese_imperial")
        t = perf_counter()
        edit = engine.edit_object("orange pumpkin", seed=44, override_box_px=(6, 97, 32, 122))
        metrics["edit_sec"] = round(perf_counter()-t, 3)
        assert len(engine.memory.edits) == 1 and engine._z_trans_prev is not None
        origin = engine.memory.cam_x, engine.memory.cam_y
        initial_pin, initial_mask = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
        assert initial_mask.any()
        visible_cells = []
        _, path, revisit = walk([4]*6+[1]*6+[3]*6+[2]*6, "16-bit Pixel Art", res["switch_sec"]*1000, writer,
                       edit_label="   |   Edit: orange pumpkin", visible_cells=visible_cells)
        pin, mask = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
        assert torch.equal(mask, initial_mask) and torch.equal(pin*mask, initial_pin*initial_mask)
        distances = [abs(cx-origin[0])+abs(cy-origin[1]) for cx, cy in path]
        offscreen = visible_cells.count(0)
        assert offscreen and path[-1] == origin, "The edit must leave the viewport and return"

        x0, y0, x1, y1 = edit["box_px"]
        delta = np.subtract(edit["frame"][y0:y1, x0:x1], revisit[y0:y1, x0:x1], dtype=np.float64)
        edit_psnr = 10 * np.log10(255**2 / np.mean(delta**2))
        metrics["revisit"] = dict(edit_box_psnr_db=edit_psnr, origin=origin, path=path, max_distance=max(distances),
                                  final_distance=distances[-1], offscreen_frames=offscreen, visible_pinned_cells=int(mask.sum()),
                                  box=edit["box_px"], localization=edit["loc_method"])
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == count
    assert (int(cap.get(3)), int(cap.get(4))) == (768, 560)
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape == (560, 768, 3) and frame[:512].std() > 1
        decoded += 1
    cap.release()
    assert decoded == count == len(ARCHES)*len(WALK) + 4*len(STYLES)*10 + len(path)
    metrics.update(video_frames=count, peak_vram_gb=round(torch.cuda.max_memory_allocated()/1e9, 4),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved()/1e9, 4))
    (out / f"e2e_metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2)+"\n")
    assert metrics["peak_vram_gb"] <= 18.5
    disk_check(out)


if __name__ == "__main__":
    main()
