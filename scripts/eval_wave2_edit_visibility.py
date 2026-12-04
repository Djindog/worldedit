"""Paired, seed-42 Strategy C edit visibility from live Gaussian starts."""
import base64
import io
import json
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_v3_1_switch_cfg import PROMPTS
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/wave2"
SHOP = (245, 126, 383, 234)  # Blue-roofed shop in the seed-42 canonical start.
PUMPKIN = "giant orange pumpkin"
FORTRESS = "medieval stone fortress"
CASES = [(theme, PUMPKIN) for theme in
         ("chinese_imperial", "winter_alpine", "edo_sakura", "atlantis_coral")]
CASES += [(theme, FORTRESS) for theme in ("chinese_imperial", "winter_alpine")]
CASES += [("original -> winter_alpine", PUMPKIN)]


def psnr(a, b, box):
    x0, y0, x1, y1 = box
    diff = a[y0:y1, x0:x1].astype(np.float64) - b[y0:y1, x0:x1]
    return float(10 * np.log10(255**2 / np.mean(diff**2)))


def rollout(engine, theme, prompt, enabled):
    cross = theme.startswith("original ->")
    engine.reset(seed=42)
    translate = engine._translate

    def ablate(*args, **kwargs):
        kwargs.update(z_pinned=None, m_pinned=None)
        return translate(*args, **kwargs)

    localize = engine.editor.localize_object
    mask_png = io.BytesIO()

    def capture_mask(*args, **kwargs):
        mask_px, box, method = localize(*args, **kwargs)
        Image.fromarray(mask_px).save(mask_png, format="PNG")
        return mask_px, box, method

    guidance = nullcontext() if enabled else patch.object(engine, "_translate", ablate)
    with guidance:
        if not cross:
            engine.set_world_architecture(PROMPTS.get(theme, theme))
        with patch.object(engine.editor, "localize_object", capture_mask):
            edited = engine.edit_object(prompt, seed=42, override_box_px=SHOP)
        initial = (engine.set_world_architecture(PROMPTS["winter_alpine"])["frame"]
                   if cross else edited["frame"])
        canon = engine._decode_canonical(engine.hist[0])
        # Record the committed latent footprint as well as the pixel-space SAM mask.
        mask = engine.memory.query_pinned(mask_player=False)[1][0, 0].bool().cpu().numpy()
        box = tuple(map(int, edited["box_px"]))
        origin = (engine.memory.cam_x, engine.memory.cam_y)
        path, off, frames = [], [], {"edit": initial}
        elapsed = 0.
        for step, action in enumerate([3]*28 + [4]*28, 1):
            start = perf_counter()
            result = engine.step(action)
            elapsed += perf_counter() - start  # step synchronizes the display decode.
            path.append(result["cam_pos"])
            if engine.memory.query_pinned(mask_player=False)[1].max().item() == 0:
                off.append(step)
                if step <= 28:
                    frames["offscreen"] = result["frame"]
        frames["revisit"] = result["frame"]
        final = engine._decode_canonical(engine.hist[0])
        metrics = dict(box_px=box, localization=edited["loc_method"],
                       mask_px_png_base64=base64.b64encode(mask_png.getvalue()).decode("ascii"),
                       pin_mask_lat_rows=["".join(row.astype(int).astype(str)) for row in mask],
                       canon_edit_sha256=sha256(canon.tobytes()).hexdigest(),
                       canon_revisit_sha256=sha256(final.tobytes()).hexdigest(),
                       origin=origin, path=path, offscreen_steps=off, walk_seconds=elapsed,
                       fps=56/elapsed, revisit_psnr=psnr(initial, result["frame"], box),
                       editor_rgb_edit_psnr=psnr(edited["canon_frame"], initial, box),
                       canonical_edit_psnr=psnr(canon, initial, box),
                       canonical_revisit_psnr=psnr(final, result["frame"], box))
        assert "sam" in edited["loc_method"] and mask.any()
        assert path[-1] == origin and all(i in off for i in range(20, 29)), (origin, path, off)
        return metrics, frames


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    assert engine.stage1_mode == "ncc_no_odom" and not hasattr(engine, "odometry")
    engine.warmup()
    assert engine._trans_graph_b1 and engine._trans_graph_b2
    rows = []
    grid = Image.new("RGB", (5*384, 30+len(CASES)*284), "#161a20")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for col, label in enumerate(("Before | edit", "After | edit", "After | offscreen",
                                 "Before | revisit", "After | revisit")):
        draw.text((384*col+8, 8), label, fill="white", font=font)
    for idx, (theme, prompt) in enumerate(CASES):
        row = dict(theme=theme, edit=prompt)
        images = {}
        for arm in (("before", "after") if idx % 2 == 0 else ("after", "before")):
            row[arm], images[arm] = rollout(engine, theme, prompt, arm == "after")
            print(theme, prompt, arm, row[arm]["fps"], flush=True)
        for key in ("canon_edit_sha256", "canon_revisit_sha256", "box_px", "pin_mask_lat_rows",
                    "mask_px_png_base64", "path"):
            assert row["before"][key] == row["after"][key], key
        y = 30+284*idx
        draw.text((8, y+5), f"{theme}   /   {prompt}", fill="white", font=font)
        for col, (arm, frame) in enumerate((("before", "edit"), ("after", "edit"),
                                            ("after", "offscreen"), ("before", "revisit"),
                                            ("after", "revisit"))):
            grid.paste(Image.fromarray(images[arm][frame]), (384*col, y+28))
        rows.append(row)
    fps = {arm: 56*len(rows)/sum(r[arm]["walk_seconds"] for r in rows)
           for arm in ("before", "after")}
    overhead = 100*(fps["before"]/fps["after"]-1)
    report = dict(seed=42, stage1_mode=engine.stage1_mode, actions=[3]*28 + [4]*28, canonical_reference="Pixel-art decode of the committed canonical latent",
                  cross_arch_edit_reference="First translated frame after switching to winter_alpine", selected_shop_box_px=SHOP, cases=rows, fps=fps,
                  walk_time_overhead_percent=overhead, overhead_under_one_percent=overhead < 1,
                  all_walks_at_least_12_fps=all(r[a]["fps"] >= 12 for r in rows for a in fps))
    (OUT/"edit_visibility_final_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    grid.save(OUT/"qa_w2_edit_visibility_final.png")


if __name__ == "__main__":
    main()
