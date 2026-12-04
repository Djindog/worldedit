"""Seed-matched comparisons of canonical and architecture-native edit pins."""
import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_wave2_edit_visibility import SHOP, PUMPKIN, FORTRESS, PROMPTS, psnr
from src.world_engine import WorldEditEngine

OUT = ROOT / "outputs/wave4"
SEED = 42
ACTIONS = [3] * 28 + [4] * 28
CASES = [(arch, PUMPKIN) for arch in ("chinese_imperial", "winter_alpine", "edo_sakura", "atlantis_coral")]
CASES += [("chinese_imperial", FORTRESS), ("original -> winter_alpine", PUMPKIN),
          ("chinese_imperial -> winter_alpine", PUMPKIN)]


def switch(engine, arch):
    return engine.set_world_architecture(PROMPTS.get(arch, arch), seed=SEED)["frame"]


def edit(engine, prompt):
    # Capture the editor's SAM result without a second localization or SDXL pass.
    run = engine.editor.edit_object
    masks = []

    def capture(**kwargs):
        result = run(**kwargs)
        mask = np.asarray(result["mask_px"])
        if mask.max() <= 1:
            mask = mask.astype(np.uint8) * 255
        masks.append(mask > 127)
        return result

    with patch.object(engine.editor, "edit_object", capture):
        edited = engine.edit_object(prompt, seed=SEED, override_box_px=SHOP)
    assert "sam" in edited["loc_method"] and masks[0].any()
    return edited, masks[0]


def border_mae(before, after, box, foreground):
    x0, y0, x1, y1 = box
    region = np.s_[y0:y1, x0:x1]
    wall = ~foreground[region]
    assert wall.any(), "No background pixels inside SAM box"
    delta = after[region].astype(np.float32) - before[region]
    return float(np.abs(delta[wall]).mean())


def walk(engine):
    origin = engine.memory.cam_x, engine.memory.cam_y
    path, offscreen, visible_cells = [], [], []
    elapsed = 0.
    for t, action in enumerate(ACTIONS, 1):
        start = perf_counter()
        result = engine.step(action)
        elapsed += perf_counter() - start
        path.append(result["cam_pos"])
        _, mask = engine.memory.query_display_pinned(engine.active_arch, mask_player=False)
        cells = int(mask.count_nonzero().item())
        visible_cells.append(cells)
        if not cells:
            offscreen.append(t)
        if t == 28:
            midpoint = result["frame"]
    return (dict(origin=origin, path=path, returned_to_origin=path[-1] == origin, offscreen_steps=offscreen,
                 offscreen_20_to_28=set(range(20, 29)).issubset(offscreen), visible_cells=visible_cells,
                 walk_fps=len(path)/elapsed, pinned_cells_revisit=cells), midpoint, result["frame"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    engine = WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    engine.warmup()
    baseline = {}
    rows = []
    grid = Image.new("RGB", (384*5, 30+284*6), "#161a20")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for col, label in enumerate(("Before Arch", "Wave3 Canon-Pin Edit", "Wave4 Arch-Aware Edit",
                                 "Offscreen t=28", "Wave4 Revisit t=56")):
        draw.text((384*col+8, 6), label, fill="white", font=font)
    row_y = 30
    for route, prompt in CASES:
        arches = route.split(" -> ")
        source, target = arches[0], arches[-1]
        key = target, prompt
        if key not in baseline:
            engine.reset(seed=SEED)
            before = switch(engine, target)
            engine.reset(seed=SEED)
            edit(engine, prompt)  # Original mode commits through write_edit, as in Wave 3.
            assert engine.memory.pinned.any() and not engine.memory.arch_edit_canvas
            # Wave 3 feathered against the canonical canvas outside the core mask.
            with patch.object(engine, "_visible_edit_pins", engine.memory.query_pinned):
                baseline[key] = before, switch(engine, target)
        before, canon_pin = baseline[key]
        engine.reset(seed=SEED)
        if source != "original":
            switch(engine, source)
        edited, mask = edit(engine, prompt)
        initial = switch(engine, target) if len(arches) == 2 else edited["frame"]
        box = tuple(map(int, edited["box_px"]))
        metrics, midpoint, revisit = walk(engine)
        # Score both arms on exactly the same non-foreground pixels for this case.
        metrics.update(route=route, edit=prompt, box_px=box, localization=edited["loc_method"],
                       wave3_border_harmony_mae=border_mae(before, canon_pin, box, mask),
                       border_harmony_mae=border_mae(before, initial, box, mask),
                       revisit_psnr=psnr(initial, revisit, box))
        rows.append(metrics)
        print(route, prompt, {k: round(metrics[k], 2) for k in
              ("wave3_border_harmony_mae", "border_harmony_mae", "revisit_psnr", "walk_fps")}, flush=True)
        if source != "original":
            draw.text((8, row_y+4), f"{route}  /  {prompt}", fill="white", font=font)
            for col, frame in enumerate((before, canon_pin, initial, midpoint, revisit)):
                grid.paste(Image.fromarray(frame), (col*384, row_y+28))
            row_y += 284

    report = dict(seed=SEED, actions=ACTIONS, shop=SHOP, stage1_mode=engine.stage1_mode,
                  border_region="Both arms use the Wave 4 edit box minus its SAM foreground, at the target pose.",
                  cases=rows)
    (OUT / "arch_edit_harmony_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    grid.save(OUT / "qa_w4_arch_edit_harmony.png")
    # Preserve every measured case and the QA sheet even when a requirement fails.
    for row in rows:
        assert row["returned_to_origin"] and row["pinned_cells_revisit"] > 0, row["route"]
    failures = [(row["route"], row["edit"], row["offscreen_steps"]) for row in rows
                if not row["offscreen_20_to_28"]]
    assert not failures, f"Pins visible during required offscreen interval: {failures}"


if __name__ == "__main__":
    main()
