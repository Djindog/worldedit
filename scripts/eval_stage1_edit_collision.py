"""Compare the pilot overlay and M26 on identical in-engine edits and action tapes."""
import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.experiment_stage1_edit_collision import BASE_SHA, CKPT, OUT, sha256
from scripts.eval_wave6_ncc_upgrade import check_gpu
from src.world_engine import WorldEditEngine

CASES = (("car", "red car", (156, 28, 228, 64), 1, 42),
         ("crate", "a wooden shipping crate", (169, 176, 215, 216), 2, 11))
BACK = {1: 2, 2: 1}
DIRECT = (0, 4, 7, 10, 12, 15)
BYPASS = (0, 2, 9, 15, 19, 26)


def position(engine):
    m = engine.memory
    return [m.cam_x + m.player_vx, m.cam_y + m.player_vy]


# Fixed evaluation action tapes that reach the far side on the offline reference.
DETOURS = {
    "car": [1]*6 + [4]*7 + [1]*10 + [3]*7,
    "crate": [3]*36 + [2]*16 + [4]*32 + [1]*2 + [4]*4,
    "bench": [1]*8 + [3]*32 + [1]*16 + [4]*24 + [2]*7 + [4]*8,
}


def route(engine, action, bypass, initial, tiles, detour=None):
    actions = ([action]*2+[3]*7+[action]*10+[4]*7 if bypass
               else [action]*12+[BACK[action]]*3)
    if detour is not None:
        actions = detour
    poses = [position(engine)]
    panels = [initial]
    for i, a in enumerate(actions, 1):
        frame = engine.step(a)["frame"]
        poses.append(position(engine))
        if i in tiles:
            panels.append(frame)
    dxdy = [[x-poses[0][0], y-poses[0][1]] for x, y in poses]
    return dict(actions=actions, relative_xy=dxdy), panels


def sheet(rows, file, out):
    width, height = 192, 128
    canvas = Image.new("RGB", (6*width, (height+28)*len(rows)), "#141b20")
    draw = ImageDraw.Draw(canvas)
    for r, (label, ts, poses, frames) in enumerate(rows):
        for col, (t, fr) in enumerate(zip(ts, frames)):
            x, y = col*width, r*(height+28)
            draw.text((x+3, y+1), f"{label}  t{t}", fill="white")
            draw.text((x+3, y+13), f"delta {poses[t]}", fill="lightblue")
            canvas.paste(Image.fromarray(fr).resize((width, height), Image.Resampling.NEAREST), (x,y+28))
    canvas.save(out/file)


def fixtures(engine, specs, out):
    cases = {}
    for name, prompt, box, _, seed in specs:
        engine.reset(seed=seed)
        base = engine.hist[0].clone()
        res = engine.edit_object(prompt, seed=seed, override_box_px=box, edit_mode="region")
        _, mask = engine.memory.query_pinned(mask_player=False)
        cases[name] = (base, engine.hist[0].clone(), mask.clone())
        Image.fromarray(res["frame"]).save(out/f"edit_{name}.png")
    return cases


def paired_reset(engine, case, seed, edited):
    # Supply the same self-generated past and the same real region edit to both models.
    engine.reset(seed=seed)
    base, z, mask = case
    engine.memory.reset()
    engine.memory.write_observation(base, ema_alpha=0.0)
    engine.hist = [base, base, base]
    if edited:
        engine.memory.write_edit(z, mask, prompt="matched edit", target_desc="prop")
        engine.hist[0] = z
    return engine._decode_active(engine.hist[0])


def regression(engine, name, out):
    results = {}
    for label, actions in (("north", [1]*35+[2]*35), ("roof", [1]*16+[3]*16+[2]*10)):
        frame = engine.reset(seed=42)["frame"]
        if label == "north":
            Image.fromarray(frame).save(out/f"start_{name}.png")
        poses = [engine.step(a)["cam_pos"] for a in actions]
        results[label] = dict(min_cam_y=min(p[1] for p in poses), final=poses[-1],
                              passed=(min(p[1] for p in poses) <= 347 and poses[-1][1] >= 368
                                      if label == "north" else poses[-1][1] <= 355))
    return results


def evaluate(motion=False):
    out = OUT/"motion" if motion else OUT
    specs = list(CASES)
    if motion:
        specs.append(("bench", "a wooden park bench", (154, 10, 230, 44), 1, 123))
    assert sha256(CKPT) == BASE_SHA
    engine = WorldEditEngine(compile_fast_path=True)
    engine.warmup()
    cases = fixtures(engine, specs, out)
    panels = {name: [] for name, *_ in specs}
    bypass_panels = {name: [] for name, *_ in specs}
    results = {}
    for model in ("m26", "pilot"):
        if model == "pilot":
            overlay = torch.load(out/"candidate_overlay.pt", map_location="cpu", weights_only=True)
            assert overlay["base_sha256"] == BASE_SHA
            params = dict(engine.world_model.named_parameters())
            with torch.no_grad():
                for key, value in overlay["parameters"].items():
                    params[key].copy_(value)
        results[model] = dict(regression=regression(engine, model, out), traces={})
        for name, _, _, a, seed in specs:
            for edited in (False, True):
                for bypass in (False, True):
                    first = paired_reset(engine, cases[name], seed, edited)
                    ts = BYPASS if bypass else DIRECT
                    detour = DETOURS[name] if motion and bypass else None
                    if detour:
                        ts = tuple(i*len(detour)//5 for i in range(6))
                    row, frames = route(engine, a, bypass, first, ts, detour)
                    label = "edit" if edited else "empty"
                    results[model]["traces"][f"{name}_{label}_{'bypass' if bypass else 'direct'}"] = row
                    dest = bypass_panels if bypass else panels
                    dest[name].append((f"{model}/{label}", ts, row["relative_xy"], frames))
            sheet(panels[name], f"{name}_direct.png", out)
            sheet(bypass_panels[name], f"{name}_bypass.png", out)
        print(model, results[model]["regression"], flush=True)
        (out/"runtime.json").write_text(json.dumps(results, indent=2))
    # Independent candidate-generated reset and edit through the normal entry points.
    _, prompt, box, action, seed = CASES[0]
    engine.reset(seed=seed)
    edited = engine.edit_object(prompt, seed=seed, override_box_px=box, edit_mode="region")
    data, frames = route(engine, action, False, edited["frame"], DIRECT)
    sheet([("pilot/new edit", DIRECT, data["relative_xy"], frames)], "candidate_fresh_edit.png", out)
    results["pilot"]["fresh_car"] = data
    (out/"runtime.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    check_gpu()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", action="store_true")
    evaluate(parser.parse_args().motion)
