"""End-to-end check of the cozy gallery with the real engine.

1) reset + walk outside (journey snapshots), 2) enter (force: the scripted walk does not navigate to the 'M' door; the
door rule itself is checked separately), 3) walk inside with the gallery world model (two_pass_step NCC tracking):
display wall -> around -> top wall -> exit rug, pressing F at frames, 4) Knob 1 / Knob 2 / edit must be refused inside,
5) leaving restores the outside frame exactly.
The scripted actions are replayed in the training simulator with the same pictures ONLY to score the run
(pose error of the NCC-tracked pose, RGB PSNR vs simulator) — never used by the engine.
python scripts/eval_gallery_world.py --out outputs/gallery_world/e2e
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from src.gallery_sim import GallerySimulator, ENTRANCE
from src.gallery_bounds import player_cell
from src.gallery_world import frame_pin_rgb
from src.world_engine import WorldEditEngine

U, D, L, R = 1, 2, 3, 4


def tour_plan(sim):
    """Shortest walk (BFS over simulator moves) that stands under every frame (display wall centre -> left ->
    around -> top wall left->right -> display wall right -> exit), pressing F at each, then leaves by the rug."""
    from collections import deque
    from src.gallery_sim import FRAMES, FRAME_W, PAD_Y, T as TILE

    def bfs(st, goal):
        key = lambda s: (s.x, s.y)                                              # noqa: E731
        prev, q = {key(st): None}, deque([st])
        while q:
            cur = q.popleft()
            if goal(cur.x, cur.y):
                acts = []
                k = key(cur)
                while prev[k] is not None:
                    k, a = prev[k]
                    acts.append(a)
                return cur, acts[::-1]
            for a in (U, D, L, R):
                nxt = sim.step(cur, a)
                if key(nxt) not in prev:
                    prev[key(nxt)] = (key(cur), a)
                    q.append(nxt)
        raise RuntimeError("unreachable")

    order = [10, 9, 8] + list(range(8)) + [11, 12]
    st, plan = sim.entrance_state(), []
    for i in order:
        fx, _ = FRAMES[i]
        ylo, yhi = ((5 * TILE + PAD_Y, 6 * TILE + PAD_Y) if i < 8 else (15 * TILE + PAD_Y, 16 * TILE + PAD_Y))
        st, acts = bfs(st, lambda x, y: abs(x + 8 - (fx + FRAME_W // 2)) <= 4 and ylo <= y <= yhi)
        plan += acts + ["F"]
    st, acts = bfs(st, lambda x, y: sim.at_exit(x, y))
    return plan + acts + [D] * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/gallery_world/e2e")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    eng = WorldEditEngine(compile_fast_path=False)
    eng.reset(seed=a.seed)
    frames, tags = [], []
    for act in [R] * 18 + [D] * 10 + [L] * 14 + [U] * 8:                       # outside walk -> journey
        o = eng.step(act, allow_entry=False)
        frames.append(o["frame"]); tags.append("town")
        if o.get("inside_gallery"):
            print("entered via door rule while walking outside")
            break
    before = eng.current_display_rgb.copy()
    print("journey snapshots", len(eng.journey.items))
    o = eng.gallery.enter()
    frames.append(o["frame"]); tags.append("enter")
    report = dict(journey_snapshots=len(eng.journey.items), looks=[], blocked={})

    sim = GallerySimulator()                                                    # scoring only
    ground = sim.with_art([np.asarray(Image.fromarray(frame_pin_rgb(ex["rgb"])).resize((40, 24), Image.NEAREST))
                           for ex in eng.gallery.exhibits])
    st = sim.entrance_state()
    plan = tour_plan(sim)                                                       # visit every frame, then the exit
    print("plan", len(plan), "actions,", plan.count("F"), "looks")
    def tracked_position():
        x, y = player_cell(eng.gallery.memory)
        ox, oy = eng.gallery.start_cell
        return ENTRANCE[0]+4*(x-ox), ENTRANCE[1]+4*(y-oy)

    pose_err, psnr = [], []
    for act in plan:
        if act == "F":
            art = eng.gallery.look()
            x, y = tracked_position()
            report["looks"].append(dict(pose=[x, y], sim_pose=[st.x, st.y], slot=None if art is None else art["slot"],
                                        title=None if art is None else art["title"]))
            print("F", report["looks"][-1])
            continue
        o = eng.step(act)
        st = sim.step(st, act)
        frames.append(o["frame"]); tags.append("gallery" if o.get("inside_gallery") else "town")
        if o.get("gallery_event") == "exit":
            print("left the gallery at sim pose", st.x, st.y)
            break
        x, y = tracked_position()
        pose_err.append(abs(x - st.x) + abs(y - st.y))
        gt = sim.render(st, ground_override=ground)
        mse = np.square(o["frame"].astype(np.float32) - gt.astype(np.float32)).mean()
        psnr.append(10 * math.log10(255 ** 2 / max(mse, 1e-6)))
        if len(pose_err) == 40:                                                # Knob guards inside
            for name, fn in (("arch", lambda: eng.set_world_architecture("medieval fantasy castle kingdom")),
                             ("style", lambda: eng.set_global_style("watercolor painting")),
                             ("edit", lambda: eng.edit_object("pumpkin", 42, (10, 10, 60, 60)))):
                try:
                    fn(); report["blocked"][name] = "NOT BLOCKED"
                except ValueError as exc:
                    report["blocked"][name] = str(exc)
    left = not eng.gallery.inside
    if not left:                                                               # still inside: walk down to the rug
        for _ in range(20):
            o = eng.step(D); frames.append(o["frame"]); tags.append("gallery" if o.get("inside_gallery") else "town")
            if o.get("gallery_event") == "exit":
                left = True
                break
    report.update(left=left, restored_exact=bool(left and np.array_equal(eng.current_display_rgb, before)),
                  pose_err_native_mean=float(np.mean(pose_err)), pose_err_final=float(pose_err[-1]) if pose_err else None,
                  pose_exact_frac=float(np.mean(np.array(pose_err) == 0)), psnr_vs_sim_mean=float(np.mean(psnr)))
    o = eng.step(D)                                                            # outside keeps walking from there
    frames.append(o["frame"]); tags.append("town")
    print(json.dumps({k: v for k, v in report.items() if k != "looks"}, ensure_ascii=False, indent=1))
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), ensure_ascii=False, indent=1)
    h, w = 256, 384
    norm = [np.asarray(Image.fromarray(f).resize((w, h), Image.NEAREST)) for f in frames]
    imageio.mimsave(os.path.join(a.out, "walk.mp4"), norm, fps=10, macro_block_size=1)
    pick = np.linspace(0, len(norm) - 1, 16).round().astype(int)
    sheet = Image.new("RGB", (4 * w, 4 * (h + 14)), (20, 20, 20)); d = ImageDraw.Draw(sheet)
    for n, k in enumerate(pick):
        x, y = (n % 4) * w, (n // 4) * (h + 14)
        sheet.paste(Image.fromarray(norm[k]), (x, y + 14)); d.text((x + 3, y + 1), f"#{k} {tags[k]}", fill=(255, 255, 0))
    sheet.save(os.path.join(a.out, "sheet.jpg"), quality=90)


if __name__ == "__main__":
    main()
