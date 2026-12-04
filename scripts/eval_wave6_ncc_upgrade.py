"""Compare fixed player-motion rules on clean pairs and seeded, closed-loop rollouts."""
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

os.environ["CUDNN_CONV_WSCAP_DBG"] = "256"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src import latent_ncc as ncc

OUT = ROOT / "outputs/wave6/ncc_upgrade_ablation.json"
THRESHOLDS = {f"core_{v:.2f}": v for v in (-0.10, -0.08, -0.05, 0.00, -0.12)}
RULES = ["old", *THRESHOLDS, "core_or_full"]


def gains(cur, prev, action, x, y, player_h=8, player_w=4, eps=0.01):
    """Score camera, old full-box/reveal, and core hypotheses at a common input pose."""
    dx, dy = ncc.ACTION_TO_DELTA.get(action, (0, 0))
    stats = {"camera_gain": 0.0, "player_gain": 0.0}
    zero = (0, 0, 0, 0)
    if not (dx or dy):
        return zero, stats, None
    cur, prev = (z.squeeze(0).float() if z.ndim == 4 else z.float() for z in (cur, prev))
    _, h, w = cur.shape
    camera, weight = ncc._camera_evidence(cur, prev, dx, dy, x, y, player_h, player_w)
    stats["camera_gain"] = camera
    x0, x1 = max(0, -dx, x), min(w, w - dx, x + player_w)
    y0, y1 = max(0, -dy, y), min(h, h - dy, y + player_h)
    core = ncc._player_gain(cur, prev, dx, dy, x0, x1, max(0, -dy, y + 2), y1)
    full = ncc._player_gain(cur, prev, dx, dy, x0, x1, y0, y1)
    stats["player_gain"] = full or 0.0
    if camera > eps:
        return (dx, dy, dx, dy), stats, core
    if y1 <= y0 or x1 <= x0:
        return zero, stats, core
    reveal = (cur[:, y0:y1, x0:x1] - prev[:, y0:y1, x0:x1]).abs().mean()
    background = (cur[:, 1:-1, 1:-1] - prev[:, 1:-1, 1:-1]).abs()
    noise = (background * weight).sum() / (weight.sum() * cur.shape[0]).clamp_min(1)
    moved = stats["player_gain"] > eps or (reveal - noise).item() > 0.44
    return ((0, 0, dx, dy) if moved else zero), stats, core


def decide(rule, baseline, stats, core, action):
    if rule == "old" or baseline[:2] != (0, 0):
        return baseline
    if core is not None:
        moved = (max(core, stats["player_gain"]) > -0.10 if rule == "core_or_full"
                 else core > THRESHOLDS[rule])
        if moved:
            return (0, 0, *ncc.ACTION_TO_DELTA[action])
    return (0, 0, 0, 0)


def legacy(cur, prev, action, x, y, player_h=8, player_w=4, eps=0.01, debug=False):
    delta, stats, _ = gains(cur, prev, action, x, y, player_h, player_w, eps)
    return (delta, stats) if debug else delta


def clean(frames, meta):
    episodes = np.flatnonzero(~meta["is_augmented"])
    assert episodes.tolist() == list(range(96)) and frames.shape[1] == 300
    rows = {rule: Counter() for rule in RULES}
    for ep in episodes:
        z = torch.from_numpy(frames[ep]).float()
        for t in range(3, 300):
            x = int(meta["x"][ep, t - 1] - meta["cam_x"][ep, t - 1]) // 4
            y = int(meta["y"][ep, t - 1] - meta["cam_y"][ep, t - 1] - 16) // 4
            action = int(meta["actions"][ep, t])
            gt = ncc.gt_delta(meta, ep, t)
            baseline, stats, core = gains(z[t], z[t - 1], action, x, y)
            diff = (z[t] - z[t - 1]).abs().mean().item()
            groups = ["all", "camera"]
            if meta["collided"][ep, t]:
                groups.append("collision")
            if gt[:2] == (0, 0) and gt[2:] != (0, 0):
                groups.append("border")
            for rule, counts in rows.items():
                pred = decide(rule, baseline, stats, core, action)
                for group in groups:
                    hit = pred[:2] == gt[:2] if group == "camera" else pred == gt
                    counts[group + "_total"] += 1
                    counts[group + "_correct"] += hit
                    counts[group + "_zero_diff_misses"] += (not hit and diff < 1e-3)
                    counts[group + "_identical_misses"] += (not hit and diff == 0)
    for counts in rows.values():
        assert counts["all_total"] == 28512
        for key in ("all", "camera", "collision", "border"):
            counts[key + "_accuracy"] = counts[key + "_correct"] / counts[key + "_total"]
    return rows


def heldout(model, vae, frames, meta, inference):
    from scripts.train_stage1_ncc_mem import evaluate

    row, _ = evaluate(model, vae, frames, meta, record_events=True, **inference)
    events = row["per_episode"][95]["events"]
    row["ep95_t40"] = next(e for e in events if e["t"] == 40)
    for ep in row["per_episode"].values():
        del ep["events"], ep["ms_per_frame"]
    del row["mean"]["ms_per_frame"]
    row["pooled"] = {k: sum(r[k] for r in row["per_episode"].values())
                     for k in ("camera_correct", "camera_total", "collision_correct", "collision_total")}
    return row


def ood_suite(ood, model, vae, episodes):
    total, rows = Counter(), {}
    for name, ep in episodes.items():
        traces = []

        def traced(*args, **kwargs):
            trace = {}
            traces.append(trace)
            return ncc.two_pass_step(*args, trace=trace, **kwargs)

        gt = ep["gt"]
        with patch.object(ood, "two_pass_step", traced):
            pred, deltas = ood.rollout(model, gt[:3].to("cuda", ood.DTYPE), ep["actions"])
        counts, errors = ood.score(ep, ood.decode_rgb(vae, pred),
                                   ood.decode_rgb(vae, gt[3:].cuda()), deltas)
        total.update(counts)
        first = [dict(**error, **traces[error["t"] - ood.TIMES.start]) for error in errors[:3]]
        rows[name] = dict(**ood.summarize(counts), first_mismatches=first,
                          action_sha256=ep["action_sha256"])
        print(name, rows[name]["rgb_psnr_db"], counts["mismatch_total"], flush=True)
    return dict(pooled=ood.summarize(total), per_trajectory=rows)


def check_gpu():
    match = subprocess.run(["pgrep", "-af", "[u]i/server.py"], capture_output=True, text=True)
    if match.returncode != 1 or match.stdout:
        raise RuntimeError(f"GPU evaluation requires an idle UI: {match.stdout}{match.stderr}")


def save(report):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT)


def promotion_checks(rule, clean_rows, closed_loop, reference):
    clean = clean_rows[rule]
    held = closed_loop[rule]["heldout"]
    event = held["ep95_t40"]
    passes = {
        "clean": (clean["camera_accuracy"] == 1 and clean["collision_accuracy"] >= 0.997
                  and clean["border_accuracy"] >= 0.965
                  and all(clean[k] > clean_rows["old"][k]
                          for k in ("collision_correct", "border_correct"))),
        "heldout": (held["mean"]["rgb_psnr_db"] >= 34.10
                    and held["pooled"] == dict(camera_correct=240, camera_total=240,
                                               collision_correct=10, collision_total=10)
                    and event["final"]["delta"] == event["gt"]),
    }
    scores = closed_loop[rule]["ood"]
    metrics = ("camera_correct", "collision_correct", "border_move_correct",
               "rgb_psnr_db", "revisit_rgb_psnr_db")
    failures = []
    for comparison, baseline in (("old", closed_loop["old"]["ood"]), ("wave5", reference)):
        for name in ["pooled", *scores["per_trajectory"]]:
            a = scores["pooled"] if name == "pooled" else scores["per_trajectory"][name]
            b = baseline["pooled"] if name == "pooled" else baseline["per_trajectory"][name]
            lower = [k for k in metrics if a[k] < b[k]]
            if a["mismatch_total"] > b["mismatch_total"]:
                lower.append("mismatch_total")
            if lower:
                failures.append(dict(reference=comparison, trajectory=name, metrics=lower))
    passes["ood"] = not failures
    return dict(passed=all(passes.values()), gates=passes, ood_regressions=failures)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    frames = np.load(ncc.DATA / "latents.npy", mmap_mode="c")
    with np.load(ncc.DATA / "meta.npz") as archive:
        meta = dict(archive)
    rows = clean(frames, meta)
    report = dict(clean_protocol="Previous GT viewport pose, episodes 0..95, t=3..299",
                  zero_diff="Mean absolute latent difference < 1e-3. Identical uses exact zero.",
                  rules={"old": "full NCC gain > eps or reveal - noise > 0.44",
                         **{k: f"core NCC gain > {v}" for k, v in THRESHOLDS.items()},
                         "core_or_full": "max(core, full) > -0.10 with valid core"},
                  clean=rows, closed_loop={})
    for k, r in rows.items():
        print(k, r["collision_correct"], r["border_correct"], r["all_zero_diff_misses"], flush=True)
    best = max(RULES, key=lambda k: rows[k]["all_correct"])
    assert best == "core_-0.08", "Clean sweep disagrees with the promoted rule"

    check_gpu()
    from scripts import eval_wave5_stage1_ood_stress as ood
    from scripts.diag_ncc_ep92 import checkpoint_sha256

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    snap = ood.pretrained_snapshot("sd2")
    report.update(checkpoint=str(ood.CKPT.relative_to(ROOT)), checkpoint_sha256=checkpoint_sha256(),
                  inference=ood.INFERENCE, rollout_seed=42, heldout_times=[3, 62], ood_times=[3, 122],
                  delta_order=list(ood.POSE), delta_unit="latent cell (4 native pixels)",
                  trace_protocol="Both passes use the same GT delta. The probe is memory-free. "
                                 "ambiguous and memory_read describe the probe decision for the final pass.")
    episodes = ood.generate()
    ood.encode_offline(episodes, snap)
    torch.cuda.empty_cache()
    vae = ood.load_vae(snap).requires_grad_(False).cuda()
    model = ood.EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(ood.CKPT))
    model.cuda().eval()
    reference = json.loads((ood.OUT / "stage1_ood_720step_metrics.json").read_text())
    assert report["checkpoint_sha256"] == reference["checkpoint_sha256"]
    for rule in ("old", best):
        override = patch.object(ncc, "estimate_deltas_from_latents", legacy) if rule == "old" else nullcontext()
        with override:
            check_gpu()
            result = report["closed_loop"][rule] = {}
            result["heldout"] = heldout(model, vae, frames, meta, ood.INFERENCE)
            print(rule, result["heldout"]["mean"], flush=True)
            check_gpu()
            result["ood"] = ood_suite(ood, model, vae, episodes)

    report["selection"] = dict(rule=best, **promotion_checks(best, rows, report["closed_loop"], reference))
    save(report)
    if not report["selection"]["passed"]:
        raise SystemExit("Promotion gates failed. See the ablation report.")


if __name__ == "__main__":
    main()
