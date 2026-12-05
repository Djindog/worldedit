"""Score Wave 8 checkpoints on the Paper Town loop. Use --check-cpu for a model-free preflight."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_strategy_c_town_center as town
from src.paths import pretrained_snapshot, strategy_c_decoder_path
from src.pixel_art_metrics import EVAL_TS, compute_frame_metrics, score_rollout_vs_original
from src.tuxemon_sim import PaperTownSimulator
from src.unseen_benchmarks import UNSEEN_W8, load_legacy_unseen


SEEN = town.SEEN
UNSEEN = load_legacy_unseen()
CLIP_ID = "CIDAS/clipseg-rd64-refined"
CLIP_REV = "999e0328d9e10b484360c477313983f9afdd7050"
NON_GREEN = {
    "unseen_winter_alpine", "unseen_egypt_pyramid", "unseen_atlantis_coral", "unseen_comp_medieval_lava",
    "unseen_comp_underwater_roman", "unseen_comp_steampunk_crystal", "unseen_comp_desert_pagoda",
    "w8_gingerbread_frost", "w8_celestial_starlight", "w8_origami_paper_zen",
}
SEEN_CFG, UNSEEN_CFG = 1., 1.8
QA_TS = [0, 16, 28, 44, town.REVISIT]
DIFF_TS = [0, 28, 44, town.REVISIT]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpts", nargs="+", metavar="LABEL=PATH", help="Ordered baseline through final checkpoint")
    parser.add_argument("--decoder-path", type=Path, default=strategy_c_decoder_path())
    parser.add_argument("--seen-maps-dir", type=Path, default=town.DATA / "maps_24_crisp_w8")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/wave8")
    parser.add_argument("--json-name", default="eval_wave8_generalization_metrics.json")
    parser.add_argument("--tag", default="_w8")
    parser.add_argument("--walk-steps", type=int, default=2, help="Walk denoising steps for held-out prompts")
    parser.add_argument("--also-3step", action="store_true", help="Include the legacy nine-prompt three-step suite")
    parser.add_argument("--check-cpu", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Checkpoint evaluation device (default CPU)")
    args = parser.parse_args(argv)
    if args.walk_steps < 1:
        parser.error("--walk-steps must be positive")
    if not args.ckpts and not args.check_cpu:
        parser.error("--ckpts is required for checkpoint evaluation")
    checkpoints = {}
    for spec in args.ckpts or ():
        label, sep, path = spec.partition("=")
        if not sep or not label.strip() or not path.strip() or label in checkpoints:
            parser.error(f"Expected a unique label and path in {spec!r}")
        checkpoints[label] = Path(path)
    args.ckpts = checkpoints
    return args


def prompt_suites(maps_dir):
    def themes(directory):
        return json.loads((directory / "themes_meta.json").read_text())["themes"]

    def normalize(prompt):
        return " ".join(prompt.casefold().split())

    manifest = themes(maps_dir)
    seen = {k: manifest[k]["variants"]["detailed"] for k in SEEN}
    suites = dict(seen=seen, unseen=UNSEEN, unseen_w8=UNSEEN_W8)
    keys = [k for suite in suites.values() for k in suite]
    captions = [normalize(p) for suite in suites.values() for p in suite.values()]
    if (list(map(len, suites.values())) != [8, 9, 6] or len(set(keys)) != 23 or len(set(captions)) != 23
            or not NON_GREEN <= UNSEEN.keys() | UNSEEN_W8.keys()):
        raise ValueError("Unexpected or overlapping benchmark suites")

    training = {p for m in (manifest, themes(town.MAPS)) for theme in m.values() for p in theme["variants"].values()}
    for pattern in ("open_vocab_pairs_shard*.npz", "open_vocab_fullmaps_*.npz"):
        for archive in sorted(town.DATA.glob(pattern)):
            with np.load(archive, allow_pickle=False) as data:
                training.update(data["prompts"].ravel().tolist())
    held_out = {normalize(p) for p in (*UNSEEN.values(), *UNSEEN_W8.values())}
    overlap = held_out.intersection(map(normalize, training))
    if overlap:
        raise ValueError(f"Held-out captions found in training: {sorted(overlap)}")
    return suites


def green_leak_fraction(frame):
    h, s, v = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    return float(np.mean((h >= 34) & (h <= 84) & (s >= 35) & (v >= 35)))


def check_cpu(suites, states, cameras, moves):
    parsed = parse_args(["--ckpts", "baseline=a.pt", "final=b.pt", "--also-3step"])
    assert parsed.ckpts == {"baseline": Path("a.pt"), "final": Path("b.pt")} and parsed.also_3step
    assert parsed.walk_steps == 2 and parsed.device == "cpu"
    assert moves == [4] * 16 + [1] * 12 + [3] * 16 + [2] * 12 + [4] * 4
    assert len(states) == len(cameras) == 61 and cameras[0] == cameras[town.REVISIT]
    assert [len(s) for s in suites.values()] == [8, 9, 6]
    hsv = np.array([[(33, 255, 255), (34, 255, 255), (84, 255, 255), (85, 255, 255),
                     (60, 0, 200), (60, 255, 20)]], np.uint8)
    assert green_leak_fraction(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)) == 2 / 6
    y, x = np.indices((32, 48))
    palette = np.array([[35, 46, 73], [207, 192, 137]], np.uint8)
    crisp = palette[(x // 4 + y // 4) % 2].repeat(2, 0).repeat(2, 1)
    original = compute_frame_metrics(crisp)
    clip = np.broadcast_to(crisp, (60, *crisp.shape))
    control = pixel_metrics(clip, original)
    assert all(control[k] == 100. for k in control if k.endswith("_pct"))
    blurred = cv2.GaussianBlur(crisp, (5, 5), 1.4)
    degraded = score_rollout_vs_original(np.stack([crisp, blurred]), original, eval_ts=(0, 1))
    assert degraded["metrics_by_t"][1]["edge_width_px"] > original["edge_width_px"] * 2
    assert degraded["m5_walk_retention_pct"] < 100.
    summary = summarize([control, dict(control, green_leak_frac=.25)])
    assert summary["prompt_count"] == 2 and summary["green_leak_prompt_count"] == 1
    assert summary["green_leak_frac"] == .25 and summary["lap_var_t16"] == original["lap_var"]
    print(f"CPU preflight passed. Seen 8, Unseen 9, Wave 8 held-out 6; no training caption matches. "
          f"60 moves, revisit t={town.REVISIT}. Green mask and five-axis Original=100% control passed.")


def load_alignment():
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    opts = dict(revision=CLIP_REV, local_files_only=True)
    processor = CLIPSegProcessor.from_pretrained(CLIP_ID, use_fast=False, **opts)
    backbone = CLIPSegForImageSegmentation.from_pretrained(CLIP_ID, **opts).clip.eval().requires_grad_(False)
    return backbone, processor


def held_out_metrics(frames, key, prompt, alignment):
    backbone, processor = alignment
    samples = frames[list(EVAL_TS)]
    inputs = processor(text=[prompt], images=list(samples), return_tensors="pt", padding=True, truncation=True)
    output = backbone(**inputs)
    cosines = (output.image_embeds @ output.text_embeds.T)[:, 0].tolist()
    metrics = {f"clip_cos_t{t}": v for t, v in zip(EVAL_TS, cosines)}
    metrics["clip_cos_walk"] = float(np.mean(cosines[1:]))
    if key in NON_GREEN:
        leaks = [green_leak_fraction(frame) for frame in samples]
        metrics.update({f"green_leak_frac_t{t}": v for t, v in zip(EVAL_TS, leaks)})
        metrics["green_leak_frac"] = float(np.mean(leaks))
    return metrics


def summarize(rows):
    """Average each scalar over its applicable prompts (green leakage uses only designated biomes)."""
    columns = {}
    for row in rows:
        for k, v in row.items():
            if isinstance(v, (float, int)):
                columns.setdefault(k, []).append(v)
    means = {k: float(np.mean(values)) for k, values in columns.items()}
    means["prompt_count"] = len(columns["overall_pixel_art_pct"])
    means["green_leak_prompt_count"] = len(columns.get("green_leak_frac", []))
    return means


def pixel_metrics(frames, original):
    score = score_rollout_vs_original(frames, original)
    raw = score.pop("mean_metrics")
    retention = score.pop("walk_retention")
    raw["raw_walk_retention_pct"] = retention.pop("m5_walk_retention_pct")
    by_t = score["metrics_by_t"]
    return dict(**score, **raw, **retention, lap_var_t0=by_t[0]["lap_var"], lap_var_t16=by_t[16]["lap_var"])


def save_grids(args, qa, canonical):
    baseline, final = next(iter(args.ckpts)), next(reversed(args.ckpts))

    def save(stem, rows, titles):
        town.grid(args.out_dir / f"{stem}{args.tag}.png", rows, titles)

    save("eval_seen_8themes", qa["seen"], ["Canonical t=0", "GT t=0", *[f"{final} t={t}" for t in EVAL_TS]])
    save("eval_unseen_comp", [("Canonical", canonical[QA_TS]), *qa["unseen"]], [f"t={t}" for t in QA_TS])
    for stem, suite in (("eval_unseen_diff", UNSEEN), ("eval_truly_unseen", UNSEEN_W8)):
        rows = [(k, [image for pair in zip(qa[baseline, k], qa[final, k]) for image in pair]) for k in suite]
        save(stem, rows, [f"{label} t={t}" for t in DIFF_TS for label in (baseline, final)])
    save("eval_4dir_player", qa["player"], ["Right t=6", "Up t=22", "Left t=34", "Down t=50"])


def evaluate(args, suites, sim, states, cameras, moves):
    import torch
    from diffusers import AutoencoderKL
    from src.pixel_translator import OpenVocabPixelTranslator

    for path in [*args.ckpts.values(), args.decoder_path]:
        if not path.is_file():
            raise FileNotFoundError(path)
    canonical = np.stack([sim.render(s) for s in states[:60]])
    original = compute_frame_metrics(canonical[0])
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    snapshot = pretrained_snapshot("sd2")
    prompts = {k: p for suite in suites.values() for k, p in suite.items()}
    text = town.encode_prompts(snapshot, {"": "", **prompts}, device)
    alignment = load_alignment()  # Frozen, CPU-staged, once for every checkpoint and suite.
    vae = AutoencoderKL.from_pretrained(snapshot, subfolder="vae", torch_dtype=dtype)
    weights = torch.load(args.decoder_path, map_location="cpu", weights_only=True)
    for name in ("decoder", "post_quant_conv"):
        getattr(vae, name).load_state_dict(weights[name])
    del weights
    vae.requires_grad_(False).eval().to(device)
    assert np.isclose(vae.config.scaling_factor, town.SCALE)

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    with autocast():
        rgb = torch.from_numpy(canonical).permute(0, 3, 1, 2).to(device, dtype) / 127.5 - 1
        canon = torch.cat([vae.encode(x).latent_dist.mode() * town.SCALE for x in rgb.split(4)])
        del rgb

    schedule = [(suite, suite, 2 if suite == "seen" else args.walk_steps) for suite in suites]
    if args.also_3step and args.walk_steps != 3:
        schedule.append(("unseen_3step", "unseen", 3))

    report = dict(seed=town.SEED, device=str(device), dtype=str(dtype), decoder_path=str(args.decoder_path),
                  seen_maps_dir=str(args.seen_maps_dir), clip_model=CLIP_ID, clip_revision=CLIP_REV,
                  switch_steps=4, seen_walk_steps=2, seen_cfg=SEEN_CFG, unseen_switch_cfg=UNSEEN_CFG,
                  unseen_walk_cfg=UNSEEN_CFG, unseen_walk_steps=args.walk_steps, also_3step=args.also_3step,
                  suites=suites, non_green_prompts=sorted(NON_GREEN), exact_training_prompt_matches=[],
                  trajectory=dict(map="spyder_paper_town.tmx", actions=moves, cameras=cameras,
                                  poses=[vars(s) for s in states], frame_count=len(canon),
                                  eval_ts=EVAL_TS, t_revisit=town.REVISIT),
                  orig_t0_metrics=original,
                  scoring="Reference is canonical t=0. M2 averages Laplacian variance, Sobel p95 and inverse "
                          "edge width. M3 averages bimodal concentration and inverse tile colors. Each "
                          "component caps at 100%. Overall averages the five axes with equal weight.",
                  checkpoints={})
    baseline, final = next(iter(args.ckpts)), next(reversed(args.ckpts))
    qa = dict(seen=[], unseen=[], player=[("Canonical", town.player_crops(canonical, sim, states, cameras))])
    model = OpenVocabPixelTranslator(snapshot, load_pretrained=False).to(dtype=dtype).eval().requires_grad_(False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for label, path in args.ckpts.items():
        metadata = model.load_checkpoint(path)
        model.to(device)
        result = dict(path=str(path), metadata=metadata, summary={})
        report["checkpoints"][label] = result

        def rollout(key, latents, cfg, steps):
            with autocast():
                return town.rollout(model, vae, latents, moves, text[key], text[""], cfg, cfg, steps)

        for cfg, steps in sorted({(SEEN_CFG if suite == "seen" else UNSEEN_CFG, n) for _, suite, n in schedule}):
            rollout("original", canon[:2], cfg, steps)
        for run_name, suite, steps in schedule:
            seen = suite == "seen"
            rows = {}
            for key, prompt in suites[suite].items():
                frames, row = rollout(key, canon, SEEN_CFG if seen else UNSEEN_CFG, steps)
                row.update(pixel_metrics(frames, original))
                row.update(town.consistency(frames, cameras, sim.scale))
                if seen:
                    ground = np.load(args.seen_maps_dir / f"{key}_ground.npy", mmap_mode="r")
                    above = sim.above_rgba if key == "original" else np.zeros_like(sim.above_rgba)
                    gt = [sim.render(s, ground, above) for s in states[:len(frames)]]
                    row["gt_psnr_db"] = town.psnr(np.mean([town.mse(f, target) for f, target in zip(frames, gt)]))
                    if baseline != final and label == final:
                        qa["seen"].append((key, [canonical[0], gt[0], *frames[list(EVAL_TS)]]))
                    del gt
                else:
                    row.update(held_out_metrics(frames, key, prompt, alignment))
                    if baseline != final and label in (baseline, final) and run_name == suite:
                        qa[label, key] = frames[DIFF_TS]
                        if label == final and suite == "unseen":
                            qa["unseen"].append((key, frames[QA_TS]))
                            if len(qa["player"]) < 5:
                                qa["player"].append((key, town.player_crops(frames, sim, states, cameras)))
                rows[key] = row
                print(f"{label} {run_name} {key}  pixel art {row['overall_pixel_art_pct']:.2f}%", flush=True)
            result[run_name] = rows
            summary_key = "seen_7_non_original" if seen else run_name
            result["summary"][summary_key] = summarize(row for key, row in rows.items() if key != "original")
        if args.also_3step and args.walk_steps == 3:
            result["unseen_3step"] = result["unseen"]
            result["summary"]["unseen_3step"] = result["summary"]["unseen"]
    destination = args.out_dir / args.json_name
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if baseline != final:
        save_grids(args, qa, canonical)
    print(destination)


def main():
    args = parse_args()
    suites = prompt_suites(args.seen_maps_dir)
    sim = PaperTownSimulator(map_stack=["spyder_paper_town.tmx"])
    states, cameras, moves = town.trajectory(sim)
    if args.check_cpu:
        check_cpu(suites, states, cameras, moves)
        return
    import torch
    with torch.inference_mode():
        evaluate(args, suites, sim, states, cameras, moves)


if __name__ == "__main__":
    main()
