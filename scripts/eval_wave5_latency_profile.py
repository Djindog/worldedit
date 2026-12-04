"""Profile the warm Strategy C display path and gate changes against decoded RGB."""
import argparse
import base64
from contextlib import ExitStack
from inspect import signature
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import latent_ncc, world_engine
from ui.server import encode_frame_b64

REPORT = ROOT / "outputs/wave5/latency_profile_w5.json"
THEMES = {
    "original": "original",
    "edo_sakura": "edo_sakura",
    "winter_alpine": "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden "
                     "pine roofs, warm glowing lantern windows, and icy cobblestone paths, "
                     "16-bit SNES RPG top-down pixel art",
}
ACTIONS = ([4] * 8 + [1] * 6 + [3] * 8 + [2] * 6 + [0]) * 2
STEPS = 50
SEED = 42


def profile_components(engine):
    # CUDA event intervals on the inference stream include host submission gaps.
    # A separate uninstrumented replay supplies total wall latency and throughput.
    specs = [
        (world_engine, "two_pass_step", None),
        (latent_ncc, "estimate_deltas_from_latents", ("ncc_1", "ncc_2")),
        (engine.memory, "write_observation", ("mem_write",)),
        (engine, "_translate", ("stage2_translate",)),
        (engine, "_decode_active", ("vae_decode",)),
    ]
    labels = ("stage1_probe", "stage1_final", "ncc_1", "ncc_2", "mem_write",
              "stage2_translate", "vae_decode")
    events = {k: [torch.cuda.Event(enable_timing=True) for _ in range(2)] for k in labels}
    for pair in events.values():
        for event in pair:
            event.record()
    totals = dict.fromkeys(labels, 0.)
    called = set()

    def timed(label, fn, *args, **kwargs):
        if label in called:
            raise ValueError(f"Unexpected repeated {label} in one step")
        called.add(label)
        start, end = events[label]
        start.record()
        result = fn(*args, **kwargs)
        end.record()
        return result

    def wrap(fn, names):
        def measure(*args, **kwargs):
            label = names[0] if names[0] not in called else names[-1]
            return timed(label, fn, *args, **kwargs)
        return measure

    two_pass = world_engine.two_pass_step

    def measure_passes(memory, previous, action, sample, *args, **kwargs):
        return two_pass(memory, previous, action, wrap(sample, labels[:2]), *args, **kwargs)

    with ExitStack() as stack:
        for obj, name, names in specs:
            wrapper = wrap(getattr(obj, name), names) if names else measure_passes
            stack.enter_context(patch.object(obj, name, wrapper))
        for action in ACTIONS[:STEPS]:
            called.clear()
            engine.step(action)
            events["vae_decode"][1].synchronize()
            for label in called:
                start, end = events[label]
                totals[label] += start.elapsed_time(end)
    return {k: v / STEPS for k, v in totals.items()}


def sync_cost(engine):
    """Isolated wall cost of a device barrier immediately before and after decode."""
    samples = []
    decode = engine._decode_active

    def measure(z):
        t0 = perf_counter()
        torch.cuda.synchronize()
        before = perf_counter() - t0
        result = decode(z)
        t0 = perf_counter()
        torch.cuda.synchronize()
        samples.append((before, perf_counter() - t0))
        return result

    with patch.object(engine, "_decode_active", measure):
        for action in ACTIONS[:10]:
            engine.step(action)
    before, after = np.mean(samples, axis=0) * 1000
    return dict(before_decode_ms=before, after_decode_ms=after)


def jpeg_report(frames, ui_quality):
    samples = {q: [] for q in (90, 94, ui_quality)}
    for quality in samples:
        encode_frame_b64(frames[0], quality)
    for i, frame in enumerate(frames):
        for q in (samples if i % 2 else reversed(samples)):
            start = perf_counter()
            url = encode_frame_b64(frame, q)
            ms = (perf_counter() - start) * 1000
            raw = base64.b64decode(url.split(",", 1)[1])
            decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            samples[q].append((ms, len(raw), cv2.PSNR(frame, rgb)))
    result = {}
    for q, rows in samples.items():
        ms, size, psnr = np.mean(rows, axis=0)
        result[q] = dict(encode_ms=ms, bytes=size, jpeg_psnr_db=psnr,
                         min_jpeg_psnr_db=min(row[2] for row in rows))
    return result


def compare(current, path):
    results = {}
    with np.load(path, allow_pickle=False) as baseline:
        for key in ("original", "winter_alpine"):
            old, new = baseline[key], current[key]
            if old.shape != new.shape or old.dtype != new.dtype:
                raise ValueError(f"{key} reference format mismatch")
            diff = new.astype(np.int16) - old.astype(np.int16)
            mse = np.square(diff, dtype=np.float64).mean(axis=(1, 2, 3))
            poses = np.all(current[key + "_cam"] == baseline[key + "_cam"], axis=1)
            worst = float(mse.max())
            psnr = 10 * np.log10(255**2 / worst) if worst else None
            results[key] = dict(frames=len(new), exact_frames=int((mse == 0).sum()),
                                identical_poses=int(poses.sum()), max_abs_diff=int(np.abs(diff).max()),
                                min_psnr_db=psnr, passed=bool(poses.all() and (not worst or psnr >= 55)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save-ref", type=Path)
    group.add_argument("--compare-ref", type=Path)
    args = parser.parse_args()
    before = args.phase == "before"
    if before != bool(args.save_ref):
        parser.error("Use --save-ref before edits and --compare-ref after edits")
    report = {} if before else json.loads(REPORT.read_text())
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    engine = world_engine.WorldEditEngine(use_strategy_c=True, compile_fast_path=True)
    engine.warmup()
    results, reference = {}, {}
    ui_quality = signature(encode_frame_b64).parameters["quality"].default
    for key, prompt in THEMES.items():
        engine.reset(SEED, arch_theme=prompt)
        for action in [4, 1, 3, 2, 0] * 2:
            engine.step(action)
        engine.reset(SEED, arch_theme=prompt)
        frames, poses, seconds = [], [], 0.
        for action in ACTIONS[:STEPS]:
            start = perf_counter()
            step = engine.step(action)
            seconds += perf_counter() - start
            frames.append(step["frame"])
            poses.append(step["cam_pos"])
        if key != "edo_sakura":
            reference[key] = np.stack(frames[:30])
            reference[key + "_cam"] = np.array(poses[:30])
        engine.reset(SEED, arch_theme=prompt)
        row = profile_components(engine)
        results[key] = dict(**row, total_step_ms=1000 * seconds / STEPS,
                            engine_fps=STEPS / seconds, sync_cost=sync_cost(engine),
                            jpeg=jpeg_report(frames, ui_quality))
        print(key, json.dumps(results[key]), flush=True)
    report.update(seed=SEED, actions=ACTIONS[:STEPS], prompts=THEMES,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  protocol="50 warm display steps per theme after reset, mean ms. Components "
                           "measured by CUDA events on separate replay. JPEG time includes RGB "
                           "conversion, compression and base64. Sizes are compressed JPEG bytes.")
    report[args.phase] = results
    sample_jpeg = base64.b64decode(encode_frame_b64(frames[0]).split(",", 1)[1])
    with Image.open(BytesIO(sample_jpeg)) as image:
        sampling = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}[JpegImagePlugin.get_sampling(image)]
    report.setdefault("ui_jpeg", {})[args.phase] = dict(
        quality=ui_quality, sampling=sampling, min_psnr_db=min(row["jpeg"][ui_quality]["min_jpeg_psnr_db"]
                                           for row in results.values()))
    if before:
        np.savez(args.save_ref, **reference)
    else:
        report["equivalence"] = compare(reference, args.compare_ref)
        report["fps_gain_percent"] = {
            k: 100 * (v["engine_fps"] / report["before"][k]["engine_fps"] - 1)
            for k, v in results.items()
        }
        print(json.dumps(report["equivalence"]), flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not before and not all(v["passed"] for v in report["equivalence"].values()):
        raise SystemExit("Camera or decoded frame parity failed")
    if not before and report["ui_jpeg"]["after"]["min_psnr_db"] < 42:
        raise SystemExit("UI JPEG fell below the 42 dB threshold")


if __name__ == "__main__":
    main()
