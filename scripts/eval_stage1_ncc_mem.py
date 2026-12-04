"""Reload the selected Phase B EMA, compare rollouts, and measure the live engine."""

from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from scripts.eval_stage1_no_odom import (
    MODES,
    STRIP_TIMES,
    rollout,
    strip_frames,
    decode,
)
from scripts.train_stage1_ncc_mem import CKPT, OUT, evaluate, load_vae
from src.latent_ncc import DATA, check_cpu
from src.odometry import LatentOdometryNet
from src.paths import pretrained_snapshot
from src.world_model import EditableWorldModel
from src.world_engine import WorldEditEngine


@torch.inference_mode()
def offline(strip_path=OUT / "qa_phase_b_ncc_stage1_strip.png", label="Plan B", **inference):
    latents = np.load(DATA / "latents.npy", mmap_mode="c")
    with np.load(DATA / "meta.npz") as archive:
        meta = dict(archive)
    snap = pretrained_snapshot("sd2")
    model = EditableWorldModel(sd2_snapshot=snap, use_worldmem_attn=False)
    model.load_checkpoint(str(CKPT))
    model.cuda().eval()
    vae = load_vae(snap).cuda()
    row, strips = evaluate(model, vae, latents, meta, **inference)

    # The 35.08 dB reference in the published ablation uses the 3-zone pair.
    modes = ("C_pt_v1_action_shift_no_mem", "E_ref_with_odom_mem")
    columns = {ep: [strips[ep][0]] for ep in (92, 94)}
    for mode in modes:
        weights, policy, _ = MODES[mode]
        model.to(torch.bfloat16)
        model.load_checkpoint(str(CKPT.with_name(weights)))
        odom = None
        if policy == "odometry":
            odom = LatentOdometryNet()
            odom.load_state_dict(
                torch.load(
                    ROOT / "checkpoints/odometry/odometry_3zone_v1.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            odom.cuda().to(torch.bfloat16).eval()
        for ep in columns:
            seed = torch.from_numpy(latents[ep, :3]).cuda().to(torch.bfloat16)
            pred, _ = rollout(model, policy, odom, seed, meta, ep)
            columns[ep].append(strip_frames(decode(vae, pred)))
    canvas = Image.new("RGB", (112 + 4 * 388, 60 + 8 * 260), "#19212a")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
    for col, title in enumerate(
        (
            "GT",
            "Mode C   14.8 dB",
            "Mode E   Odom+Mem   35.1 dB",
            f"{label}   Self-NCC+Mem   {row['mean']['rgb_psnr_db']:.2f} dB",
        )
    ):
        draw.text(
            (112 + col * 388 + 192, 30), title, font=font, anchor="mm", fill="white"
        )
    for block, (ep, images) in enumerate(columns.items()):
        images.append(strips[ep][1])
        for i, t in enumerate(STRIP_TIMES):
            y = 60 + (block * 4 + i) * 260
            draw.multiline_text(
                (8, y + 106), f"Ep {ep}\nt = {t}", font=font, fill="white"
            )
            for col, frames in enumerate(images):
                canvas.paste(Image.fromarray(frames[i]), (112 + col * 388, y))
    canvas.save(strip_path)
    return row


@torch.no_grad()
def verify_graph(engine):
    """Replay the same graph across memory-flag and Euler step changes."""
    hist = torch.cat(engine.hist, dim=1)
    mem, mask = engine.memory.query()
    graph = engine._unet_graph
    assert graph is not None
    errors = {}
    for steps, has_mem in ((2, 0), (3, 1), (3, 0)):
        z, m = (mem, mask) if has_mem else (torch.zeros_like(mem), torch.zeros_like(mask))
        args = (hist, z, m, 4, 5, has_mem, steps)
        rng = torch.Generator(device=engine.device)
        replay = engine._fast_sample(*args, generator=rng.manual_seed(42))
        try:
            engine._unet_graph = None
            eager = engine._fast_sample(*args, generator=rng.manual_seed(42))
        finally:
            engine._unet_graph = graph
        torch.testing.assert_close(replay, eager, atol=0.02, rtol=0.01)
        errors[f"steps_{steps}_has_mem_{has_mem}"] = (replay - eager).abs().max().item()
    return errors


def benchmark(graph_errors=None):
    engine = WorldEditEngine(use_strategy_c=True, stage1_mode="ncc_no_odom")
    assert not hasattr(engine, "odometry")
    engine.warmup()
    actions = [4] * 16 + [1] * 12 + [3] * 16 + [2] * 12 + [4] * 4
    fps = {}
    for theme in ("original", "medieval_stone"):
        engine.reset(seed=42, arch_theme=theme)
        assert all(
            g is not None
            for g in (
                engine._unet_graph,
                engine._dec_graph,
                engine._trans_graph_b1,
                engine._trans_graph_b2,
            )
        )
        if graph_errors is not None and theme == "original":
            graph_errors.update(verify_graph(engine))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for act in actions:
            engine.step(act)
        torch.cuda.synchronize()
        fps[theme] = len(actions) / (time.perf_counter() - start)
    return fps


def main():
    path = OUT / "stage1_ncc_mem_eval.json"
    report = json.loads(path.read_text())
    assert [r["step"] for r in report["history"]] == [1000, 2000, 3000]
    report["cpu_gate_counts"] = check_cpu()
    report["best_step"] = max(
        report["history"], key=lambda r: r["mean"]["rgb_psnr_db"]
    )["step"]
    report["best_checkpoint"] = str(CKPT.relative_to(ROOT))
    report["episodes"] = [92, 93, 94, 95]
    report["t_first"], report["t_last"] = 3, 62
    report["seed"] = 42
    report["decoder"] = "decoder_fp16_papertown_only.pt"
    report["final"] = offline()
    report["reference_modes"] = {
        "C": "world_model_papertown_v1.pt with action shift and no memory",
        "E": "world_model_3zone_repaint_v1.pt with odometry_3zone_v1.pt and memory",
    }
    report["protocol"] = {
        "seed_frames": [0, 1, 2],
        "probe_steps": 1,
        "generation_steps": 3,
        "shift_cls": 5,
        "psnr": "Pooled uint8 RGB MSE per episode, arithmetic mean of episode dB",
        "timing": "Synchronized generation, NCC and memory in ms/frame, excluding seed setup, decoding and scoring",
        "live_fps": "60 engine steps per theme including display decode, after graph warmup and reset",
    }
    for evaluation in [*report["history"], report["final"]]:
        for row in evaluation["per_episode"].values():
            for key in ("camera", "collision"):
                total = row[key + "_total"]
                row[key + "_accuracy"] = row[key + "_correct"] / total if total else None
    report["selected_default"] = (
        "ncc_no_odom" if report["final"]["mean"]["rgb_psnr_db"] >= 29 else "canon_mem"
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    torch.cuda.empty_cache()
    report["live_fps"] = benchmark()
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


def wave2():
    from scripts.diag_ncc_ep92 import OUT as diagnostic, checkpoint_sha256, options

    diag = json.loads(diagnostic.read_text())
    if diag["case"] not in ("A", "C"):
        raise ValueError("Wave 2 reload evaluation requires Case A or Case C")
    folder = diagnostic.parent
    final = offline(folder / "qa_w2_ncc_stage1_strip.png", "Wave 2", record_events=True,
                    **options(diag["winner"]))
    for row in final["per_episode"].values():
        for key in ("camera", "collision"):
            n = row[key + "_total"]
            row[key + "_accuracy"] = row[key + "_correct"] / n if n else None
    torch.cuda.empty_cache()
    graph_errors = {}
    fps = benchmark(graph_errors)
    mean = final["mean"]
    promote = mean["rgb_psnr_db"] >= 29 and mean["camera_accuracy"] >= 0.95 and fps["original"] >= 15
    report = dict(case=diag["case"], checkpoint=str(CKPT.relative_to(ROOT)),
                  checkpoint_sha256=checkpoint_sha256(),
                  inference=diag["winner"], seed=42, times=[3, 62], final=final,
                  live_fps=fps, graph_max_abs_errors=graph_errors,
                  selected_default="ncc_no_odom" if promote else "canon_mem")
    if diag["case"] == "C":
        report["training"] = json.loads((folder / "ncc_w2_training.json").read_text())
    (folder / "stage1_ncc_mem_w2_eval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wave2", action="store_true")
    if parser.parse_args().wave2:
        wave2()
    else:
        main()
