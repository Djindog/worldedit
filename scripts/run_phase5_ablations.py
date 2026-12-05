"""Phase 5 Comprehensive Ablations 1, 2, & 3 (WorldEdit v2 vs v1 Baseline).

Generates publication-ready side-by-side comparison grids, live MP4 showcase, and quantitative JSON:
  1. outputs/ablations/ablation1_decoder_only_vs_generative_arch.png
     - Canonical Modern Town
     - Baseline v6 Decoder-Only ("medieval fantasy kingdom") -> stone skin on modern houses/blue Mart!
     - WorldEdit v2 Generative Latent Arch ("medieval", 0.06s!) -> REAL Gothic stone castles & cobblestone!
     - WorldEdit v2 48-step live walk in Medieval Kingdom (~20 FPS, unseen area!)
  2. outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png
     - 4 Architectures (Original / Medieval Kingdom / Ancient Edo / Cyberpunk Megacity)
     - x 3 Surface Styles (16-bit Pixel Art / HD 768x512 Watercolor / HD 768x512 Clay Diorama)
     - Demonstrates true orthogonal Structure vs Texture control!
  3. outputs/ablations/ablation3_repaint_vs_worldmem_cross_attn.png
     - Side-by-side comparison of Phase 2 Object Editing + 48-step Walk-Away & Revisit + Player Proximity:
       Row 1: Baseline v1 (`world_model_3zone_repaint_v1.pt`, Hard RePaint Patch-Paste)
       Row 2: WorldEdit v2 (`world_model_worldmem_v2.pt`, Pure WorldMem Cross-Attention, ZERO RePaint!)
  4. outputs/ablations/worldedit_v2_showcase.mp4
     - Annotated HD 768x544 live journey showing instant architecture switching (Modern -> Medieval -> Edo -> Cyberpunk),
       2-Knob composition (Medieval + Watercolor HD), and WorldMem Cross-Attention editing!
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gc
import json
import os
import time
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.paths import project_path
from src.world_engine import WorldEditEngine


def label_frame(rgb: np.ndarray, title: str, target_wh: Tuple[int, int] = (384, 256)) -> np.ndarray:
    im = Image.fromarray(rgb)
    if im.size != target_wh:
        im = im.resize(target_wh, Image.NEAREST if (rgb.shape[1] <= 384 and target_wh[0] >= rgb.shape[1]) else Image.LANCZOS)
    bar = Image.new("RGB", (target_wh[0], 30), (16, 20, 28))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 8), title, fill=(240, 245, 255))
    return np.concatenate([np.array(bar), np.array(im)], axis=0)


def main() -> None:
    out_dir = project_path("outputs/ablations")
    os.makedirs(out_dir, exist_ok=True)
    video_frames: List[np.ndarray] = []

    # =========================================================================
    # PART 1: Baseline v1 (RePaint + Decoder-Only Style) for Ablation 1 & 3!
    # =========================================================================
    print("\n=== [Part 1] Running Baseline v1 (RePaint + Decoder-Only) ===")
    v1_ckpt = project_path("checkpoints/world_model/world_model_3zone_repaint_v1.pt")
    v1_odom = project_path("checkpoints/odometry/odometry_3zone_v1.pt")
    v1_vae = project_path("checkpoints/vae_decoder_pixelart/decoder_fp16_3zone_v1.pt")

    eng_v1 = WorldEditEngine(
        world_model_ckpt=v1_ckpt, odometry_ckpt=v1_odom, vae_decoder_ckpt=v1_vae,
        num_steps=3, compile_fast_path=True, use_repaint=True,
    )
    eng_v1.warmup()
    res_v1_0 = eng_v1.reset(seed=42)
    f_v1_orig = res_v1_0["frame"].copy()

    # Ablation 1 Baseline: Decoder-Only Medieval Style
    s_v1_med = eng_v1.set_global_style("medieval fantasy kingdom", seed=42)
    f_v1_dec_medieval = s_v1_med["frame"].copy()
    print(f"  [v1] Decoder-Only medieval switch: {s_v1_med['switch_sec']}s")

    # Ablation 3 Baseline: Phase 2 Edit -> Walk Away 24 right + 24 left Revisit (Hard RePaint!)
    eng_v1.reset(seed=42)
    e_v1 = eng_v1.edit_region("Turn the house on the right into a medieval stone fortress", box_px=(226, 114, 378, 244), seed=42)
    f_v1_edit_t0 = e_v1["frame"].copy()
    v1_walk_ms = []
    for act in [4] * 24 + [3] * 24:
        r = eng_v1.step(act)
        v1_walk_ms.append(r["latency_ms"])
    f_v1_revisit = r["frame"].copy()
    # Walk slightly right toward edited object to inspect border/proximity harmony
    for act in [4] * 4:
        f_v1_near = eng_v1.step(act)["frame"].copy()
    v1_fps = round(1000.0 / float(np.mean(v1_walk_ms)), 1)
    print(f"  [v1] RePaint baseline edit={e_v1['total_sec']}s, walk={v1_fps} FPS")

    del eng_v1
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: NEW WorldEdit v2 (Generative Multi-Theme + WorldMem Cross-Attn!)
    # =========================================================================
    print("\n=== [Part 2] Running NEW WorldEdit v2 (Multi-Theme + WorldMem Cross-Attention) ===")
    v2_ckpt = project_path("checkpoints/world_model/world_model_worldmem_v2.pt")
    eng_v2 = WorldEditEngine(
        world_model_ckpt=v2_ckpt, num_steps=3, compile_fast_path=True, use_repaint=False,
    )
    eng_v2.warmup()
    res_v2_0 = eng_v2.reset(seed=42)
    f_v2_orig = res_v2_0["frame"].copy()
    for _ in range(10):
        video_frames.append(label_frame(f_v2_orig, "WorldEdit v2: Canonical Paper Town (Original + Pixel Art)", (768, 512)))

    # --- Ablation 3 NEW: Same Phase 2 Edit with PURE WorldMem Cross-Attention (ZERO RePaint!) ---
    e_v2 = eng_v2.edit_region("Turn the house on the right into a medieval stone fortress", box_px=(226, 114, 378, 244), seed=42)
    f_v2_edit_t0 = e_v2["frame"].copy()
    for _ in range(8):
        video_frames.append(label_frame(f_v2_edit_t0, "WorldMem Cross-Attn: Edited Fortress (ZERO RePaint!)", (768, 512)))
    v2_edit_ms = []
    for act in [4] * 24 + [3] * 24:
        r = eng_v2.step(act)
        v2_edit_ms.append(r["latency_ms"])
        video_frames.append(label_frame(r["frame"], f"WorldMem Cross-Attn Revisitation ({r['fps']} FPS)", (768, 512)))
    f_v2_revisit = r["frame"].copy()
    for act in [4] * 4:
        f_v2_near = eng_v2.step(act)["frame"].copy()
    v2_mem_fps = round(1000.0 / float(np.mean(v2_edit_ms)), 1)
    print(f"  [v2] Pure WorldMem Cross-Attn edit={e_v2['total_sec']}s, walk={v2_mem_fps} FPS")

    # Save Ablation 3 Grid: RePaint (v1) vs WorldMem Cross-Attention (v2)!
    row_v1 = np.concatenate([
        label_frame(f_v1_orig, "v1 Baseline: Before Edit"),
        label_frame(f_v1_edit_t0, "v1 RePaint: At Edit (t=0)"),
        label_frame(f_v1_revisit, f"v1 RePaint: After 48-Step Revisit"),
        label_frame(f_v1_near, f"v1 RePaint: Close Proximity ({v1_fps} FPS)"),
    ], axis=1)
    row_v2 = np.concatenate([
        label_frame(f_v2_orig, "v2 WorldMem: Before Edit"),
        label_frame(f_v2_edit_t0, "v2 Cross-Attn: At Edit (t=0)"),
        label_frame(f_v2_revisit, f"v2 Cross-Attn: 48-Step Revisit (0 RePaint)"),
        label_frame(f_v2_near, f"v2 Cross-Attn: Close Proximity ({v2_mem_fps} FPS)"),
    ], axis=1)
    Image.fromarray(np.concatenate([row_v1, row_v2], axis=0)).save(
        os.path.join(out_dir, "ablation3_repaint_vs_worldmem_cross_attn.png")
    )

    # --- Ablation 1 & 2: Instant 4-Step Generative Architecture Switching + 4x3 Structure x Texture Matrix ---
    eng_v2.reset(seed=42)
    f_orig_px = eng_v2.current_display_rgb.copy()

    # Instant 4-step switch: Original -> Medieval Kingdom!
    sw_med = eng_v2.set_world_architecture("medieval")
    f_med_px = sw_med["frame"].copy()
    print(f"  [v2] Instant Generative Arch Switch -> Medieval: {sw_med['switch_sec']*1000:.1f} ms!")
    for _ in range(10):
        video_frames.append(label_frame(f_med_px, f"Knob 1 INSTANT Switch -> Medieval Kingdom ({sw_med['switch_sec']*1000:.0f} ms!)", (768, 512)))

    # Walk 48 steps in Medieval Kingdom (right 12 -> up 12 -> left 12 -> down 12)
    med_ms = []
    f_med_mid = None
    for idx, act in enumerate([4] * 12 + [1] * 12 + [3] * 12 + [2] * 12, 1):
        r = eng_v2.step(act)
        med_ms.append(r["latency_ms"])
        if idx == 20:
            f_med_mid = r["frame"].copy()
        video_frames.append(label_frame(r["frame"], f"Live Exploration: Medieval Castle Kingdom ({r['fps']} FPS)", (768, 512)))
    med_px_fps = round(1000.0 / float(np.mean(med_ms)), 1)
    print(f"  [v2] Medieval Kingdom (Pixel Art) 48-step walk avg: {med_px_fps} FPS")

    # Save Ablation 1 Grid: Canonical | v1 Decoder-Only Medieval | v2 Generative Latent Arch Medieval | Unseen Walk!
    abl1 = np.concatenate([
        label_frame(f_v1_orig, "1. Canonical Modern Town"),
        label_frame(f_v1_dec_medieval, "2. v6 Decoder-Only ('Medieval')"),
        label_frame(f_med_px, f"3. v2 Generative Latent Arch ({sw_med['switch_sec']*1000:.0f}ms)"),
        label_frame(f_med_mid, f"4. Medieval Unseen Walk ({med_px_fps} FPS)"),
    ], axis=1)
    Image.fromarray(abl1).save(os.path.join(out_dir, "ablation1_decoder_only_vs_generative_arch.png"))

    # --- Ablation 2: Full 4 x 3 Disentanglement Matrix (4 Architectures x 3 Surface Styles!) ---
    matrix_rows = []
    arch_list = [
        ("original", "Original Modern"),
        ("medieval", "Medieval Kingdom"),
        ("edo", "Ancient Edo"),
        ("cyberpunk", "Cyberpunk City"),
    ]
    med_wc_fps = 0.0
    switch_times = {}

    for arch_key, arch_label in arch_list:
        eng_v2.set_global_style("pixel art")
        sw = eng_v2.set_world_architecture(arch_key)
        switch_times[arch_key] = sw["switch_sec"]
        im_px = sw["frame"].copy()
        if arch_key in ("edo", "cyberpunk"):
            for _ in range(8):
                video_frames.append(label_frame(im_px, f"Knob 1 INSTANT Switch -> {arch_label} ({sw['switch_sec']*1000:.0f} ms)", (768, 512)))
            for act in [4] * 12 + [3] * 12:
                r = eng_v2.step(act)
                video_frames.append(label_frame(r["frame"], f"Live Exploration: {arch_label} ({r['fps']} FPS)", (768, 512)))

        # Knob 2 = HD 768x512 Watercolor
        s_wc = eng_v2.set_global_style("delicate watercolor storybook painting on textured paper", seed=42)
        im_wc = s_wc["frame"].copy()
        if arch_key == "medieval":
            for _ in range(10):
                video_frames.append(label_frame(im_wc, "Knob 1 + Knob 2: Medieval Castles + HD 768x512 Watercolor!", (768, 512)))
            wc_ms = []
            for act in [4] * 12 + [3] * 12:
                r = eng_v2.step(act)
                wc_ms.append(r["latency_ms"])
                video_frames.append(label_frame(r["frame"], f"Live HD 768x512 Walk: Medieval + Watercolor ({r['fps']} FPS)", (768, 512)))
            med_wc_fps = round(1000.0 / float(np.mean(wc_ms)), 1)

        # Knob 2 = HD 768x512 Clay Diorama
        s_cl = eng_v2.set_global_style("handcrafted miniature 3d clay diorama with warm studio lighting", seed=42)
        im_cl = s_cl["frame"].copy()

        row = np.concatenate([
            label_frame(im_px, f"{arch_label} | Pixel Art", (384, 256)),
            label_frame(im_wc, f"{arch_label} | Watercolor HD", (384, 256)),
            label_frame(im_cl, f"{arch_label} | Clay Diorama HD", (384, 256)),
        ], axis=1)
        matrix_rows.append(row)
        print(f"  [Matrix] Completed row [{arch_label}]!", flush=True)

    Image.fromarray(np.concatenate(matrix_rows, axis=0)).save(
        os.path.join(out_dir, "ablation2_2knob_4x3_disentanglement_matrix.png")
    )

    mp4_path = os.path.join(out_dir, "worldedit_v2_showcase.mp4")
    imageio.mimsave(mp4_path, video_frames, fps=16, codec="libx264", quality=8)

    summary = {
        "v1_repaint_walk_fps": v1_fps,
        "v2_worldmem_cross_attn_walk_fps": v2_mem_fps,
        "v2_medieval_pixelart_walk_fps": med_px_fps,
        "v2_medieval_watercolor_hd_walk_fps": med_wc_fps,
        "v2_arch_switch_sec": switch_times,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "video_frames": len(video_frames),
    }
    with open(os.path.join(out_dir, "phase5_ablation_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nALL PHASE 5 ABLATIONS COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
