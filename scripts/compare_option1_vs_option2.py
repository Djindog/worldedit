"""Side-by-Side Comparison: Option 1 (Frozen SD2 + ControlNet) vs Option 2 (SDXL Prior -> World-Model LoRA + HD)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from src.paths import project_path

PROMPT_KEYS = ["egypt_desert", "winter_alpine", "atlantis_coral", "medieval_castle"]
TILE_W, TILE_H = 384, 256


def crop_strip_tile(strip: np.ndarray, idx: int) -> np.ndarray:
    x0 = idx * TILE_W
    return strip[28 : 28 + TILE_H, x0 : x0 + TILE_W]


def label_tile(rgb: np.ndarray, title: str) -> np.ndarray:
    im = Image.fromarray(rgb)
    if im.size != (TILE_W, TILE_H):
        im = im.resize((TILE_W, TILE_H), Image.LANCZOS)
    bar = Image.new("RGB", (TILE_W, 30), (16, 20, 28))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 8), title, fill=(240, 245, 255))
    return np.concatenate([np.array(bar), np.array(im)], axis=0)


def main() -> None:
    out_dir = project_path("outputs/open_vocab_eval")
    with open(os.path.join(out_dir, "option1_metrics.json")) as f:
        m1 = json.load(f)
    with open(os.path.join(out_dir, "option2_metrics.json")) as f:
        m2 = json.load(f)

    rows: List[np.ndarray] = []
    summary: Dict[str, dict] = {}

    for key in PROMPT_KEYS:
        s1 = np.array(Image.open(os.path.join(out_dir, f"opt1_{key}_strip.png")).convert("RGB"))
        s2 = np.array(Image.open(os.path.join(out_dir, f"opt2_{key}_strip.png")).convert("RGB"))

        orig = crop_strip_tile(s1, 0)
        o1_t0 = crop_strip_tile(s1, 1)
        o1_rev = crop_strip_tile(s1, 3)
        o2_t0 = crop_strip_tile(s2, 2)
        o2_rev = crop_strip_tile(s2, 4)
        o2_up = crop_strip_tile(s2, 5)

        d1 = m1["prompts"][key]
        d2 = m2["prompts"][key]
        row = np.concatenate(
            [
                label_tile(orig, f"{key} | Canonical Base"),
                label_tile(o1_t0, f"Opt1 ControlNet t=0 (0s switch, {d1['walk_fps']} FPS)"),
                label_tile(o1_rev, f"Opt1 Revisit (Rev {d1['revisit_psnr_db']}dB, Warp {d1['warped_temporal_psnr_db']}dB)"),
                label_tile(o2_t0, f"Opt2 SDXL-LoRA+HD t=0 (Adapt {d2['total_cold_switch_sec']}s->70ms)"),
                label_tile(o2_rev, f"Opt2 Revisit ({d2['walk_fps']} FPS, Rev {d2['revisit_psnr_db']}dB)"),
                label_tile(o2_up, f"Opt2 Unseen North (Warp {d2['warped_temporal_psnr_db']}dB)"),
            ],
            axis=1,
        )
        rows.append(row)
        summary[key] = {"option1": d1, "option2": d2}

    comp_path = os.path.join(out_dir, "option1_vs_option2_comparison.png")
    Image.fromarray(np.concatenate(rows, axis=0)).save(comp_path)

    agg = {
        "option1_avg": {
            "cold_adapt_sec": 0.0,
            "walk_fps": round(float(np.mean([m1["prompts"][k]["walk_fps"] for k in PROMPT_KEYS])), 1),
            "revisit_psnr_db": round(float(np.mean([m1["prompts"][k]["revisit_psnr_db"] for k in PROMPT_KEYS])), 2),
            "warped_temporal_psnr_db": round(float(np.mean([m1["prompts"][k]["warped_temporal_psnr_db"] for k in PROMPT_KEYS])), 2),
            "peak_vram_gb": m1["peak_vram_gb"],
        },
        "option2_avg": {
            "cold_adapt_sec": round(float(np.mean([m2["prompts"][k]["total_cold_switch_sec"] for k in PROMPT_KEYS])), 2),
            "warm_switch_ms": round(float(np.mean([m2["prompts"][k]["warm_cached_switch_ms"] for k in PROMPT_KEYS])), 1),
            "walk_fps": round(float(np.mean([m2["prompts"][k]["walk_fps"] for k in PROMPT_KEYS])), 1),
            "revisit_psnr_db": round(float(np.mean([m2["prompts"][k]["revisit_psnr_db"] for k in PROMPT_KEYS])), 2),
            "warped_temporal_psnr_db": round(float(np.mean([m2["prompts"][k]["warped_temporal_psnr_db"] for k in PROMPT_KEYS])), 2),
            "peak_vram_gb": m2["peak_vram_gb"],
        },
        "per_prompt": summary,
    }
    with open(os.path.join(out_dir, "comparison_metrics.json"), "w") as f:
        json.dump(agg, f, indent=2)
    print(json.dumps(agg, indent=2))
    print(f"Comparison grid saved to: {comp_path}")


if __name__ == "__main__":
    main()
