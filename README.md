# CreativeGen — Editable World Model

**WorldEdit v3.4 · Strategy C Dual-Stream Zero-Odometry · Waves 1–5**

Walk through Paper Town, change the architecture with a prompt, replace a shop with a pumpkin, then walk away and return to the edit. Two independent controls choose what is built and how its surface is rendered. The live engine starts only from Gaussian noise with empty spatial memory and uses **zero Tuxemon simulator assets at inference**. Offline training and evaluation use rendered references.

![Architecture and surface-medium combinations with Winter Alpine and Chinese Imperial pumpkin edit-and-return sequences](docs/showcase/hero3_unified_4axis_showcase.jpg)

## How a frame becomes an editable world

1. **Canonical movement.** `WorldModel_v1_ZeroOdom` advances the SD2 latent with three rectified-flow steps. In `ncc_no_odom` mode, a protected probe and latent normalized cross-correlation (NCC) estimate camera and player displacement. The engine retrieves and writes spatial memory at the estimated pose without loading a learned odometry checkpoint.
2. **Knob 1 · Architecture.** The v3.4 PixelTranslator conditions on 77 SD2 OpenCLIP text tokens. A four-step semantic world switch changes the buildings, and two-step recurrent translation carries that architecture through the walk. Movement history stays in the canonical stream.
3. **Phase 2 · Local object edit.** Select an object with a box or text. On the active architecture, `edit_object` localizes the foreground and runs Best-of-2, 1024px SDXL Orthogonal-LoRA RePaint. Architecture-aware pins store the edit at its world position and restore it when the region comes back into view.
4. **Knob 2 · Surface medium.** `GlobalWorldRestyler` renders the chosen architecture and visible edits through an adapted decoder at 768×512. The same scene can be explored in pixel art, watercolor or clay.

Wave 1 established the dual stream and tested zero-odometry tracking. Wave 2 made NCC the default and improved edit recall. Wave 3 retained three movement steps and shortened translated walks to two steps. Wave 4 promoted the Stage 1 EMA and translator v3.4 and added architecture-aware pinning. Wave 5 measured the engine and UI encoder, challenged movement on six new routes, and tested the cost of faster edits. [MILESTONES_AND_DECISIONS.md](MILESTONES_AND_DECISIONS.md) · [REPORT_EVIDENCE_AND_DECISIONS.md](REPORT_EVIDENCE_AND_DECISIONS.md)

## Recorded benchmarks

| Evaluation | Result | Run record |
|---|---|---|
| Stage 1 · held-out episodes 92–95 | The step-3,750 EMA in `ncc_no_odom` mode averaged **34.16 dB** RGB PSNR across four episodes. It recovered **240/240 (100%)** camera shifts and **10/10 (100%)** collisions. | [outputs/wave4/stage1_ncc_mem_w4_eval.json](outputs/wave4/stage1_ncc_mem_w4_eval.json) |
| Wave 5 · 720-step adversarial OOD stress | Six 120-action routes pooled to **13.79 dB**, with **500/720 (69.44%)** camera shifts, **37/53 (69.81%)** collisions and **89/174 (51.15%)** border moves correct. `long_random_explore` reached **31.82 dB**, 120/120 camera, 8/8 collisions and 44/44 border. The other five routes exposed downward-scroll stalls and border-zone `player_vx/vy` drift at corners and obstacles. | [outputs/wave5/stage1_ood_720step_metrics.json](outputs/wave5/stage1_ood_720step_metrics.json) |
| Semantic translator v3.4 · five shards, 2,064 leak-audited pairs | At step 45,000, mean seen validation PSNR was **34.355 dB**. Edo Sakura scored **29.68 dB** at CFG 1.0. Mean unseen canonical edge cosine was **0.512** (0.5124 to four decimals). | [outputs/strategy_c_v3_4/translator_train_log.json](outputs/strategy_c_v3_4/translator_train_log.json) · [Shard audit](scripts/generate_strategy_c_shard4_biomes.py) |
| Phase 2 · architecture-aware edit pinning | Mean edit-box revisit PSNR was **35.70 dB** across seven cases. **7/7** returned to origin and **7/7** had the edit offscreen throughout steps 20–28. Across five same-architecture cases, border-harmony MAE fell **61.9%** (54.20 → 20.64). | [outputs/wave4/arch_edit_harmony_metrics.json](outputs/wave4/arch_edit_harmony_metrics.json) |
| Wave 5 · engine throughput and live UI encoding | Over 50 warm steps per theme, original reached **19.23 FPS** (+7.54%), `edo_sakura` **14.60 FPS** (+2.16%) and `winter_alpine` **13.45 FPS** (+1.77%). Both 30-frame parity replays matched bit for bit before JPEG (`max_abs_diff = 0`). On original frames, UI 4:4:4 Q96 JPEG averaged **43.41 dB** (+10.45 dB vs 4:2:0 Q94). | [outputs/wave5/latency_profile_w5.json](outputs/wave5/latency_profile_w5.json) |
| Wave 5 · Phase 2 edit-speed Pareto | The **(20, 2)** default averaged **7.31 s**, 0.2945 CLIP target similarity, 0.8100 horizontal/vertical edge ratio and 38.48 dB revisit PSNR. One candidate took 4.43–4.57 s but lost pumpkin structure on `winter_alpine` and `edo_sakura`. Optional **(14, 2)** took **5.83 s** (−20.3% time), with 0.2874 CLIP and 39.19 dB revisit. Select it with `num_steps=14, num_candidates=2` on `WorldEditEngine.edit_object`. | [outputs/wave5/edit_speed_ablation_metrics.json](outputs/wave5/edit_speed_ablation_metrics.json) |

The OOD benchmark seeds each offline rollout with three reference frames and scores the next 120. Its PSNR pools RGB squared error across frames. The throughput benchmark times host-visible engine steps on a GRID A100D-20C and measures JPEG encoding separately.

![Stage 1 odometry ablation on held-out Paper Town trajectories](docs/showcase/hero1_odometry_ablation_q1.jpg)

![Matched town-center views showing translator evolution from v3 through v3.4](docs/showcase/hero2_iterative_evolution_v3_to_v3_4.jpg)

## Project structure

```text
src/
  world_model.py                       SD2 rectified-flow world model
  latent_ncc.py                        Camera and player displacement estimates
  spatial_memory.py                    Canonical memory and architecture-specific edit pins
  pixel_translator.py                  Recurrent text-conditioned architecture translator
  object_editor.py                     Localization, RePaint and candidate ranking
  global_restyler.py                   HD surface-medium decoder adaptation
  world_engine.py                      Noise start, walking, translation and edit recall
ui/
  server.py                            FastAPI HTTP and WebSocket endpoints
  index.html                           Interactive walk, edit and style controls
scripts/
  train_stage1_ncc_mem_w4.py           Stage 1 EMA continuation and promotion gate
  eval_wave4_arch_edit_harmony.py      Seven edit-and-return cases
  eval_wave5_latency_profile.py        Before/after timing, RGB parity and JPEG quality
  eval_wave5_stage1_ood_stress.py      Six offline 120-step trajectories
  eval_wave5_edit_speed_ablation.py    Edit steps and candidate-count sweep
tests/                                 Regression tests for memory, pins, caching and releases
```

## Setup, evaluation and live UI

From the repository root on Linux with Python 3.10 and CUDA 12.4, install the dependencies and fetch the pinned SD2/SDXL snapshots.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
python scripts/download_pretrained.py
```

Install the team checkpoint bundles following the release guide. For the v3.4 pipeline, supply the promoted Stage 1 weights at `checkpoints/world_model/world_model_papertown_ncc_mem.pt` and the step-45,000 translator at `checkpoints/pixel_translator_v3_1/translator_best.pt`. The promoted translator reuses the earlier checkpoint directory. The recorded runs used the Strategy C pixel-art decoder and the team SDXL Orthogonal LoRA. [RELEASES.md](RELEASES.md) · [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

Run the unit suite with `python -m pytest -q`. To reproduce the offline OOD and edit-speed evaluations on a configured machine with the Paper Town data and weights, run:

```bash
python scripts/eval_wave5_stage1_ood_stress.py
python scripts/eval_wave5_edit_speed_ablation.py
```

To launch the live UI, run:

```bash
python ui/server.py --host 0.0.0.0 --port 7860 --steps 3
```

Open `http://localhost:7860`. Walk with WASD or the arrow keys, choose an architecture and surface medium independently, and select a region to edit. Source, training-asset and checkpoint attributions are collected in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
