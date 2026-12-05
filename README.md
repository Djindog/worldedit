# CreativeGen — Editable World Model

**WorldEdit v3.5 · Strategy C Dual-Stream Zero-Odometry · Waves 1–9**

Walk through Paper Town, change the architecture with a prompt, replace a shop with a pumpkin, then walk away and return to the edit. Two independent controls choose what is built and how its surface is rendered. The live engine starts only from Gaussian noise with empty spatial memory and uses **zero Tuxemon simulator assets at inference**. Offline training and evaluation use rendered references.

![Architecture and surface-medium combinations with Winter Alpine and Chinese Imperial pumpkin edit-and-return sequences](docs/showcase/hero3_unified_4axis_showcase.jpg)

## How a frame becomes an editable world

1. **Canonical movement.** `WorldModel_v1_ZeroOdom` advances the SD2 latent with three rectified-flow steps. In `ncc_no_odom` mode, a protected probe and latent normalized cross-correlation (NCC) estimate camera and player displacement. The engine retrieves and writes spatial memory at the estimated pose without loading a learned odometry checkpoint.
2. **Knob 1 · Architecture.** The v3.5 PixelTranslator conditions on 77 SD2 OpenCLIP text tokens. A four-step semantic world switch changes the buildings, and two-step recurrent translation carries that architecture through the walk. Movement history stays in the canonical stream. The Wave 9 decoder renders the translated latent on the native pixel grid.
3. **Phase 2 · Architecture-Aware Fast Region Editing.** Drag a box and describe the target. On the active architecture, the editor can place a prop on open ground, swap a framed building, or overlap part of a larger object. It blends the seam with a Bayer dither, refines the selected latent cells for 32 steps and pins them at their world position for the return walk.
4. **Knob 2 · Surface medium.** `GlobalWorldRestyler` renders the chosen architecture and visible edits through an adapted decoder at 768×512. The same scene can be explored in pixel art, watercolor or clay.

- **Waves 1–3** established the dual stream, made NCC the default, improved edit recall and shortened translated walks to two steps.
- **Waves 4–5** promoted the Stage 1 EMA and translator v3.4, added architecture-aware pinning and measured engine speed, UI encoding and six adversarial routes. [Milestones](MILESTONES_AND_DECISIONS.md)
- **Wave 6** changed how NCC tracks the player at the viewport edge. With the existing weights, held-out PSNR reached 35.12 dB. Training on a mix of archived episodes and a new 32-episode border shard raised it to 36.93 dB. [Wave 6 evidence](REPORT_EVIDENCE_AND_DECISIONS.md#wave-6-update)
- **Wave 7** added fast box-guided edits. A ground prop takes one candidate, while a large building swap automatically ranks two candidates for the requested façade. [Region editor](src/region_edit.py)
- **Wave 8** aligns region edits to the selection. Wide props request a 0° horizontal profile, tall props request upright vertical sides, and square boxes retain a front-facing view. Candidate ranking uses edge alignment along the requested axis. [Wave 8 evidence](REPORT_EVIDENCE_AND_DECISIONS.md#wave-8-update)
- **Wave 9** decodes pixel art directly at 128×192. Exact 2× nearest-neighbor upsampling gives every native pixel a uniform 2×2 display block. Pixel-art mode bypasses SD2’s `up_blocks[2].upsamplers`, keeping the module intact for independent HD Watercolor and HD Clay Diorama rendering. [Native decoder](src/native_pixel_decoder.py) · [Wave 9 evidence](REPORT_EVIDENCE_AND_DECISIONS.md#wave-9-update)

## Recorded benchmarks

| Evaluation | Result | Run record |
|---|---|---|
| Stage 1 · zero-odometry, held-out episodes 92–95 | The step-4,750 EMA (Wave 6 +1,000) averaged **36.93 dB** RGB PSNR, up from 34.16 dB in Wave 4. Episode 92 reached **40.43 dB**. The tracker recovered **240/240 (100%)** camera shifts and **10/10 (100%)** collisions. | [Held-out evaluation](outputs/wave6/stage1_ncc_mem_w6_eval.json) |
| Wave 6 · 720-step adversarial Stage 1 OOD stress | Across six routes, pooled RGB PSNR reached **14.42 dB** (+0.63 dB over Wave 5). Correct counts rose to **546/720 (75.83%)** camera shifts (+46), **46/53 (86.79%)** collisions (+9) and **103/174 (59.20%)** border moves (+14). Full-delta misses fell from **276 to 237**. | [Per-route results](outputs/wave6/stage1_ood_720step_w6_metrics.json) · [Wave 5 baseline](outputs/wave5/stage1_ood_720step_metrics.json) |
| Semantic translator v3.4 · five shards, 2,064 leak-audited pairs | At step 45,000, mean seen validation PSNR was **34.355 dB**. Edo Sakura scored **29.68 dB** at CFG 1.0. Mean unseen canonical edge cosine was **0.512** (0.5124 to four decimals). | [outputs/strategy_c_v3_4/translator_train_log.json](outputs/strategy_c_v3_4/translator_train_log.json) · [Shard audit](scripts/generate_strategy_c_shard4_biomes.py) |
| Phase 2 · architecture-aware edit pinning | Mean edit-box revisit PSNR was **35.70 dB** across seven cases. **7/7** returned to origin and **7/7** had the edit offscreen throughout steps 20–28. Across five same-architecture cases, border-harmony MAE fell **61.9%** (54.20 → 20.64). | [outputs/wave4/arch_edit_harmony_metrics.json](outputs/wave4/arch_edit_harmony_metrics.json) |
| Wave 5 · engine throughput and live UI encoding | Over 50 warm steps per theme, original reached **19.23 FPS** (+7.54%), `edo_sakura` **14.60 FPS** (+2.16%) and `winter_alpine` **13.45 FPS** (+1.77%). Both 30-frame parity replays matched bit for bit before JPEG (`max_abs_diff = 0`). On original frames, UI 4:4:4 Q96 JPEG averaged **43.41 dB** (+10.45 dB vs 4:2:0 Q94). | [outputs/wave5/latency_profile_w5.json](outputs/wave5/latency_profile_w5.json) |
| Wave 5 · Phase 2 edit-speed Pareto | The **(20, 2)** default averaged **7.31 s**, 0.2945 CLIP target similarity, 0.8100 horizontal/vertical edge ratio and 38.48 dB revisit PSNR. One candidate took 4.43–4.57 s but lost pumpkin structure on `winter_alpine` and `edo_sakura`. Optional **(14, 2)** took **5.83 s** (−20.3% time), with 0.2874 CLIP and 39.19 dB revisit. Select it with `num_steps=14, num_candidates=2` on `WorldEditEngine.edit_object`. | [outputs/wave5/edit_speed_ablation_metrics.json](outputs/wave5/edit_speed_ablation_metrics.json) |
| Wave 7 · fast region editing | `place` / `overlap` took **5.40–5.81 s** (K=1, 16 steps). Building `swap` took **6.68–6.72 s** (Best-of-2, K=2, 14 steps). With Bayer dither blending, increasing masked latent inversion from 0 to 32 steps cut edge MAE from **29.23 → 21.22** on the grass fountain and **19.55 → 14.81** on the pumpkin house. | [Edit timings and inversion ablation](outputs/wave7/region_edit_metrics.json) |
| Wave 7 · post-edit walk and revisit | In **6/6** cases the edit stayed offscreen throughout steps 20–28 and returned to origin at **26.05–50.37 dB** edit-box PSNR. Walks reached **18.9–19.1 FPS** on `original` and **13.5–14.5 FPS** on translated architectures. Peak allocated VRAM was **13.693 GB**. | [Per-case walk and pin traces](outputs/wave7/region_edit_metrics.json) |
| Wave 8 · 5-Metric pixel-art score (Original = 100%) | **Round 2A**, the Wave 8 pairing of the v3.5 translator and crisp decoder, scored **85.72%** on Seen-7, **82.17%** on Legacy Unseen-9 and **83.44%** on the six new Unseen-W8 prompts. | [Round 2A suite means](outputs/wave8/eval_r2_decoder_metrics.json) · [Progression and promotion decisions](REPORT_EVIDENCE_AND_DECISIONS.md#wave-8-update) |
| Wave 9 · 5-Metric pixel-art score (Original = 100%) | With the same v3.5 translator, the native decoder scored **87.04% Seen-7**, **82.69% Legacy Unseen-9** and **84.24% Unseen-W8**, with **M1 = 100.00%** on every suite. | [Wave 9 suite means](outputs/wave9/eval_w9_native128_metrics.json) |
| Wave 9 · live CUDA Graph pixel-art walks | **21.84 FPS** on Original, **16.24–16.25 FPS** on the two seen architectures and **15.06–15.07 FPS** on the three unseen prompts. The same Wave 8 walks reached 18.54, 14.40–14.47 and 13.60–13.62 FPS respectively. | [Wave 9 live engine](outputs/wave9/e2e_metrics_w9.json) · [Wave 8 live engine](outputs/wave8/e2e_metrics_w8.json) |

The OOD benchmark seeds each offline rollout with three reference frames and scores the next 120. Its PSNR pools RGB squared error across frames. Both `wall_ram_sequence` (**35.74 dB**) and `long_random_explore` (**31.77 dB**) recovered 120/120 camera shifts with zero full-delta misses. The other four routes still stall on off-center downward scrolls or in the north corridor at `probe_steps=1`. The throughput benchmark times host-visible engine steps on a GRID A100D-20C and measures JPEG encoding separately.

![Stage 1 odometry ablation on held-out Paper Town trajectories](docs/showcase/hero1_odometry_ablation_q1.jpg)

![Matched town-center views showing translator evolution from v3 through v3.4](docs/showcase/hero2_iterative_evolution_v3_to_v3_4.jpg)

## Project structure

```text
src/
  world_model.py                       SD2 rectified-flow world model
  latent_ncc.py                        Camera and player displacement estimates
  spatial_memory.py                    Canonical memory and architecture-specific edit pins
  pixel_translator.py                  Recurrent text-conditioned architecture translator
  native_pixel_decoder.py              Native-grid pixel-art head and nearest-neighbor display scaling
  object_editor.py                     Prompt parsing, box-guided SAM, RePaint and candidate ranking
  region_edit.py                       Box-guided placement, swaps, overlap and masked latent inversion
  global_restyler.py                   HD surface-medium decoder adaptation
  world_engine.py                      Noise start, walking, translation and edit recall
ui/
  server.py                            FastAPI HTTP and WebSocket endpoints
  index.html                           Interactive walk, edit and style controls
scripts/
  train_stage1_ncc_mem_w6.py           Stage 1 held-out and adversarial OOD promotion gates
  eval_wave4_arch_edit_harmony.py      Seven edit-and-return cases
  eval_wave5_latency_profile.py        Before/after timing, RGB parity and JPEG quality
  eval_wave5_stage1_ood_stress.py      Six offline 120-step trajectories
  eval_wave5_edit_speed_ablation.py    Edit steps and candidate-count sweep
  eval_wave7_region_edit.py            Six region edits, return walks and inversion ablation
tests/                                 Regression tests for memory, pins, caching and releases
  test_latent_ncc.py                   Camera shifts, sprite-core overlap and two-pass memory writes
  test_native_pixel_decoder.py         Grid purity, upsampler bypass, checkpoint dispatch and HD swaps
  test_region_edit.py                  Region footprints, inversion, edit routing and error handling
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

Install the team checkpoint bundles following the release guide. The active Wave 9 pipeline uses the promoted Stage 1 weights at `checkpoints/world_model/world_model_papertown_ncc_mem.pt`, the v3.5 translator at step 55,000 in `checkpoints/pixel_translator_v3_1/translator_best.pt`, and the native decoder at `checkpoints/vae_decoder_pixelart/decoder_strategy_c_native128_fp16.pt`. The engine selects this decoder through `src/paths.py::strategy_c_decoder_path()`. Region editing uses the team SDXL Orthogonal LoRA. [Checkpoint resolution](src/paths.py) · [Decoder path tests](tests/test_strategy_c_paths.py) · [RELEASES.md](RELEASES.md) · [REPRODUCIBILITY.md](REPRODUCIBILITY.md)

Run the unit suite with `python -m pytest -q`. To run the offline OOD and current Fast Region Edit speed evaluations on a configured machine with the Paper Town data and weights, run:

```bash
python scripts/eval_wave5_stage1_ood_stress.py
python scripts/eval_wave5_edit_speed_ablation.py
```

To launch the live UI, run:

```bash
python ui/server.py --host 0.0.0.0 --port 7860 --steps 3
```

Open `http://localhost:7860` for Studio. Choose **More options → Open classic interface** (or `/classic`) to use the previous layout in the same session. Choose **Open Studio** in the classic header to return. At the blue building marked **M**, press **E** at the door to enter the [museum](docs/GALLERY.md). In Studio, presets update the input and **Apply** executes the selected task. For low-latency WebSocket streaming, reset and step encode 4:4:4 Q96 JPEGs on the engine worker and use `ws_per_message_deflate=False`. Walk with WASD or the arrow keys, choose an architecture and surface medium independently, and select a region to edit. Source, training-asset and checkpoint attributions are collected in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

For a local region edit, drag a box, enter the prompt and click **Apply Edit**. Once the log says “Region anchored,” WASD and the arrow keys are available during generation. The edit appears at the selected world location even if you have walked offscreen. Reset discards an unfinished edit from the previous world. Architecture switches and surface-medium changes still run as foreground operations.

Reloading Studio resets the shared world to Paper Town at seed 42, with the original architecture, pixel art and spatial memory enabled. A new tab joins the current world. Moving the camera or switching architecture clears an unsubmitted selection. Draw a new box before applying the edit. The surface medium cache uses architecture, prompt, seed and strength. You can keep walking while **Stop & Save MP4** encodes a recording.
