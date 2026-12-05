# Astra Continuity Handoff (`gpt-6.2-astra`)

Last updated: `2026-12-05` · Baseline commit prior to doc sync: [`0fcaaa0`](../scripts/fix_stage1_start_frame.py)

This document preserves runtime state, technical decisions, verified baselines, and **already-tested dead ends** from prior engineering sessions so future Astra sessions can continue at full rigor without repeating failed experiments.

---

## 1. Current Deployed Snapshot

### Gallery World integration

The M doorway connects the town to the separate gallery-world v0.2.2 checkpoint. Use E at the door, F at a frame, and walk down from the rug to return. The nine work plaques and four journey frames use English text. Room-boundary assist defaults off. The optional gallery-only demo guard uses authored geometry. See the [museum guide](GALLERY.md) for setup and measured limits.


### Active Runtime Stack & Artifacts (`0fcaaa0`)
| Component | Active Artifact / Entrypoint | Exact Size / Hash / Notes |
|---|---|---|
| **Stage 1 World Model** (`ncc_no_odom`) | `checkpoints/world_model/world_model_papertown_ncc_mem.pt` | `1,732,153,450` B · SHA-256 `8493a005b54ce4a10153ac99eb5eadeb38b33dea3009843f9106fdbe0b080b5b` (M26 EMA step 500, built on M25 Run 4 EMA step 1250 `ad671072...`) |
| **Stage 2 Translator** (v3.5) | `checkpoints/pixel_translator_v3_1/translator_best.pt` | `1,732,142,194` B · Resolved via `src/paths.py::strategy_c_translator_path()` |
| **Pixel-Art Decoder** (Wave 9 Native 128×192) | `checkpoints/vae_decoder_pixelart/decoder_strategy_c_native128_fp16.pt` | `99,481,850` B · Resolved via `src/paths.py::strategy_c_decoder_path()` (fallback `decoder_strategy_c_w8_fp16.pt`) |
| **North-Exit Shard** (leak-audited) | `data/papertown_dataset/north_border_exit_shard.npz` | `97,134,100` B · `(64, 123, 4, 32, 48)` `float16` · SHA-256 `aece6800f1481df5f56437e3a95d68eb88afb275195c90c407d9967728deb7f4` (`leak_audit_passed: true`) |
| **Live UI Daemon** (`:7860`) | `ui/server.py --port 7860` (`ui/index.html`) | CUDA Graphs enabled · `original` + Strategy C themes + Region/Object edits + global style |

### Current Verified Baselines (After M26 Promotion)
| Suite | Key Metrics | Evidence File |
|---|---|---|
| **24-Seed `ACTION_START` (`steps=6`)** | `seed=42`: **52.99 dB**, `seed=11`: **51.84 dB**, Min: **46.67 dB**, Mean: **51.15 dB** (24/24 canonical `(224, 144)`, single `M` sign) | `outputs/stage1_north_fix/stage1_start_fix_eval.json` |
| **Held-Out (`ep 92..95`, 60 steps each)** | Mean RGB PSNR: **34.51 dB** (`33.18 / 39.45 / 31.17 / 34.26`), Camera: **240/240**, Collision: **10/10**, `ep95_t40`: exact `(0,0,0,0)` | `outputs/stage1_north_fix/stage1_start_fix_eval.json` |
| **720-Step OOD Stress (6 routes × 120)** | Pooled PSNR: **21.81 dB** (Wave 6 was `14.42`), Camera: **703/720 (97.6%)**, Border moves: **144/174 (82.8%)**, Collision: **43/53** (`wall_ram_sequence` `35.37 dB` 24/24, `long_random_explore` `32.21 dB` 120/120, `border_corners_loop` `21.93 dB`, `double_figure_eight` `25.11 dB`, `pond_fence_gauntlet` `20.14 dB`, `zigzag_obstacles` `17.10 dB`) | `outputs/stage1_north_fix/stage1_start_fix_eval.json` |
| **Live 9-Route Verification** | **9/9 PASS**: 5/5 north (`U35+D35` seeds `42/2/123`, `idle3`, `l4_r4`) reach `346` & return `371–372`; west/east/south pass; roof collision `U16+L16+D10` blocked at `[224, 352]` | `outputs/stage1_north_fix/stage1_start_fix_eval.json` |
| **Live `:7860` HTTP Throughput** | `original`: **21.6 FPS** (`46.3 ms/step`), `edo_sakura`: **21.8 FPS** (`46.0 ms/step`, `0.27s` switch); both complete `U35+D35` `[232,368] -> 346 -> [232,371]` | Live HTTP audit (`2026-12-05`) |
| **Fast Region Edit Audit (13 cases)** | All `red car` wide (`80×36`, `96×40`, `104×40`), tall (`38×76`), square (`56×48`), `winter_alpine`, props & swaps clean; box revisit `22.17–37.08 dB` | `outputs/region_edit_audit/audit_metrics.json` |
| **Offline Test Suite** | **`pytest -q`: 168 passed** | `tests/` |

### Codebase Role Map
- **Core Runtime & Memory:** `src/world_engine.py`, `src/world_model.py`, `src/latent_ncc.py`, `src/spatial_memory.py`, `src/paths.py`, `src/tuxemon_sim.py` (offline eval/data generation ONLY; never call at inference!)
- **Translation & Rendering:** `src/pixel_translator.py`, `src/native_pixel_decoder.py`, `src/global_restyler.py` (protected), `src/open_vocab_arch.py`
- **Editing:**
  - **Fast Region Edit (`src/region_edit.py`):** Used when a bounding box is provided (`edit_mode="auto"`/`"region"`, `region:` prefix). Runs SDXL inpainting + latent inversion (~8–12s) and pins the edit into spatial memory without touching `src/object_editor.py`.
  - **Full Object Edit (`src/object_editor.py`, protected):** Used for text-only global/semantic edits without a box (Grounded-SAM localization + 2×20 Best-of-2 HQ pass, or `hq:` / `object:` prefix).
- **UI & Server:** `ui/server.py`, `ui/index.html` (`resolve_edit_request`, `/api/reset`, `/api/step`, `/api/edit`, `/api/arch`, `/api/style`).
- **Recent Scripts Added (`8a657f1`..`0fcaaa0`):**
  - `scripts/eval_region_edit_audit.py` — 13-case visual & metric audit for Fast Region Edit (`outputs/region_edit_audit/`).
  - `scripts/generate_stage1_north_exit_shard.py` — Leak-free 64-ep Paper Town north-exit + border shard generator & 198-tape 16-mer auditor.
  - `scripts/train_stage1_north_exit.py` — Stage 1 north-exit continuation + 13-gate atomic promoter (`outputs/stage1_north_fix/stage1_north_fix_eval.json`).
  - `scripts/fix_stage1_start_frame.py` — Replay-anchored unimodal `ACTION_START` polish + 17-gate atomic promoter (`outputs/stage1_north_fix/stage1_start_fix_eval.json`).
- **Note on External Untracked Files:** `scripts/eval_architecture_methods.py` and `scripts/eval_stage1_pose_source.py` were created outside this task sequence in the shared workspace. Do not stage, modify, or delete them unless the user instructs.

---

## 2. Summary of Recent Decisions (`M24`–`M26`)

1. **Fast Region Edit Hardening (`src/region_edit.py`, commit `8a657f1`):**
   - **Grey-box bug fix & building/prop separation:** `_is_building_edit()` keeps wide vehicle boxes (`80×36`, `96×40`, `104×40`) in prop mode (`small=True`) and suppresses `plain grey box, blank rectangular block`.
   - **0°/90° prop alignment & road swap guard:** `_AXIS_ALIGNED_PROPS` snaps nearly-square prop boxes (e.g., `56×48`) onto `wide`/`tall` axes cleanly; `_auto_swap_should_place()` demotes road props falsely flagged as `swap` next to curbs/buildings back to `place`.
   - **Anti-box-clipping (`sdxl_core` vs `keep`):** Insets the SDXL generation core by 1 px on `place`/`overlap` props (`min >= 24 px`) while preserving full `alpha = 1.0` over `core + 3 px` (`keep`), eliminating cropped car bumpers/hoods while keeping full `ring_px=6` dilation on building `swap` edits.
   - **2-Stage Candidate Ranker (`K=4`):** Stage 1 filters grey/empty boxes via CLIP gate (`>= best_sem - 0.035`); Stage 2 scores edge orthogonality, CLIP view alignment, foreground PCA `tilt_err`, `clip_ratio`, and `diag_asym`.

2. **Stage 1 North-Border Deadlock Fix (`0fcaaa0`, M25):**
   - **Paper Town Geometry (Offline Reference Only):** Map `640×320` native (`4 px = 1 latent step`), viewport `192×128`, `ymax=192`, canonical spawn `(224, 144)` (`cam=(136, 88)`, 22 steps from north clamp `cy=0` at UI `cam_y=346`). At `cy=0`, all 15 walkable columns (`96, 192..240, 528`) have open southward tiles (`x=528` dead-ends slightly south at `y=64`, so deep `y=16` circuits exclude `x=528`).
   - **Fix:** Generated 64 leak-free episodes targeting north exits across `x=96` and `192..240` with varied `(8,9,10)/(9,9,10)/(9,10,10)/(10,10,10)` histories (vs 13.5:1 stationary imbalance before). Fine-tuned in `FP16 + GradScaler` (`archive 50% / border 15% / north 35%`, `is_exit=24 / collided=8 / stationary=4`, `ema_alpha=0.01`) and promoted Step 1,250 EMA.

3. **Replay-Anchored Unimodal `ACTION_START` Polish (`0fcaaa0`, M26):**
   - **Problem:** Even after north-fix promoted cleanly, `ep 0..23` in `meta.npz` trained `ACTION_START (5)` on **9 distinct `(x, y)` spawns** (`208/224/240 × 128/144/160`). Noise seeds straddling mode boundaries (notably default UI `seed=42` and `seed=11`) spliced adjacent layouts into **two `M` signs** and two flowers.
   - **Fix:** Trained `620` steps combining `START_BATCH=3` on canonical `(224, 144)` (`latents[14, 0]`, 2 discrete `{1/6..1.0}` + 1 continuous `t ∈ [0.02, 0.98]`) with `REPLAY_BATCH=13` (`archive 55% / border 15% / north 30%`, `START_GIVEN_DROP=0.0` to remove 9-mode start pressure), differential LRs (`action_emb=1.5e-4`, `other=5.0e-6`), `EMA_ALPHA=0.04`. Step 500 EMA passed all 17 gates (`24/24` seeds `46.67–52.99 dB`).

---

## 3. Proven Dead Ends & Anti-Patterns (Do NOT Repeat)

1. **Shifted-Memory Forced Fallback in `src/latent_ncc.py` (ABANDONED):**
   - Forcing `memory` query at `cam_y + 1` whenever `delta == (0,0,0,0) & vy == 10 & edge_v > 0.5` unstuck `U35+D35` in 1 frame, **but caused `U16+L16+D10` to walk straight through the northwest house roof (`cam_y: 352 -> 362`)**. Never override stationary predictions heuristically.
2. **Stage 1 Continuation Precision & Pool Weighting Traps:**
   - Switching Stage 1 continuation from `FP16 + GradScaler` (`train_stage1_north_exit.py`) to `BF16` dropped `ep 93` (`41.1 -> 40.2 dB`) and `wall_ram` (`35.5 -> 35.0 dB`).
   - Narrowing `is_exit` exclusively to `cy_prev in (0, 4, 8)` with `collided=10` caused a false wall-collision stalling UP movement at `cam_y=352` and regressed OOD border moves (`100–102/174` vs `143/174`).
   - Increasing non-scrolling `stationary` transition weight from `4 -> 6` diluted collisions across thousands of archive frames and broke `ep 95 t=40`. Keep Stage 1 replay anchored at `collided=8 / stationary=4` with broad border exits.
3. **Physically Impossible Live Check Bounds:**
   - Walking `U4+L45` from `(224, 144)` hits the west pond shoreline at `x=44` (`vx=11`), never `vx <= 5`. Use physically reachable `min_vx <= 16` (`west_u4_l45_r45`).
4. **Partial Workarounds for `ACTION_START` Mode Splicing:**
   - Updating only `action_emb.weight[5]` (1,024 floats with frozen `LayerNorm` + UNet) improved `seed=42` (`17.86 -> 27.84 dB`) but left `seed=11` garbled (`16.34 dB`, `min_24=15.70 dB`).
   - Raising inference `reset()` Euler steps from `6 -> 12/16` fixed `seed=42` (`47.5 dB`) & `seed=11` (`44.8 dB`), **but still left 7–8 of 24 seeds spliced** (e.g., `seed=10` at `19.38 dB` still showed double `M` signs). Unimodal replay-anchored training is the real fix.
5. **5 Pixel-Art Metrics Over-Optimization (Edo Theme Lesson):**
   - The user observed that `edo_sakura` / Edo-period outputs looked more authentically Edo *before* heavy optimization of the 5 pixel-art metrics, even while those metrics noticeably improved several other cases (possible reward-hacking effect). Always check cultural/semantic authenticity visually, not just metric scores.

---

## 4. Open Threads & Potential Next Work
- **Edo Period Identity vs 5 Pixel-Art Metrics Analysis:** Investigate why optimizing the 5 pixel-art metrics drifted `edo_sakura` away from classic Edo period visual cues and how to preserve architectural identity without losing pixel crispness.
- **Stage 1 Remaining Hard OOD Edges:** `zigzag_obstacles` (`17.10 dB`, `5/11` collisions) and `border_corners_loop` collisions (`1/3`) have headroom if further OOD hardening is requested.
- **Multi-Edit / Long-Horizon Region Edit:** Extreme aspect ratios, multi-object placement spacing, and faster candidate throughput (`~11–12s` currently at `K=4` for oriented wide/tall props).

---

## 5. Copy-Paste Verification Playbook

```bash
# 0. Standard environment
export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1
cd /root/creativegen/worldedit

# 1. Offline unit tests (168 passed expected)
/root/creativegen/.venv/bin/pytest -q

# 2. Check GPU before stopping/starting server or running GPU scripts
nvidia-smi --query-gpu=index,pid,memory.used,memory.free --format=csv,noheader
df -h /root/creativegen/worldedit

# 3. Start :7860 live UI daemon (runs ~16.2 GiB VRAM; stop before any GPU train/eval!)
exec /root/creativegen/.venv/bin/python ui/server.py --port 7860
```

Live HTTP smoke check against running `http://127.0.0.1:7860`:
1. `POST /api/reset` `{"seed": 42, "use_memory": true}` -> visually verify rendered `M` sign is single (1 sign, 1 flower).
2. `POST /api/step` `{"action": 1}` × 35 (`min cam_pos[1] <= 347`), then `{"action": 2}` × 35 (`final cam_pos[1] >= 368`, ~21+ FPS).
3. Roof collision safety: `reset(42)` -> `UP(1)` × 16 -> `LEFT(3)` × 16 -> `DOWN(2)` × 10 -> `cam_pos[1] <= 355`.
4. `POST /api/arch` `{"prompt": "edo_sakura", "seed": 42}` -> `reset(42)` -> `UP` × 35 -> `DOWN` × 35 (`cam_pos[1] >= 368`), then restore `{"prompt": "original", "seed": 42}` + `reset(42)`.
