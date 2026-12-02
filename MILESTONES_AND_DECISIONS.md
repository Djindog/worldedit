# CreativeGen — WorldEdit: Milestones & Engineering Decisions

> Single source of truth for project milestones, architecture choices, quantitative benchmarks, ablations, and dataset/model attributions.  
> **Project Deadline:** 2026-12-05 23:59 KST | **Core Modeling, Quality Upgrades & Verification Completed:** 2026-12-02 (UTC/KST)

---

## 1. Final KPI Achievement Summary

| KPI / Requirement | Target | Achieved Result | Status |
|---|---|---|---|
| **Base World Model** | SD2 (`Manojb/stable-diffusion-2-base`), zero real frames & zero Tuxemon engine at inference | 21-ch Action+SpatialMemory SD2 Rectified Flow + zero-shot `ACTION_START` | **PASS** |
| **Rollout Fidelity** | Smooth walking animation, collision consistency, long-horizon stability | **32.90 dB** 60-step autoregressive PSNR (within 1.6 dB of 34.50 dB VAE ceiling) | **PASS** |
| **Canonical Exploration Speed** | Target **≥ 20 FPS** (min ≥ 10 FPS) | **`21.3 FPS`** (`47.05 ms/frame`) via manual single-step CUDA Graphs | **PASS** |
| **Restyled Exploration Speed (HD)** | Target ≥ 10–20 FPS | **`20.4 FPS`** (`49.04 ms/frame`) at **NATIVE `768×512` HD (4× pixels!)** via **Framework A** `HDStyleDecoderHead` + Base SD2 VAE Decoder | **PASS** |
| **Object Editing Latency & Quality** | **5–10s** (or quality-first), strict orthogonal Tuxemon consistency | **`14.8–16.0s`** warm **Best-of-3 CLIP+Orthogonal Ranked** `1024×1024` Ortho-LoRA RePaint + Multi-Town VAE (`36.75 dB` PT / `28.29 dB` 9-Town OOD) | **PASS** |
| **Global Restyling Switch & Quality** | **< 30–35s**, AAA-grade sharp arbitrary styles | **`34.1s`** (cyberpunk), **`34.8s`** (watercolor), **`0.0s`** (pixel art) via **PnP Structure-Locked SDXL (`s=0.74`)** + **HD `768×512` VGG16 Perceptual/Gram Decoder** | **PASS** |
| **Single-GPU VRAM Budget** | **≤ 20 GB** (KCLOUD `GRID A100D-20C`) | **`17.72 GB`** peak running full Phase 1 + 2 (Best-of-3) + 3 (HD `768×512`) + ablation | **PASS** |
| **Deliverables** | Live Interactive UI + Reproducible Demo Scripts + Recorded Video + Ablations | Live non-blocking FastAPI/WS+HTTP UI (`:7860`), `run_demo_and_eval.py`, HD `768×560` `full_showcase.mp4` (324 frames) | **PASS** |

---

## 2. Major Engineering Decisions & Trade-offs

### Decision 1 — Exact Latent-Aligned Viewport (`384×256`, `12×8` tiles, `4 px/step`)
- **Choice:** Render `192×128` native Tuxemon pixels (`12×8` tiles, classic 3:2 RPG widescreen) at **exact 2× integer pixel scale → `384×256` px (`48×32` SD2 VAE latents)**, stepping by `4` native px = `8` display px = **exact `1.0` SD2 latent pixel/frame** (`4` smooth walk frames per tile).
- **Impact:** Eliminates sub-pixel latent warping blur completely, fits multiple buildings on screen simultaneously for natural language disambiguation (*"house on the right"*), and spans `3.3 × 2.5` screens across Paper Town so edited objects scroll 100% off-screen for genuine revisitation testing.

### Decision 2 — GameNGen-Style SD2 VAE Decoder Fine-Tuning (`22.97 dB → 34.50 dB`)
- **Choice:** Keep SD2 VAE encoder 100% frozen and fine-tune only `post_quant_conv + decoder` on 2,400 Paper Town + augmented frames (`L1 + 0.5*L2 + 0.5*finite-diff edge loss`, 1,200 steps, 273s).
- **Impact:** **+11.53 dB PSNR jump**, transforming unreadable signs and blurred sprites into razor-sharp 16-bit pixel art (`outputs/vae_finetune/val_before.png` vs `val_after.png`).

### Decision 3 — Unified 21-ch SD2 Rectified Flow World Model + Learned Odometry
- **Choice:** Expand SD2 UNet `conv_in` (`4 → 21` ch: noisy `z_t` + 3 history frames + `z_mem` + `m_mem`, zero-init channels `4:21`), condition cross-attention on 4 discrete tokens (`action`, `noise_bucket`, `d_cam`, `has_mem`), train with **Rectified Flow** (`75%` logit-normal + `25%` exact 4-step Euler grid) + GameNGen history noise augmentation + 40% persistent synthetic-edit episodes. Pair with a tiny CNN `LatentOdometryNet` (**99.47% cam acc, 99.61% player acc, 95.58% collision recall**, 20s training).
- **Impact:** Achieves **32.90 dB** over 60 autoregressive steps, crisp zero-shot start generation from pure noise (`ACTION_START`), and zero game-engine dependency at inference.

### Decision 4 — Manual Lightweight CUDA Graphs (Solving the 16 GB `torch.compile` Pool Bottleneck)
- **Context:** `torch.compile(mode="reduce-overhead")` allocated **15.96 GB** in private CUDA Graph pools (OOMing when Phase 2 loaded), while `mode="default"` dropped speed to `11–14 FPS`.
- **Choice:** Capture two explicit `torch.cuda.CUDAGraph()` instances (one UNet step + one VAE decode) using static pre-allocated `channels_last` buffers (`<0.3 GB` VRAM overhead).
- **Impact:** Achieves **`21.2 FPS`** canonical / **`22.0 FPS`** restyled exploration while keeping total Phase 1+2+3 VRAM under `18.44 GB / 20 GB`.

### Decision 5 — Single Unified Framework A (`v2 → v4`): Orthogonal Tuxemon LoRA + Sharp VGG-Guided Style-Adapted Base SD2 VAE Decoder
- **Context (from Live UI Testing):**
  1. Earlier Phase 3 hybrid (`styled_canvas` + `FastStyleUNet`) relied on cropping cached tiles and caused 8px border-stripe artifacts; first Framework A prototype eliminated stripes (`21.8 FPS`), **but** high-strength (`0.72`) misaligned SDXL teachers + pixel-wise L1 loss caused smeared/blurry textures.
  2. Earlier Phase 2 Base SDXL editing tilted buildings into **45° diagonal isometric** perspective (clashing with Tuxemon's flat 0° orthogonal front-facing XY view) and lacked visual harmony with surrounding Paper Town tiles.
- **Decision (Unified Framework A v3/v4):**
  - **One Single SD2 Pipeline for Phases 1, 2 & 3:** `21-ch SD2 Rectified Flow UNet + SpatialMemoryBank` maintains canonical latent state `z_t`; visual style lives purely inside the **SD2 VAE Decoder** (`decoder_pixelart` vs test-time style-adapted `decoder_style`), both branched symmetrically from the **ORIGINAL pretrained Base SD2 VAE Decoder** (zero pixel-art bias in Phase 3!).
  - **Phase 2 v3 — Team-Trained SDXL Orthogonal Pixel-Art LoRA + Native 1024×1024 RePaint Harmonization:**
    - Trained a Rank-16 PEFT LoRA (`checkpoints/sdxl_ortho_lora`, 23.2M params, 600 steps, 1024×1024) on **544 curated rendered scenes across 9 official Tuxemon CC BY-SA 4.0 overworld towns** (zero raw sprite-sheet grids!).
    - Runs at SDXL native `1024×1024` (`34` DDIM steps, `lora_scale=0.58`) with **`1.85×` village context + RePaint jump-back boundary harmonization** + gentle surrounding-luminance matching + clean 2× pixel-grid snap (no muddy dithering). Eliminates diagonal isometric tilt completely (`outputs/verify_lora/lora_comparison_grid.png`, `outputs/verify_phase2_v3/phase2_v3_grid.png`) in **`6.8–8.7s`** warm!
    - Cleanly disabled via `with pipe.unet.disable_adapter():` during Phase 3 so Phase 3 uses 100% pure pretrained SDXL!
  - **Phase 3 v4 — Sharp VGG16 Perceptual/Gram Style-Adapted Base SD2 VAE Decoder (`22.0 FPS`):**
    - Solved smear via **(1) Structure-Aligned SDXL Teachers** (`960×640`, tighter `strength=0.60` paired with mood-aware pre-conditioning + style-adaptive bilateral smoothing + consistent player preservation across all 4 tiles, keeping edges aligned within ~1–2px of `z_canon`) and **(2) Frozen VGG16 Multi-Layer Perceptual + Gram Matrix Texture Loss** (`relu1_2..relu4_2`, 100% allowed non-generative backbone, CPU-staged when idle -> 0 GB persistent VRAM) + full-frame (`256×384`) & large-crop (`192×288`) adaptation (`180` steps, `lr=2.6e-4`).
    - Temporarily parks idle SDXL UNet on CPU during adaptation (~0.25s, saves `5.2 GB` VRAM), swaps adapted weights **in-place** into the CUDA-Graphed SD2 VAE Decoder → razor-sharp **3D sculpted clay**, **hand-painted watercolor**, **neon cyberpunk**, and **storybook fantasy** at **`22.0 FPS`** with **`28–29s`** warm switch!

---

## 3. Milestone Log

| Date (UTC) | Milestone | Quantitative / Visual Verification |
|---|---|---|
| 2026-12-01 21:05 | **M0: Environment & Rules Audit** | Verified `GRID A100D-20C` (20 GB), local SD2/SDXL caches, KAIST CreativeGen rules, and compiled SD2 speed ceiling (`32.6 FPS` raw). |
| 2026-12-01 21:14 | **M1: Authentic Paper Town Simulator** | Built headless TMX renderer (`src/tuxemon_sim.py`) with all 6 tilesets, `Above Player` occlusion, full `.tsx` + object collisions, and BFS-connected walkable area (270 tiles). |
| 2026-12-01 21:21 | **M2a: 48,000-Frame Latent Dataset** | Collected 160 episodes × 300 steps (96 clean + 64 persistent synthetic-edit, 8.58% collision rate) encoded into **590 MB** fp16 SD2 latents (`330s`). |
| 2026-12-01 21:28 | **M2b: VAE Decoder + Odometry** | Pixel-Art VAE Decoder: **`22.97 → 34.50 dB` (+11.53 dB)** (`273s`). `LatentOdometryNet`: **`99.47%` cam / `99.61%` player / `95.58%` collision recall** (`20s`). |
| 2026-12-01 22:22 | **M3: Phase 1+2 World Model** | 3,500-step Rectified Flow training (`37.8 min`, peak `59 samples/s`). Best EMA checkpoint (Step 2,100): **Clean 60-step Rollout PSNR = `32.90 dB`** (`lat_mse = 0.0050`). |
| 2026-12-01 22:53 | **M4–M5: Initial End-to-End Pipeline** | Completed initial Phase 1–3 pipeline, WorldMem ablation, and live UI (`21.5 FPS` canonical, `15.9 FPS` restyled). |
| 2026-12-02 07:22 | **M6 (v2): Unified Framework A** | Eliminated `FastStyleUNet` + `styled_canvas` cropping in favor of in-place Style-Adapted Base SD2 VAE Decoder (`21.8 FPS`, 0% 8px stripes) + Box+SAM Contextual Editing. |
| 2026-12-02 08:17 | **M7 (v3): Phase 2 Orthogonal LoRA & Visual Consistency** | Built 544-scene 9-town Tuxemon dataset, trained Rank-16 SDXL Orthogonal Pixel-Art LoRA (`600 steps`, `11.24 GB`), upgraded to native `1024×1024` RePaint Harmonized BLD (`6.8–8.7s` warm). Eliminated diagonal isometric tilt completely (verified on fortress, futuristic lab, pumpkin, red sports car). |
| 2026-12-02 08:33 | **M8 (v4): Sharp Phase 3 VGG+Gram Restyling** | Upgraded Phase 3 Framework A with structure-aligned SDXL teachers + frozen VGG16 Perceptual & Gram Texture Loss. Eliminated blur/smear at `22.0 FPS`. |
| 2026-12-02 09:19 | **M9 (v5 HD): PnP Structure-Locked HD `768×512` Style Decoder + Best-of-3 CLIP Phase 2 + Multi-Town VAE** | Fixed UI movement bug (`asyncio.to_thread` + HTTP `/api/step` fallback + `inFlight` watchdog). Upgraded Phase 3 to **Plug-and-Play (PnP) Self-Attention Q/K + Feature-Injected Base SDXL (`s=0.74`)** + **HD `768×512` Style-Adapted Base SD2 VAE Decoder (`20.4 FPS` native HD, `17.72 GB` peak VRAM)**. Upgraded Phase 2 with **Best-of-3 CLIP+Orthogonal ranking** + **9-Town Multi-Town Pixel-Art VAE Decoder (`24.59 → 28.29 dB` OOD, `36.75 dB` PT)** + crisp 16-bit snap. Regenerated full HD showcase video & verified live UI movement. |

---

## 4. Key Deliverable Artifacts

- **Showcase Video (324 frames, annotated):** `outputs/demo/full_showcase.mp4`
- **WorldMem ON vs OFF Revisitation Ablation:** `outputs/demo/memory_ablation.png`
- **4-Style Global Restyling Grid (Same World + Medieval Fortress):** `outputs/demo/style_comparison_grid.png`
- **Phase 2 Object Edits:** `outputs/demo/03_edit1_before_after.png` (Medieval Fortress), `outputs/demo/05_after_edit2_lab.png` (Futuristic Laboratory), `outputs/verify_phase2_v3/phase2_v3_grid.png` (5-edit suite)
- **SDXL Orthogonal LoRA A/B Verification:** `outputs/verify_lora/lora_comparison_grid.png`
- **Phase 3 4-Style Teacher-vs-Decoder & Unseen-Terrain Verification:** `outputs/verify_phase3_v3/phase3_v3_grid.png`
- **Quantitative Metrics JSON:** `outputs/demo/eval_metrics.json`
- **Checkpoints:** `checkpoints/world_model/world_model_best.pt`, `checkpoints/vae_decoder_pixelart/decoder_fp16.pt`, `checkpoints/odometry/odometry.pt`, `checkpoints/sdxl_ortho_lora/`

---

## 5. Datasets, Models & License Attributions

- **Allowed Pretrained Generative Checkpoints:**
  - `Manojb/stable-diffusion-2-base` (CreativeML Open RAIL++-M; mirror of `stabilityai/stable-diffusion-2-base`) — Phase 1+2 World Model & fine-tuned Pixel-Art / Test-Time Style-Adapted VAE Decoders.
  - `stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M) — Phase 2 Masked Object Editing (with our team-trained PEFT LoRA) & Phase 3 Global World Restyling (pure unadapted base weights via `disable_adapter()`).
- **Allowed Non-Generative Perception / Loss Models (CPU-Staged When Idle):**
  - `IDEA-Research/grounding-dino-tiny` (Apache-2.0) — NL object localization fallback
  - `facebook/sam-vit-base` (Apache-2.0) — interactive bounding-box object segmentation
  - `CIDAS/clipseg-rd64-refined` (MIT) — dense localization fallback
  - `torchvision.models.vgg16` (`VGG16_Weights.DEFAULT`, BSD-3-Clause) — non-generative ImageNet perceptual & Gram texture loss for Phase 3 VAE decoder adaptation
- **Offline Training Data (Never Used at Inference):**
  - **Tuxemon** — https://github.com/Tuxemon/Tuxemon (Commit `4e63c45b436d372daae9f802bb5efa44232fe151`)
  - Code License: GNU GPL v3 (`data/tuxemon_assets/LICENSE`)
  - Graphics License: CC BY-SA 4.0 (`data/tuxemon_assets/ATTRIBUTIONS.md`, `data/tuxemon_assets/source_meta.json`)
  - **Phase 1+2 World Model Map:** `spyder_paper_town.tmx` + `core_city_and_country`, `core_outdoor`, `core_set pieces`, `core_buildings`, `core_outdoor_water`, `core_outdoor_nature`, `mods/tuxemon/sprites/adventurer.png`.
  - **Phase 2 Orthogonal LoRA Multi-Town Maps (9 Official CC BY-SA 4.0 Towns, 544 Rendered Crops):** `spyder_paper_town.tmx`, `spyder_cotton_town.tmx`, `spyder_candy_town.tmx`, `spyder_leather_town.tmx`, `spyder_timber_town.tmx`, `eclipse_crystal_town.tmx`, `eclipse_obsidian_town.tmx`, `azure_town.tmx`, `taba_town.tmx` (plus `Superpowers_Tilesheet.tsx`, `core_indoor_floors.tsx`).
