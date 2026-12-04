# CreativeGen — WorldEdit: Milestones & Engineering Decisions

> Single source of truth for project milestones, architecture choices, quantitative benchmarks, ablations, and dataset/model attributions.  
> **Project Deadline:** 2026-12-05 23:59 KST | **Core Modeling, Quality Upgrades & Verification Completed:** 2026-12-02 (UTC/KST)

---

## 1. Final KPI Achievement Summary

| KPI / Requirement | Target | Achieved Result | Status |
|---|---|---|---|
| **Base World Model** | SD2 (`Manojb/stable-diffusion-2-base`), zero real frames & zero Tuxemon engine at inference | 21-ch Action+SpatialMemory SD2 Rectified Flow + zero-shot `ACTION_START` | **PASS** |
| **Rollout Fidelity** | Smooth walking animation, collision consistency, long-horizon stability | **39.14 dB** avg 60-step rollout PSNR across **4× Expanded 3-Zone Seamless World** (Paper Town `36.28 dB`, Route 1 `47.82 dB`, Cotton Town `27.39 dB`, 3-Zone Aug `45.07 dB`) | **PASS** |
| **World Scale & Seamlessness** | Continuous open exploration without loading screens or teleports | **40×80 tiles (4.0× area, 1,254 walkable tiles — 4.6× walkable)** seamlessly stitching Paper Town + Route 1 + Cotton Town (`768×512` latent `SpatialMemoryBank`), verified over **352 continuous zero-shot steps** | **PASS** |
| **Canonical Exploration Speed** | Target **≥ 20 FPS** (min ≥ 10 FPS) | **`20.9–22.0 FPS`** (`45.5–47.8 ms/frame`) via manual single-step CUDA Graphs | **PASS** |
| **Restyled Exploration Speed (HD)** | Target ≥ 10–20 FPS | **`20.1–20.3 FPS`** (`49.3–49.8 ms/frame`) at **NATIVE `768×512` HD (4× pixels!)** via **Framework A** residual `HDStyleDecoderHead` + Base SD2 VAE Decoder | **PASS** |
| **Object Editing Latency & Quality** | **5–10 seconds**, strict orthogonal Tuxemon consistency | **`5.5–7.3s`** warm **Best-of-2 DPM++ 2M Karras (`1024px`)** Ortho-LoRA + Shared SAM Encoder + 3-Zone Multi-Town VAE (`34.98 dB` 3-Zone / `29.54 dB` OOD) | **PASS** |
| **Global Restyling Switch & Quality** | **< 30 seconds**, AAA-grade sharp arbitrary styles | **`20.73s`** (cyberpunk), **`22.49s`** (watercolor), **`0.0s`** (pixel art) via **DPM++ PnP SDXL (`s=0.72`)** + **2-Phase Sharp HD `768×512` VGG+Gram Decoder** | **PASS** |
| **World Architecture Redesign (Knob 1)** | True semantic geometry change (houses → stone castles, pagodas, cyber towers) | **WorldEdit v2 Generative Latent Architecture** (`ACTION_SWITCH_THEME` + SD2 OpenCLIP `ThemeConditioner`): **`70–73 ms`** instant 4-step switch (**600× faster** than Decoder-Only, **`41.70 dB`** accuracy), **`20.8 FPS`** live exploration across 4 themes × 3 zones | **PASS** |
| **Structure × Texture Disentanglement** | Independent control of Architecture (Latent Space) vs Surface Medium (HD Decoder) | Full **`4 × 3` Matrix verified** (`Original / Medieval / Edo / Cyberpunk` × `16-bit Pixel Art / HD 768×512 Watercolor / HD 768×512 Clay Diorama`) at **`19.4–21.1 FPS`** (`16.80 GB` peak VRAM) | **PASS** |
| **Dynamic Spatial Memory (WorldMem)** | Smooth non-patchy editing persistence + clean ablation vs RePaint | **WorldMem-2D State-Aware Cross-Attention** (`288` pose-aware tokens) + **Soft Feathered Guidance**: **`29.92 dB`** 56-step off-screen edit persistence at **`21.1 FPS`** (vs `8.70 dB` Cross-Attn-only Conv-UNet ablation) | **PASS** |
| **Single-GPU VRAM Budget** | **≤ 20 GB** (KCLOUD `GRID A100D-20C`) | **`16.80 GB`** peak running full WorldEdit v2 (Phase 1+2+3+4+5) | **PASS** |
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
| 2026-12-02 12:45 | **M10 (v6 Speed & Partial-Box SAM): DPM++ 2M Karras + Dual Point+Box SAM + 2-Phase Sharp HD Style** | Added shared-encoder dual point+box SAM (`_sam_segment_indicated_object`) so partial boxes expand cleanly to the entire semantic object. Switched Phase 2 (`5.5–7.3s` warm, Best-of-2) and Phase 3 (`20.7–22.5s` warm, 2-phase crop+full-frame HD `768×512` polish) to DPM++ 2M Karras + `AdamW(fused=True)`. Moved repo cleanly to `/root/worldedit` with 100% portable `src/paths.py` and full `REPRODUCIBILITY.md`. |
| 2026-12-02 16:30 | **M11 (Phase 4 — 4× Expanded 3-Zone Seamless World): Paper Town + Route 1 + Cotton Town** | Seamlessly stitched `spyder_cotton_town.tmx` (`40×40`) + `spyder_route1.tmx` (`40×20`) + `spyder_paper_town.tmx` (`40×20`) = **`40×80` tiles (`1,254` continuously walkable tiles, 4.6× walkable area)**. Expanded `SpatialMemoryBank` to `768×512` latents. Collected **89,600 frames** (`280×320`, 119 cross-border transitions), polished 3-Zone+9-Town Pixel-Art VAE Decoder (**`30.37 → 34.98 dB` 3-Zone / `28.29 → 29.54 dB` OOD**), retrained `LatentOdometryNet` (**`99.69%` cam / `99.70%` player / `97.66%` collision recall**), and warm-start trained the 21-ch World Model (`8,000` steps → **`39.14 dB`** avg 60-step rollout PSNR). Verified **352-step continuous zero-shot walk** Paper Town → Route 1 → Cotton Town Fountain Plaza (`22.0 FPS`), Cotton Town Phase 2 edit + 48-step revisitation persistence, and Cotton Town HD `768×512` Watercolor exploration (`20.3 FPS`, `16.85 GB` peak VRAM, `outputs/verify_4x_world/3zone_journey_grid.png`). |
| 2026-12-03 01:25 | **M12 (Phase 5 — WorldEdit v2: Generative Multi-Theme Latent Architecture + 2-Knob Disentanglement + WorldMem Cross-Attention)** | Diagnosed why deterministic L1 latent translation averages one-to-many architectural details into blur, and solved it generatively inside the SD2 World Model itself. Generated 3 seam-free 40×80 themed worlds offline via **3-Band MultiDiffusion** (`52.9s`, Medieval / Edo / Cyberpunk), collected **76,800 frames + 480 spatially-aligned switch anchors**, polished 4-theme VAE (`26.90 → 28.96 dB` / OOD `30.31 dB`) & Odometry (`98.0%` cam / `97.9%` pl), and trained **WorldEdit v2** (`10,000` steps, `ThemeConditioner` with frozen SD2 OpenCLIP + `StateAwareMemoryTokenizer` `288` pose-aware Cross-Attention tokens + `ACTION_SWITCH_THEME` → **`41.70 dB`** 4-step switch, **`25.71 dB`** 7-rollout pure Cross-Attn avg). Verified **3 publication-ready ablations**: (1) Decoder-Only (`43.8s`) vs Generative Latent Arch (**`70 ms`**, `20.8 FPS`, `ablation1_decoder_only_vs_generative_arch.png`), (2) **`4×3` Structure × Texture Disentanglement Matrix** (`19.4–20.8 FPS`, `ablation2_2knob_4x3_disentanglement_matrix.png`), and (3) **3-Way Memory Ablation** (`Hard RePaint` vs `Pure CrossAttn Only` (`8.70 dB`, revealing Conv-UNet RoPE-free query limitation) vs `Soft Feathered WorldMem + CrossAttn` (**`29.92 dB`** 56-step recall, `21.1 FPS`, `ablation3_3way_memory_comparison.png`)). Upgraded live UI (`:7860`) with independent Knob 1 (Architecture) + Knob 2 (Surface Style) controls (`16.80 GB` peak VRAM). |
| 2026-12-03 04:49 | **M13 (Open-Vocabulary Prior-to-World Distillation & Option 1 vs Option 2 Ablation + v3 Aesthetic Polish)** | Tested BOTH SD-Prior Open-Vocabulary strategies on 4 challenging prompts (`egypt_desert`, `winter_alpine`, `atlantis_coral`, `medieval_castle` — first 3 100% unseen): **Option 1** (Frozen SD2 UNet Prior + color-stripped 3-ch Structural Bottleneck ControlNet trained `1,000` steps, `10.93 GB` VRAM) vs **Option 2 v3** (Frozen SDXL Prior `1152×896` 1MP panorama with HSV color-neutralized `init_hd` eliminating blue swimming-pool Mart bias → Rank-16 Rectified Flow World-Model LoRA + `Soft WorldMem` panorama anchoring + canonical shadow physics + Paired `768×512` HD Base SD2 VAE Decoder). Option 1 achieved `0.0s` switch at `t=0` (`0.67s`), **but** only `2.5 FPS` walk & autoregressive CFG saturation collapse (`6.91 dB` revisit). Unified `WorldEditEngine` + UI (`:7860`) around **Option 2 v3** ("Prior-to-World Distillation"): **`19.6 FPS` Native HD (`768×512`)** (`50.9–51.2 ms/frame`), **`35.12 dB`** avg warped temporal consistency, **`29.44 dB`** avg revisit PSNR across ALL 4 prompts (`egypt 31.15`, `winter_alpine 27.17`, `atlantis 31.39`, `medieval 28.06`, **`15.65 GB`** peak VRAM, **`~78.6 ms`** warm switch), verified end-to-end live over HTTP (`POST /api/arch("설원 알프스 마을")` `19.5 FPS` cold -> `original` -> `2.4s` cached reuse), complete with Before/After aesthetic polish grid (`opt2_v1_vs_v2_aesthetic_polish.png`) & 218-frame HD showcase (`open_vocab_hd_showcase.mp4`). |
| 2026-12-03 17:58 | **M14 · Strategy C live integration** | The [engine](src/world_engine.py) and [interactive UI](ui/index.html) expose recurrent open-vocabulary architecture translation over canonical Paper Town physics and a separate HD surface decoder. Canonical 22.639 FPS, seen 16.553–16.609 FPS, unseen 15.406–15.410 FPS and native HD 14.370–21.051 FPS. First-use switches took 257.529–266.985 ms and cached-text switches took 69.784–79.429 ms. The object edit took 9.333 s. The run reached 13.7017 GB peak allocated VRAM (19.0673 GB reserved) and recorded 224 frames. [Metrics](outputs/strategy_c/e2e_metrics.json) · [Matrix](docs/showcase/strategy_c_4x3_disentanglement.jpg) · [Showcase video](outputs/strategy_c/worldedit_v3_strategy_c_showcase.mp4) |

---

## 4. Key Deliverable Artifacts

- **Open-Vocabulary Prior-to-World Distillation & Option 1 vs Option 2 Ablation:**
  - `outputs/open_vocab_eval/option1_vs_option2_comparison.png` & `comparison_metrics.json` — Side-by-side comparison across 3 unseen Open-Vocab prompts (`egypt_desert`, `winter_alpine`, `atlantis_coral`) + `medieval_castle`
  - `outputs/open_vocab_eval/opt2_summary_grid.png` & `opt2_v1_vs_v2_aesthetic_polish.png` — Native HD `768×512` rollouts (`19.6 FPS`, `29.44 dB` revisit / `35.12 dB` warped consistency) & v1→v3 Before/After polish
  - `outputs/open_vocab_eval/open_vocab_hd_showcase.mp4` (`218` HD frames)
  - Retained Option 1 Ablation Checkpoint: `checkpoints/option1_controlnet/controlnet_fp16.pt`

- **Phase 5 (`WorldEdit v2`) Ablations & Showcase:**
  - `outputs/ablations/ablation1_decoder_only_vs_generative_arch.png` — Baseline Decoder-Only (`43.8s`) vs Generative Latent Architecture (`70 ms`, **600× faster**, `20.8 FPS`)
  - `outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png` — Full `4 × 3` Structure × Texture Disentanglement Matrix (`Original / Medieval / Edo / Cyberpunk` × `Pixel Art / HD Watercolor / HD Clay Diorama`)
  - `outputs/ablations/ablation3_3way_memory_comparison.png` & `ablation3_3way_metrics.json` — 3-Way Memory Ablation (`Hard RePaint` vs `CrossAttn Only` vs `Soft Feathered WorldMem`, `29.92 dB` 56-step revisit recall at `21.1 FPS`)
  - `outputs/ablations/worldedit_v2_showcase.mp4` (`222` HD frames) & `outputs/ablations/phase5_ablation_metrics.json`
- **Phase 4 (4× Expanded 3-Zone Seamless World):**
  - `outputs/verify_4x_world/3zone_journey_grid.png` & `outputs/verify_4x_world/3zone_journey.mp4` (352 continuous zero-shot steps Paper Town → Route 1 → Cotton Town Fountain Plaza)
- **Phase 1–3 Classic Showcase & Unit Verifications:**
  - `outputs/demo/full_showcase.mp4` (`324` HD frames), `outputs/demo/memory_ablation.png`, `outputs/demo/style_comparison_grid.png`, `outputs/demo/eval_metrics.json`
  - `outputs/verify_lora/lora_comparison_grid.png`, `outputs/verify_phase2_v3/phase2_v3_grid.png`, `outputs/verify_phase3_v3/phase3_v3_grid.png`
- **Active & Archived Checkpoints (for Reproducible Ablations):**
  - Active v2: `checkpoints/world_model/world_model_worldmem_v2.pt`, `checkpoints/world_model/theme_clip_cache.pt`, `checkpoints/vae_decoder_pixelart/decoder_fp16.pt`, `checkpoints/odometry/odometry.pt`, `checkpoints/sdxl_ortho_lora/`
  - Archived v1 Baselines: `world_model_3zone_repaint_v1.pt`, `world_model_papertown_v1.pt`, `odometry_3zone_v1.pt`, `odometry_papertown_v1.pt`, `decoder_fp16_3zone_v1.pt`, `decoder_fp16_papertown_only.pt`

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

## M15 · Wave 1 Iterative Improvements (Phases A, B, C & Translator v3.1)

- **Phase A.** The UI server sends `Cache-Control: no-store, no-cache, must-revalidate`. The architecture label (`#archVal`) truncates at 280 px with an ellipsis and exposes the full prompt in a tooltip. Dual-stream generation restores Stage 1 canonical movement and memory (`canon_mem`). Stage 2 selects `cfg18_3step` for unseen walks, averaging 12.91 FPS. [Server](ui/server.py) · [UI](ui/index.html) · [Phase A sweep](outputs/strategy_c/phase_a_metrics.json)
- **Phase B.** Latent NCC scored 100% on ground-truth camera shifts (240/240), wall collisions (10/10) and border movements (36/36). The zero-odometry checkpoint `world_model_papertown_ncc_mem.pt` reached 28.89 dB and 60/60 correct camera shifts on episode 94. The four-episode mean was 19.17 dB. On episode 92, the camera stalled as scrolling began at t=16 and was still stationary at t=19, yielding only 20/60 correct shifts. Keep `canon_mem` as the live default and queue the stall fix for Wave 2. [NCC implementation](src/latent_ncc.py) · [Stage 1 evaluation](outputs/strategy_c/stage1_ncc_mem_eval.json)
- **Phase C.** The clean green-grass Edo map matches `edo_cand_102`. The new shard adds 448 atomic snow, desert, underwater and material pairs with zero held-out caption matches. At step 35,000, the translator reached 32.71 dB mean seen PSNR. Clean Edo improved by about 13 dB from the smoke run (11.54 dB at CFG 1.0) to final validation (24.54 dB at CFG 1.8). At matched CFG 1.8 the smoke score was 11.64 dB. Keep `decoder_strategy_c_fp16.pt` for its 30.61 dB nine-town OOD holdout score, compared with 29.80 dB after tuning. [Pair generator](scripts/generate_strategy_c_primitive_pairs.py) · [Final validation](outputs/strategy_c_v3_1/translator_train_log.json) · [Decoder comparison](outputs/strategy_c_v3_1/vae_holdout_compare.json)
- **Step 4.** Reducing unseen switch CFG from 2.5 to 1.8 nearly halved mean t=0 extreme-pixel clipping (34.1% to 18.3%). Evaluation covered 17 town-center prompts, end-to-end pixel-art and HD walks with an edit revisit, and seven 60-step noise-start walks. All seven pytest tests passed. [CFG sweep](outputs/strategy_c_v3_1/switch_cfg_metrics.json) · [Results and galleries](REPORT_EVIDENCE_AND_DECISIONS.md#wave-1-update-strategy-c-v31--phase-abc)
- **Wave 2 · QA Gate #5.** Remove green-grass leakage in desert scenes, make the blossoms visible in `cyber_sakura`, and increase vivid lava contrast in `medieval_lava`. Fix the episode 92 boundary-scroll stall, clarify the HD Watercolor player silhouette, and improve Phase 2 edited-object visibility after revisit.

## M16 · Wave 2 Iterative Improvements: Phase 2 Edit Preservation, True Zero-Odometry NCC Stage 1, Translator v3.2 & 120-Step Stress

- **Keep feathered edit-pin guidance.** Mean edit-to-revisit PSNR rose from 19.73 to 34.07 dB and canonical fidelity at edit time from 10.27 to 22.30 dB. Walk time fell 0.58% with zero measured FPS penalty. [Edit comparisons](docs/showcase/wave2_edit_visibility.jpg)
- **Promote `ncc_no_odom` to the Strategy C default.** Stage 1 uses no `odometry.pt` at inference. Mean rollout PSNR improved from 19.17 to 33.28 dB, with 238/240 correct camera shifts (99.17%), 9/10 detected collisions (90%), 40.08 dB on episode 92 and 18.42 FPS for canonical output. [Episode results](outputs/wave2/stage1_ncc_mem_w2_eval.json)
- **Adopt translator v3.2 at step 38,500.** The 144-pair `shard2_polish` lifted mean seen PSNR from 32.71 to 33.53 dB, Edo at CFG 1.0 from 24.42 to 26.95 dB and unseen edge cosine from 0.419 to 0.444. Medieval Lava gained vivid lava and Egypt Pyramid showed sand. Reusing the translator checkpoint path added 0 GB of checkpoint storage. [Validation](outputs/strategy_c_v3_2/translator_train_log.json)
- **Accept the Wave 2 integration results.** All seven 120-step stress walks covered 100 unique camera positions with four detected wall collisions apiece. Visual QA found no smearing or player loss in sampled frames. Town-center evaluation covered 17 prompts, the E2E showcase contained 224 frames, and 14/14 tests passed on the Wave 2 checkout. [Results and galleries](REPORT_EVIDENCE_AND_DECISIONS.md#wave-2-update)
- **Carry QA Gate #4 forward to Wave 3.** Strengthen Cyber Sakura’s pink blossoms, clear Egypt Pyramid’s light green north-lawn patches, improve unseen NCC walk speed (11.4–11.6 FPS versus roughly 13.0 FPS on the earlier canonical-memory walk), and fix the missed collision at episode 95, t=40. [Stress sheet](docs/showcase/wave2_120step_stress.jpg) · [Collision trace](outputs/wave2/stage1_ncc_mem_w2_eval.json)

## M17 · Wave 3 Iterative Improvements: Walk-Step Recovery, Multi-Seed Robustness, Honest Compositional Ablation, Translator v3.3 & Hero Showcase

- **Keep Stage 1 at `gen=3`.** Reject `gen=2` at 30.38 dB and 94.58% camera accuracy. Three steps retained 33.28 dB, 99.17% camera accuracy and 90% collision accuracy. At episode 95, t=40, camera gain near 0.47 produced a false movement delta of `(1,0,1,0)` into the wall. [Stage 1 audit](outputs/wave3/speed_quality_metrics.json)
- **Recover walk speed with `walk_steps=2`.** The translator uses `num_steps = 4 if previous is None else 2`. Mean unseen walk speed rose from 11.58 to 13.21 FPS in the sweep. All 20/20 walks across seeds [0, 7, 42, 99, 123] and four themes completed, with zero visibly garbled t=0 starts, 11.50–18.56 FPS and 53–56 unique poses. [Engine](src/world_engine.py) · [Five-seed walks](outputs/wave3/multiseed_metrics.json)
- **Reject compositional CFG mixing.** Across six compositional prompts, Composable-Switch lost 3.64 dB of revisit PSNR (22.04 → 18.41 dB). Composable-Walk lifted `min_CLIP_AB` from 0.1659 to 0.1686, but QA Gate #2 found a pastel/gray haze that reduced contrast. [Ablation script](scripts/eval_wave3_compositional_guidance.py) · [Six-prompt results](outputs/wave3/compositional_guidance_metrics.json)
- **Adopt translator v3.3 at step 41,500.** The 64 north-yard and tree-dense pairs in `shard3_polish` split evenly between Desert Tree-Yard and Sakura Canopy (32 each), bringing four shards to 1,936 pairs with zero held-out leaks. Resuming from step 38,500 raised mean seen validation PSNR from 33.53 to 34.031 dB and mean unseen edge cosine from 0.444 to 0.481, with 0 GB net checkpoint growth. On the matched v3 → v3.3 town-center walk, `edo_sakura` gained 16.65 dB (11.97 → 28.62 dB). [Shard audit](scripts/generate_strategy_c_shard3_tree_polish.py) · [Validation](outputs/strategy_c_v3_3/translator_train_log.json) · [Matched frames](docs/showcase/hero2_iterative_evolution_v3_to_v3_3.jpg)
- **Accept the integration results.** The 17-prompt town-center walk averaged 29.82 dB against ground truth at 11.52 FPS for eight seen themes and 23.56 dB warped temporal PSNR at 10.22 FPS for nine unseen prompts. The 224-frame E2E showcase reached 13.344–13.350 FPS for unseen pixel art and 12.364–12.474 FPS for unseen HD, with 13.698 GB peak allocated VRAM. The pumpkin edit returned at 38.15 dB after nine offscreen frames with 21/21 pinned cells preserved. Each of seven 120-step walks covered 100 unique poses with four NCC stops, at 13.210–13.246 FPS unseen and 18.555 FPS original. Three publication figures cover the [odometry ablation](docs/showcase/hero1_odometry_ablation_q1.jpg), [translator evolution](docs/showcase/hero2_iterative_evolution_v3_to_v3_3.jpg) and [four-axis showcase](docs/showcase/hero3_unified_4axis_showcase.jpg).

**Wave 4 · QA Gate #4 Targets.**

1. Clear the remaining north/south green grass patches visible at t=28 in Egypt Pyramid, Snowy Edo and Underwater Roman. Remove Winter Alpine’s thin black sign sliver at t=0 and t=56, and strengthen the faint blossoms in Cyber Sakura and Edo Sakura.
2. Raise `ncc_no_odom` wall collision accuracy from 9/10 to 10/10 by resolving episode 95 at t=40.
3. Preserve architectural theme around `edit_object`. In Hero 3 the right-hand Chinese Imperial building takes on purple-blue canonical walls around the pumpkin box. Inspect how the canonical and translated edit pins interact.
4. HD Watercolor player silhouette sharpness remains a separate Phase 3 target owned by the [global restyler](src/global_restyler.py).
