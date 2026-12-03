# CreativeGen — Editable World Model (`WorldEdit v2`)

An interactive, persistent, object-editable, **architecturally transformable**, and globally restylable **SD2-based generative world model** spanning a **4× expanded 3-zone seamless world** (`Paper Town → Route 1 → Cotton Town`, `40×80` tiles), built for **KAIST AIC313/CS378 CreativeGen Challenge (Fall 2026)**.

> See [MILESTONES_AND_DECISIONS.md](MILESTONES_AND_DECISIONS.md) for the complete engineering decision log, benchmarks, and milestone progression (M0–M12).

---

## Core Capabilities & Recorded Results (Single A100-20C 20 GB GPU)

1. **4× Expanded 3-Zone Seamless World & WorldMem Cross-Attention (`WorldEdit v2`):**
   21-channel SD2 Rectified Flow world model upgraded with **WorldMem-2D State-Aware Cross-Attention** (`288` pose-indexed memory tokens over `K=3` retrieved memory units + `Soft WorldMem` 3×3 feathered boundary guidance), **OpenCLIP `ThemeConditioner`** (`2` tokens), and 4-theme `LatentOdometryNet`. Sessions start purely from Gaussian noise with empty memory (`ZERO` Tuxemon frames/maps at inference), walking seamlessly across all 3 zones at **`20.8–21.1 FPS`** (`16.80 GB` peak VRAM).
2. **2-Knob Disentangled World Redesign (Structure vs. Surface Texture):**
   - **Knob 1 — World Architecture (`ACTION_SWITCH_THEME`, `~70 ms`):** Generatively transforms actual building geometry, roofs, turrets, pagodas, skyscrapers, and roads directly inside the SD2 latent world model (`Original Modern ↔ Medieval Castle Kingdom ↔ Ancient Edo Town ↔ Cyberpunk Megacity`, `41.70 dB` 4-step cross-theme PSNR, **600× faster** than decoder-only restyling). Supports natural-language English & Korean prompts.
   - **Knob 2 — Surface Texture / Medium (`HD 768×512`, `~20 FPS`):** Structure-locked SDXL PnP teacher views + VGG16 perceptual/Gram adaptation of the base SD2 VAE decoder with a `768×512` HD head, orthogonally composable on top of *any* Knob 1 architecture (`4 × 3 = 12` disentangled combinations verified in `outputs/ablations/ablation2_2knob_4x3_disentanglement_matrix.png`).
3. **Persistent Object Editing (`~6.9 s` warm, `29.92 dB` revisit persistence):**
   Dual Point/Box SAM (or GroundingDINO) localization + Best-of-2 `1024px` team-trained SDXL Orthogonal Pixel-Art LoRA + `Soft WorldMem` persistence across long off-screen exploration loops (`21.1 FPS`, smooth border harmonization).

**Key Recorded Benchmarks:**
- **Canonical Exploration (`384×256`):** `20.8–21.1 FPS` (`~47–48 ms/step`) across all 4 architectures & 3 zones
- **HD Restyled Exploration (`768×512`):** `19.4–20.4 FPS` (`~49–51 ms/step`)
- **Knob 1 Architecture Transform:** **`0.070–0.074 s`** (4-step Rectified Flow `ACTION_SWITCH_THEME`)
- **Phase 2 Object Edit (Warm):** **`6.86–6.89 s`**, revisit edit-box PSNR **`29.92 dB`** (`Soft WorldMem` vs. `8.70 dB` Conv-UNet Cross-Attn only)
- **Knob 2 HD Style Switch (Warm):** **`20.99–22.82 s`** (cached per `arch::style`, `0.0 s` reuse/reset)
- **Peak GPU VRAM (Full Engine):** **`16.80–16.85 GB`** on a single `20 GB` A100-20C

---

## Project Structure

```text
worldedit/
├── spec.md                              # Project specification
├── MILESTONES_AND_DECISIONS.md          # Single readable engineering & milestone log
├── README.md                            # Setup & reproduction guide
├── REPRODUCIBILITY.md                   # Complete newcomer reproducibility guide
├── requirements.txt                     # Pinned direct dependencies (CUDA 12.4)
├── RELEASES.md                          # Checkpoint packaging and installation
├── src/
│   ├── paths.py                         # Portable project/model locations
│   ├── tuxemon_sim.py                   # Offline Paper Town TMX renderer (training data ONLY)
│   ├── spatial_memory.py                # Self-generated 2D Spatial Memory Bank (WorldMem)
│   ├── odometry.py                      # Engine-free learned camera/player/collision predictor
│   ├── world_model.py                   # 21-ch SD2 Rectified Flow World Model
│   ├── object_editor.py                 # Phase 2 Box+SAM / NL localizer + 1024px Ortho-LoRA RePaint editor
│   ├── global_restyler.py               # Phase 3 Framework A: VGG+Gram Style-Adapted Base SD2 VAE Decoder
│   └── world_engine.py                  # Unified engine-free inference pipeline (Phases 1-3)
├── scripts/
│   ├── checkpoints.py                   # Build / verify / install Release assets
│   ├── download_pretrained.py           # Fetch pinned SD2 and SDXL components
│   ├── collect_data.py                  # Collect 48k frames (clean + synthetic edit) -> fp16 latents
│   ├── train_vae_decoder.py             # Fine-tune SD2 VAE decoder for sharp pixel art
│   ├── finetune_vae_multitown.py         # Upgrade decoder on Paper Town + 9 towns
│   ├── train_odometry.py                # Train LatentOdometryNet
│   ├── train_world_model.py             # Train Phase 1+2 SD2 Rectified Flow World Model
│   ├── build_tuxemon_multitown_dataset.py # Render 9 official Tuxemon CC BY-SA 4.0 towns (544 crops)
│   ├── train_sdxl_ortho_lora.py         # Train team SDXL Orthogonal Pixel-Art LoRA (rank 16, 1024px)
│   └── run_demo_and_eval.py             # Reproducible end-to-end demo, ablation & video script
└── ui/
    ├── server.py                        # FastAPI + WebSocket real-time server
    └── index.html                       # Live WASD/Arrow + Box+SAM Edit + Global Restyle web console
```

---

## Reproduction Steps

The existing experiments used Linux, Python 3.10, and PyTorch 2.6.0 with CUDA 12.4.
Create a project-local environment and install the pinned direct dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_pretrained.py
```

Download and install the team checkpoints from GitHub Releases as described in
[RELEASES.md](RELEASES.md), or train them with the commands below. The pretrained
model download uses the pinned SD2/SDXL revisions from the existing environment.
`HF_HOME` / `HF_HUB_CACHE` control the Hugging Face cache. To use already downloaded
snapshots elsewhere, export `WORLDEDIT_SD2_SNAPSHOT` and
`WORLDEDIT_SDXL_SNAPSHOT` as absolute directory paths.

SAM, GroundingDINO, CLIPSeg, and VGG16 weights are fetched by their libraries on
first use and cached separately. The UI requires a CUDA GPU; the recorded
experiments used a 20 GB A100 partition. For the complete step-by-step setup,
from-scratch training, expected benchmarks, and troubleshooting guide, see
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

### 1. Offline Data Collection (Training Only)
```bash
python -u scripts/collect_data.py
python -u scripts/build_tuxemon_multitown_dataset.py
```

### 2. Train Models (Single 20 GB A100 GPU)
```bash
# 2a. Fine-tune SD2 VAE Decoder (pixel-art sharpness, ~4.5 min)
python -u scripts/train_vae_decoder.py

# 2a (continued). Upgrade the decoder using the multi-town dataset
python -u scripts/finetune_vae_multitown.py

# 2b. Train engine-free Odometry & Collision Net (~20s)
python -u scripts/train_odometry.py

# 2c. Train Phase 1+2 SD2 Rectified Flow World Model (~38 min)
python -u scripts/train_world_model.py

# 2d. Train Phase 2 SDXL Orthogonal Pixel-Art LoRA (~14 min, 11.2 GB VRAM)
python -u scripts/train_sdxl_ortho_lora.py
```

### 3. Run Interactive Live UI
```bash
python ui/server.py --host 0.0.0.0 --port 7860 --steps 3
```
Open `http://localhost:7860` in your browser to explore with **WASD / Arrow keys**, drag a bounding box (or type NL) to edit objects, and switch global visual styles live (the latest saved HD run recorded 20.4 FPS).

### 4. Reproduce Showcase Videos, Phase 4/5 Ablations & Metrics
```bash
# Phase 1-3 classic demo + WorldMem ON/OFF ablation
python -u scripts/run_demo_and_eval.py

# Phase 4: 352-step 3-zone continuous journey (Paper Town -> Route 1 -> Cotton Town)
python -u scripts/verify_expanded_4x_world.py

# Phase 5 (WorldEdit v2): Ablations 1-3 (Decoder-only vs Generative Arch, 4x3 2-Knob Matrix,
# and 3-Way Memory Comparison)
python -u scripts/run_phase5_ablations.py
python -u scripts/verify_ablation3_3way.py

# Open-Vocabulary Prior-to-World Distillation & Option 1 vs Option 2 Ablation
python -u scripts/eval_option2_tt_lora.py
python -u scripts/train_option1_controlnet.py
python -u scripts/eval_option1_controlnet.py
python -u scripts/compare_option1_vs_option2.py
```
Outputs saved to `outputs/demo/`, `outputs/verify_4x_world/`, `outputs/ablations/`, and `outputs/open_vocab_eval/`.

---

## CreativeGen Rule Compliance & Attributions

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the retained upstream
notices and the distinction between source, asset, and checkpoint terms.

- **Allowed Pretrained Generative Checkpoints:** `Manojb/stable-diffusion-2-base` and `stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M). All fine-tuning (Pixel-Art VAE decoder, World Model UNet, SDXL Orthogonal LoRA, test-time Style VAE decoders) and `LatentOdometryNet` are trained directly by our team. Zero external LoRA, ControlNet, IP-Adapter, LCM/Turbo, or learned upscaler weights are used.
- **Allowed Non-Generative Perception / Loss Models:** `IDEA-Research/grounding-dino-tiny`, `facebook/sam-vit-base`, `CIDAS/clipseg-rd64-refined`, and `torchvision.models.vgg16` (ImageNet perceptual/Gram feature loss; zero commercial LLM/VLM APIs).
- **Offline Training Data (Never Used at Inference):** Tuxemon (`https://github.com/Tuxemon/Tuxemon`, commit `4e63c45b436d372daae9f802bb5efa44232fe151`), Code: GNU GPL v3, Graphics: CC BY-SA 4.0 (9 official overworld towns; see `data/tuxemon_assets/ATTRIBUTIONS.md` and `data/tuxemon_assets/source_meta.json`).
- **References:** GameNGen (ICLR 2025), WorldMem (NeurIPS 2025), RePaint (CVPR 2022), SDEdit (ICLR 2022), Blended Latent Diffusion (TOG 2023), LoRA (ICLR 2022), Perceptual Losses for Real-Time Style Transfer (ECCV 2016).
