# CreativeGen — Editable World Model (`WorldEdit`)

An interactive, persistent, object-editable, and globally restylable **SD2-based generative world model** trained on Tuxemon's **Paper Town**, built for **KAIST AIC313/CS378 CreativeGen Challenge (Fall 2026)**.

> See [MILESTONES_AND_DECISIONS.md](MILESTONES_AND_DECISIONS.md) for the complete engineering decision log, benchmarks, and milestone progression.

---

## Core Capabilities & Recorded Results (Single A100-20C 20 GB GPU)

The latest saved end-to-end run (`outputs/demo/eval_metrics.json`, local artifact)
records 21.3 FPS for canonical exploration, 20.4 FPS for native 768×512 restyled
exploration, and 17.72 GB peak VRAM. It records object edits of 34.14 s and 16.04 s,
and style switches of 49.51 s (clay), 34.77 s (watercolor), and 34.13 s (cyberpunk).
These are historical measurements, not measurements from a fresh checkout.

1. **Action-conditioned SD2 world model:** 21 input channels, three history frames,
   spatial memory, Rectified Flow, and learned odometry/collision prediction.
   Sessions start from Gaussian noise with empty memory, without Tuxemon assets
   at inference.
2. **Persistent object editing:** Box+SAM or natural-language localization,
   team-trained SDXL orthogonal pixel-art LoRA, and RePaint memory projection.
   The current implementation ranks multiple editing candidates.
3. **Global restyling:** Structure-locked SDXL teacher views and adaptation of the
   original SD2 VAE decoder with perceptual/Gram losses, plus a 768×512 HD head.
   Adapted weights are swapped into the live decoder for exploration.

The current multi-town pixel-art VAE checkpoint records 36.75 dB on its Paper Town
validation split and 28.29 dB on its multi-town validation split. The older
`checkpoints/vae_decoder_pixelart/metrics.json` describes the first Paper Town-only
training stage (34.50 dB); it is retained as historical metadata. See the milestone
log for the full measurement context and earlier results.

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

### 4. Reproduce Showcase Video, Ablations & Metrics
```bash
python -u scripts/run_demo_and_eval.py
```
Outputs saved to `outputs/demo/` (`full_showcase.mp4`, `memory_ablation.png`, `style_comparison_grid.png`, `eval_metrics.json`).

---

## CreativeGen Rule Compliance & Attributions

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the retained upstream
notices and the distinction between source, asset, and checkpoint terms.

- **Allowed Pretrained Generative Checkpoints:** `Manojb/stable-diffusion-2-base` and `stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M). All fine-tuning (Pixel-Art VAE decoder, World Model UNet, SDXL Orthogonal LoRA, test-time Style VAE decoders) and `LatentOdometryNet` are trained directly by our team. Zero external LoRA, ControlNet, IP-Adapter, LCM/Turbo, or learned upscaler weights are used.
- **Allowed Non-Generative Perception / Loss Models:** `IDEA-Research/grounding-dino-tiny`, `facebook/sam-vit-base`, `CIDAS/clipseg-rd64-refined`, and `torchvision.models.vgg16` (ImageNet perceptual/Gram feature loss; zero commercial LLM/VLM APIs).
- **Offline Training Data (Never Used at Inference):** Tuxemon (`https://github.com/Tuxemon/Tuxemon`, commit `4e63c45b436d372daae9f802bb5efa44232fe151`), Code: GNU GPL v3, Graphics: CC BY-SA 4.0 (9 official overworld towns; see `data/tuxemon_assets/ATTRIBUTIONS.md` and `data/tuxemon_assets/source_meta.json`).
- **References:** GameNGen (ICLR 2025), WorldMem (NeurIPS 2025), RePaint (CVPR 2022), SDEdit (ICLR 2022), Blended Latent Diffusion (TOG 2023), LoRA (ICLR 2022), Perceptual Losses for Real-Time Style Transfer (ECCV 2016).
