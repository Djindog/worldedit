# Repository Instructions for Codex CLI (`gpt-6.2-astra`)

This file is auto-loaded at session start. Keep it strictly operational; read **`docs/ASTRA_HANDOFF.md`** first for current baselines, recent fixes, and proven dead ends.

## 1. Project Identity & Section 5.3 Rule (Non-Negotiable)
- **Project:** CreativeGen WorldEdit — odometry-free interactive Paper Town world simulator & editor (`Stage 1 ncc_no_odom` + `SpatialMemoryBank` + `OpenVocabPixelTranslator v3.5` + `Native 128×192 Pixel-Grid Decoder` + `Fast Region Edit` + `Full Object Edit` + `Global Restyler`).
- **CreativeGen Section 5.3 Compliance:** **NEVER** inject ground-truth map constants, `PaperTownSimulator` queries, coordinate table lookups, or hardcoded wall/collision bypass heuristics into inference (`src/world_engine.py`, `src/latent_ncc.py`, `src/spatial_memory.py`). Fix behavior via learned model weights or verified training/data recipes.

## 2. Protected Files & Workspace Hygiene
Never modify, overwrite, or delete these protected paths unless the user explicitly asks:
- `src/object_editor.py`, `src/global_restyler.py`
- `maps_24/`, `traj_latents.npy`
- `data/papertown_dataset/meta.npz`, `data/papertown_dataset/latents.npy`, `data/papertown_dataset/border_ood_train_shard.npz`
- `checkpoints/world_model/world_model_papertown_v1.pt`
- `checkpoints/pixel_translator_v3/`
- `checkpoints/vae_decoder_pixelart/decoder_fp16.pt`, `decoder_strategy_c_fp16.pt`, `decoder_strategy_c_w8_fp16.pt`
- Leave unrelated untracked workspace scripts untouched (`scripts/eval_architecture_methods.py`, `scripts/eval_stage1_pose_source.py`) unless explicitly tasked with them; never include them in unrelated commits.

## 3. Environment, GPU & Checkpoint Runbook
- **Python / Pytest:** Always use `/root/creativegen/.venv/bin/python` and `/root/creativegen/.venv/bin/pytest -q`.
- **Mandatory Env Vars (GPU, HF, Tests):**
  ```bash
  export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1
  ```
- **GPU Sharing (`GRID A100D-20C`, `20 GiB` VRAM):**
  - The live UI server (`ui/server.py --port 7860`) holds **`~16.2 GiB` VRAM**.
  - **Before any GPU training or multi-model evaluation:** inspect `nvidia-smi`, stop any running `:7860` server daemon first, and verify whether any unrelated GPU job is occupying VRAM.
  - **After GPU work completes:** restart the `:7860` UI daemon (`export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1; cd /root/creativegen/worldedit && exec /root/creativegen/.venv/bin/python ui/server.py --port 7860`) and verify live endpoints before finishing.
- **Disk Reserve (`> 2 GiB` free):** Currently `~11 GiB` free on `/dev/vda1`. Never accumulate duplicate `~1.7 GB` checkpoints or unpruned temp weights.
- **Atomic Zero-Growth Checkpoint Promotion:** Stage to a temp directory on the same parent filesystem, verify `st_size == baseline_bytes` (0 B growth) and all numeric + visual gates pass, hold `fcntl.flock` during pre/post SHA-256 checks, and atomically swap with `os.replace`.

## 4. Verification, Anti-Reward-Hacking & QA Discipline
- **Never trust numbers alone (Visual QA Mandatory):** Whenever a task affects rendered pixels, sprites, architectures, styles, or object edits, generate and **visually inspect** comparison PNGs before claiming success or promoting weights.
- **Anti-Reward-Hacking Check:** Guard against metric gaming (e.g., maximizing pixel-art metrics at the expense of theme fidelity like `edo_sakura`, or passing aggregate PSNR while clipping box edges / duplicating sprites). Report regressions honestly.
- **Standard Verification Gates After Edits:**
  1. Offline unit suite: `export HF_HUB_OFFLINE=1 && /root/creativegen/.venv/bin/pytest -q` (baseline: **168 passed**).
  2. Task-specific evaluation + visual PNG inspection (`outputs/...`).
  3. Live `:7860` HTTP smoke check (`POST /api/reset`, `POST /api/step`, `POST /api/arch` across `original` + `edo_sakura`, then restore clean `original` at `seed=42`).

## 5. Communication & Handoff Continuity
- Respond concisely in **Korean** (unless the user asks in English), using clickable `file:///root/creativegen/worldedit/...` links and reporting only directly observed metrics, symbols, and file paths.
- Commit and push only when requested or part of an explicitly approved deliverable.
- **Reading Order for Context Recovery:**
  1. **`docs/ASTRA_HANDOFF.md`** — Current deployed state, exact baselines, recent fixes (`M24`–`M26`), and proven dead ends (READ FIRST on non-trivial tasks).
  2. **`MILESTONES_AND_DECISIONS.md`** — Chronological milestone record (`M1`–`M26`).
  3. **`REPORT_EVIDENCE_AND_DECISIONS.md`**, **`spec.md`**, **`REPRODUCIBILITY.md`** — Deep historical ablations and specs.
- After completing any major checkpoint promotion or architectural change, update **`docs/ASTRA_HANDOFF.md`** (and **`MILESTONES_AND_DECISIONS.md`** if appropriate).
