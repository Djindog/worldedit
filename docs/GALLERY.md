# Paper Town Museum

At the blue building marked **M**, walk up into the doorway or stand at the door and press **E**. From the seed-42 start, 16 steps down and 10 steps right reach the door. Inside, walk up to a frame and press **F** or choose **View artwork**. Close the viewer with Escape or Close. Walk down from the entrance rug to resume the town session.

The nine works use the original images and videos, with English titles, credits and descriptions in [the exhibition manifest](../data/gallery_art/manifest.json). Four additional frames display snapshots from the current walk. Recording includes time spent in the viewer. The gallery uses its own model, history and spatial memory. The town’s camera, edits, architecture and medium resume on return. World editing is available outdoors.

## Installation

Follow the [release installation instructions](../RELEASES.md#install-the-town-and-museum) to install the outdoor M26 bundles and the gallery checkpoint from v0.2.3.

The installed file is `checkpoints/gallery_world_model/world_model_gallery.pt` (1,732,214,066 bytes, SHA-256 `2f163e709721857004e3ea5172df3aed3e13f7781b3e6fafc673954c74e1530a`). Weights load on entry. The trained viewer classifier ships in `data/gallery_interactions.npz`.

## Movement and artwork selection

The release model generates the room from noise and steps through it with latent NCC tracking. **Room-boundary assist is off by default.** For demos, its switch inside the museum opts into the original branch's floor and central-wall limits. This uses authored geometry and must be disclosed for assisted runs. Use the default for model-only movement evaluations. Changing the switch has no effect on outdoor movement.

A small classifier reads the generated interior image to identify the exit rug or a nearby exhibition wall. The viewer uses relative movement and the hanging order to select the English plaque on that wall. Captions and original media are displayed in the viewer. The gallery simulator and training art are used offline. The optional movement guard, pixel classifier and exhibit catalogue have separate roles.

## Reproduction

The nine [exhibition works](../data/gallery_art/works) are part of the source checkout. The optional [128-episode training dataset](https://github.com/Djindog/worldedit/releases/download/v0.2.3/worldedit-gallery-dataset-128.tar.gz) is a separate download. It contains SD2 VAE latents, action and pose metadata, the 13 fixed frame images and visual previews. The interactive museum only needs the exhibition and the installed model weights.

The archive SHA-256 is `fb5009e00b2b2aa3ec3cb4f5a84eb768dd5948615f88658ed3ca418eda5936f4`. From the repository root, download and verify the dataset, then extract it into a fresh checkout:

```bash
set -e
gh release download v0.2.3 -R Djindog/worldedit -p 'worldedit-gallery-dataset-128.tar.gz*' -D release-downloads/gallery-data
(cd release-downloads/gallery-data && sha256sum -c worldedit-gallery-dataset-128.tar.gz.sha256)
tar -xzf release-downloads/gallery-data/worldedit-gallery-dataset-128.tar.gz
```

To regenerate the same recipe, use the v0.2.3 exhibition files and the pinned SD2 snapshot. Collection writes to `data/gallery_dataset/` and replaces any previous collection there. Run from a fresh checkout with the UI stopped and the GPU available:

```bash
export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1
EPS=128 STEPS=300 SEED=2026 FIXED_ART=exhibits GALLERY_PAD=1 python -u scripts/collect_gallery_data.py
```

The collector defaults to 96 episodes when `EPS` is omitted. The release recipe uses 128 episodes of 300 frames, with the final four reserved for validation. The regenerated dataset contains 38 entrance starts, 38 random starts and 52 coverage tours. Across 38,400 frames, the recorded positions cover all 5,311 reachable locations. Nine fixed frame interiors use exhibition pictures, and four use Tuxemon paintings. The dataset archive was regenerated from the tagged inputs. The original training archive has no published checksum for a byte-for-byte comparison.

For a training run, use the v0.2.0 Stage 1 initializer from `worldedit-world-model-ncc.tar` and the validation decoder at `checkpoints/vae_decoder_pixelart/decoder_fp16.pt` from the v0.1.0 pixel-art decoder archive. Extract the Stage 1 initializer into its own directory so the live M26 weights stay available for outdoor evaluation. With the v0.2.3 runtime bundles and pretrained snapshots installed:

```bash
set -e
gh release download v0.2.0 -R Djindog/worldedit -p worldedit-world-model-ncc.tar -D release-downloads/gallery-init
gh release download v0.1.0 -R Djindog/worldedit -p worldedit-vae-decoder-pixelart.tar -D release-downloads/gallery-decoder
tar -xf release-downloads/gallery-init/worldedit-world-model-ncc.tar -C release-downloads/gallery-init checkpoints/world_model/world_model_papertown_ncc_mem.pt
tar -xf release-downloads/gallery-decoder/worldedit-vae-decoder-pixelart.tar checkpoints/vae_decoder_pixelart/decoder_fp16.pt
mkdir -p outputs/gallery_world
export CUDNN_CONV_WSCAP_DBG=256 HF_HUB_OFFLINE=1
GALLERY_INIT=release-downloads/gallery-init/checkpoints/world_model/world_model_papertown_ncc_mem.pt \
GALLERY_OUT=outputs/gallery_world/retrained.pt GALLERY_STEPS=6000 python -u scripts/train_gallery_world_model.py
WORLDEDIT_GALLERY_CKPT=outputs/gallery_world/retrained.pt python scripts/eval_gallery_world.py --out outputs/gallery_world/e2e
```

The legacy decoder renders validation frames. The historical run did not record its digest, so its reported image scores cannot establish decoder identity. Training uses AdamW with a learning rate of `5e-5`, 150 warmup steps, cosine decay, batch size 8, two gradient accumulation steps and EMA. The published checkpoint records a restart from the step-3,000 EMA. The command above runs all 6,000 steps continuously. To evaluate the published weights directly, run the evaluation command without the `WORLDEDIT_GALLERY_CKPT` override. The CPU viewer classifier is built with `scripts/train_gallery_interactions.py`. Tile credits are in the [source metadata](../data/tuxemon_assets/source_meta.json).

`scripts/eval_gallery_bounds.py` compares identical fixed-seed walks with the guard off and on. On the measured west-wall route, the unassisted pose advanced 136 native pixels past the reference endpoint. The guard intercepted 34 actions and ended at the reference position. Both runs stopped at the reference position on the central-wall route. A stop at the nominal boundary does not guarantee the generated room depicts the correct wall. [Measurements](../outputs/gallery_integration/bounds.json) · [Generated frames](../outputs/gallery_integration/west_wall.jpg).
