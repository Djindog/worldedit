# WorldEdit v0.2.3 checkpoints

The default Strategy C UI loads four team checkpoint bundles. Each archive is smaller than 2 GiB. The build writes them to `dist/releases/m26/`. The filename includes the first 16 characters of the archive's SHA-256.

| Group | Files installed under `checkpoints/` |
| --- | --- |
| Stage 1 | `world_model/world_model_papertown_ncc_mem.pt` |
| Stage 2 v3.5 | `pixel_translator_v3_1/translator_best.pt` |
| Native 128×192 decoder | `vae_decoder_pixelart/decoder_strategy_c_native128_fp16.pt` |
| SDXL edit adapter | `sdxl_ortho_lora/adapter_model.safetensors`, `sdxl_ortho_lora/adapter_config.json` |

## Install the town and museum

From a fresh checkout of the v0.2.3 tag, download the five team checkpoint archives and their two manifests from the [v0.2.3 release](https://github.com/Djindog/worldedit/releases/tag/v0.2.3).

```bash
set -e
gh release download v0.2.3 -R Djindog/worldedit -p '*.tar' -p '*SHA256SUMS' -D release-downloads/v0.2.3
python scripts/checkpoints.py install --assets release-downloads/v0.2.3
(cd release-downloads/v0.2.3 && sha256sum -c GALLERY_SHA256SUMS)
tar -xf release-downloads/v0.2.3/worldedit-gallery-world-model.tar
```

The installer verifies the four town archives against `SHA256SUMS`. The gallery archive installs `checkpoints/gallery_world_model/world_model_gallery.pt` for the M doorway. Existing v0.2.1 town weights and v0.2.2 gallery weights are compatible. Install the external model snapshots using the [setup instructions](REPRODUCIBILITY.md).

For the optional 128-episode gallery training dataset, use the [dataset download and reproduction instructions](docs/GALLERY.md#reproduction).

## Build the town bundles from the trained workspace

```bash
python scripts/checkpoints.py check
python scripts/checkpoints.py build
python scripts/checkpoints.py verify
```

For distribution, use the four tar files listed in the generated `dist/releases/m26/SHA256SUMS` and that exact manifest. The manifest is published locally after all archives are complete. Older release archives can coexist in `dist/releases/`.

## Install on another machine

Place the manifest and its four tar files together in `release-downloads/`. From the matching source checkout, run

```bash
python scripts/checkpoints.py install --assets release-downloads
python scripts/checkpoints.py check
```

The installer verifies each archive checksum, its exact set of member files, and existing destination conflicts. Use `--root PATH` to install into a different project directory. To intentionally replace conflicting files, use `--overwrite`. Use `verify --assets release-downloads` for an archive-only check.

Install the project dependencies and prepare the external model caches separately. The UI uses SD2 and SDXL, and the editing modes use additional pretrained vision models. See the [setup instructions](REPRODUCIBILITY.md).
