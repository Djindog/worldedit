# Third-party sources and notices

## Tuxemon input assets

The bundled maps, tilesets, and sprites under `data/tuxemon_assets/` originate from
[Tuxemon/Tuxemon](https://github.com/Tuxemon/Tuxemon/tree/4e63c45b436d372daae9f802bb5efa44232fe151),
commit `4e63c45b436d372daae9f802bb5efa44232fe151`.

The original attribution file is preserved at
[data/tuxemon_assets/ATTRIBUTIONS.md](data/tuxemon_assets/ATTRIBUTIONS.md).
It lists per-asset contributors and licenses; those notices take precedence over
any short description of the dataset. The upstream code license is retained at
[data/tuxemon_assets/LICENSE](data/tuxemon_assets/LICENSE). That file is Tuxemon's
license, not a license declaration for all WorldEdit source code.

[source_meta.json](data/tuxemon_assets/source_meta.json) identifies the upstream
commit and selected maps/tilesets. WorldEdit's renderer resolves referenced
tileset/image basenames against `data/tuxemon_assets/tilesets/`; the original TMX
relative paths are preserved and are not the local directory layout.

## Pretrained generative models

| Model | Revision used by the download helper | Upstream terms |
| --- | --- | --- |
| `Manojb/stable-diffusion-2-base` | `64bf7b4f10eee35494b38d55c06c0c78cf8b44d0` | [Model repository](https://huggingface.co/Manojb/stable-diffusion-2-base) |
| `stabilityai/stable-diffusion-xl-base-1.0` | `462165984030d82259a11f4367a4eed129e94a7b` | [CreativeML Open RAIL++-M](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) |

Pretrained snapshots are downloaded separately and are not included in the source
repository or checkpoint bundles. WorldEdit's trained world-model, VAE, and LoRA
weights remain subject to applicable upstream model and asset terms; a source-code
license does not replace them.

## Perception models and loss networks

These weights are obtained from their original providers by the corresponding
libraries, rather than redistributed in this repository:

- [SAM ViT Base](https://huggingface.co/facebook/sam-vit-base)
- [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (historical text-only editor)
- [CLIPSeg RD64 Refined](https://huggingface.co/CIDAS/clipseg-rd64-refined)
- [torchvision VGG16](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg16.html)

Dependency packages retain their own licenses. `requirements.txt` records the
direct package versions used by the existing environment.
