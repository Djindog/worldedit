# Paper Town Museum

At the blue building marked **M**, walk up into the doorway or stand at the door and press **E**. From the seed-42 start, 16 steps down and 10 steps right reach the door. Inside, walk up to a frame and press **F** or choose **View artwork**. Close the viewer with Escape or Close. Walk down from the entrance rug to resume the town session.

The nine works use the original images and videos, with English titles, credits and descriptions in [the exhibition manifest](../data/gallery_art/manifest.json). Four additional frames display snapshots from the current walk. Recording includes time spent in the viewer. The gallery uses its own model, history and spatial memory. The town’s camera, edits, architecture and medium resume on return. World editing is available outdoors.

## Installation

Install the outdoor M26 checkpoints first. The museum checkpoint is a separate [v0.2.2 release asset](https://github.com/Djindog/worldedit/releases/tag/v0.2.2). From the repository root:

```bash
mkdir -p release-downloads/v0.2.2
gh release download v0.2.2 -R Djindog/worldedit -D release-downloads/v0.2.2
(cd release-downloads/v0.2.2 && sha256sum -c SHA256SUMS)
tar -xf release-downloads/v0.2.2/worldedit-gallery-world-model.tar
```

The installed file is `checkpoints/gallery_world_model/world_model_gallery.pt` (1,732,214,066 bytes, SHA-256 `2f163e709721857004e3ea5172df3aed3e13f7781b3e6fafc673954c74e1530a`). Weights load on entry. The trained viewer classifier ships in `data/gallery_interactions.npz`.

## Movement and artwork selection

The release model generates the room from noise and steps through it with latent NCC tracking. **Room-boundary assist is off by default.** For demos, its switch inside the museum opts into the original branch's floor and central-wall limits. This uses authored geometry and must be disclosed for assisted runs. Use the default for model-only movement evaluations. Changing the switch has no effect on outdoor movement.

A small classifier reads the generated interior image to identify the exit rug or a nearby exhibition wall. The viewer uses relative movement and the hanging order to select the English plaque on that wall. Captions and original media are displayed in the viewer. The gallery simulator and training art are used offline. The optional movement guard, pixel classifier and exhibit catalogue have separate roles.

## Reproduction

Use the environment in [the handoff](ASTRA_HANDOFF.md). The upstream training scripts are `scripts/collect_gallery_data.py` and `scripts/train_gallery_world_model.py`. The CPU viewer classifier is built with `scripts/train_gallery_interactions.py`. The tile attribution is in [the source metadata](../data/tuxemon_assets/source_meta.json).

`scripts/eval_gallery_bounds.py` compares identical fixed-seed walks with the guard off and on. On the measured west-wall route, the unassisted pose advanced 136 native pixels past the reference endpoint. The guard intercepted 34 actions and ended at the reference position. Both runs stopped at the reference position on the central-wall route. A stop at the nominal boundary does not guarantee the generated room depicts the correct wall. [Measurements](../outputs/gallery_integration/bounds.json) · [Generated frames](../outputs/gallery_integration/west_wall.jpg).
