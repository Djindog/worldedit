---
base_model: Manojb/stable-diffusion-2-base
library_name: peft
tags:
- lora
- pixel-art
---

# WorldEdit pixelart_lora

Earlier rank-16 SD2 pixel-art PEFT LoRA trained by the WorldEdit team on 1,997
Tuxemon-derived training pairs for 800 steps. This adapter is retained for earlier
experiments; the current object editor uses `sdxl_ortho_lora` instead.

Load `adapter_config.json` and `adapter_model.safetensors` together using PEFT on
the matching SD2 UNet. The training record is `train_info.json`.

## Distribution and attribution

Weights are shipped in GitHub Releases; source checkout includes the configuration
and model card. See [RELEASES.md](../../RELEASES.md) for packaging and installation.

This adapter's source model and training assets retain their respective terms.
See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) and the original Tuxemon attribution files.
A project source-code license does not replace pretrained-model or asset terms.
