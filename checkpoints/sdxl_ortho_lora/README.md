---
base_model: stabilityai/stable-diffusion-xl-base-1.0
library_name: peft
tags:
- lora
- pixel-art
---

# WorldEdit sdxl_ortho_lora

Rank-16 PEFT LoRA trained by the WorldEdit team on 544 rendered crops from nine
Tuxemon towns, at 1024×1024 resolution for 600 steps. Intended for orthogonal,
front-facing RPG pixel-art object edits. Trigger: `txm_ortho_rpg`.

`adapter_config.json` and `adapter_model.safetensors` form one adapter. Inference
loads it through `PeftModel.from_pretrained` onto the SDXL UNet. The default live
editing scale is 0.58; inspect `src/object_editor.py` for the complete loader.

`step_300/` retains the intermediate adapter used for visual comparisons.
The training record is `train_info.json`. No quantitative quality guarantee is
made outside the project's recorded evaluation scenes.

## Distribution and attribution

Weights are shipped in GitHub Releases; source checkout includes the configuration
and model card. See [RELEASES.md](../../RELEASES.md) for packaging and installation.

This adapter's source model and training assets retain their respective terms.
See [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) and the original Tuxemon attribution files.
A project source-code license does not replace pretrained-model or asset terms.
