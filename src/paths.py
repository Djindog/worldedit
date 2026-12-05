"""Repository paths and explicit locations for pretrained model snapshots."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAINED_MODELS = {
    "sd2": ("Manojb/stable-diffusion-2-base", "64bf7b4f10eee35494b38d55c06c0c78cf8b44d0"),
    "sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b"),
}


def project_path(relative: str = "") -> str:
    return str(PROJECT_ROOT / relative)


def strategy_c_translator_path() -> Path:
    directory = PROJECT_ROOT / "checkpoints"
    current = directory / "pixel_translator_v3_1/translator_best.pt"
    return current if current.is_file() else directory / "pixel_translator_v3/translator_best.pt"


def strategy_c_decoder_path() -> Path:
    directory = PROJECT_ROOT / "checkpoints/vae_decoder_pixelart"
    for filename in (
        "decoder_strategy_c_native128_fp16.pt",
        "decoder_strategy_c_w8_fp16.pt",
        "decoder_strategy_c_fp16.pt",
    ):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return directory / "decoder_fp16.pt"


def pretrained_snapshot(model: str, *, download: bool = False) -> str:
    """Resolve an override or a pinned Hub snapshot, using the configured HF cache."""
    repo_id, revision = PRETRAINED_MODELS[model]
    variable = f"WORLDEDIT_{model.upper()}_SNAPSHOT"
    override = os.environ.get(variable)
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{variable} is not a directory: {path}")
        return str(path)

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # These are the components/weight variants used by the existing loaders.
    components = ["unet", "vae", "scheduler", "tokenizer", "text_encoder"]
    if model == "sdxl":
        components += ["tokenizer_2", "text_encoder_2"]
    patterns = ["model_index.json"]
    for component in components:
        patterns += [f"{component}/*.json", f"{component}/*.txt", f"{component}/*.model"]
        patterns.append(f"{component}/*.fp16.safetensors" if model == "sdxl"
                        else f"{component}/*.safetensors")
    try:
        return snapshot_download(
            repo_id, revision=revision, local_files_only=not download,
            allow_patterns=patterns,
        )
    except LocalEntryNotFoundError as exc:
        raise FileNotFoundError(
            f"{repo_id}@{revision} is not cached. Run "
            "`python scripts/download_pretrained.py` or set "
            f"{variable} to a complete local snapshot."
        ) from exc
