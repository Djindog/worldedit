"""Download the pinned SD2/SDXL components used by WorldEdit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import PRETRAINED_MODELS, pretrained_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *PRETRAINED_MODELS], default="all")
    parser.add_argument("--check", action="store_true", help="Resolve cached locations without downloading")
    args = parser.parse_args()
    models = PRETRAINED_MODELS if args.model == "all" else [args.model]
    for model in models:
        print(f"{model}: {pretrained_snapshot(model, download=not args.check)}")


if __name__ == "__main__":
    main()
