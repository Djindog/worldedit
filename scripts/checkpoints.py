"""Build, verify, and install local checkpoint bundles for GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import PROJECT_ROOT

# Only the team weights opened by the default M26 runtime and its object editor.
BUNDLES = {
    "world_model": ("world_model_papertown_ncc_mem.pt",),
    "pixel_translator_v3_1": ("translator_best.pt",),
    "vae_decoder_pixelart": ("decoder_strategy_c_native128_fp16.pt",),
    "sdxl_ortho_lora": ("adapter_model.safetensors", "adapter_config.json"),
}
REQUIRED = tuple(f"{group}/{name}" for group, files in BUNDLES.items() for name in files)
MAX_ASSET_BYTES = 2 * 1024**3


def asset_name(group: str, digest: str) -> str:
    return f"worldedit-{group.replace('_', '-')}-{digest[:16]}.tar"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(root: Path) -> None:
    missing = [str(Path("checkpoints") / name) for name in REQUIRED
               if not (root / "checkpoints" / name).is_file()
               or (root / "checkpoints" / name).stat().st_size == 0]
    if missing:
        raise ValueError("Missing or empty inference checkpoint files: " + ", ".join(missing))
    print("All required inference checkpoint files are present.")


def build(root: Path, assets: Path) -> None:
    check(root)
    assets.mkdir(parents=True, exist_ok=True)
    sums = []
    with tempfile.TemporaryDirectory(dir=assets) as scratch:
        staging = Path(scratch)
        for group, files in BUNDLES.items():
            temporary = staging / f"{group}.tar"
            with tarfile.open(temporary, "w") as archive:
                for filename in sorted(files):
                    relative = Path("checkpoints") / group / filename
                    path = root / relative
                    if path.resolve() != root.resolve() / relative:
                        raise ValueError(f"Checkpoint bundles cannot contain symlinks: {path}")
                    info = tarfile.TarInfo(relative.as_posix())
                    info.size = path.stat().st_size
                    if archive.offset + info.size + tarfile.RECORDSIZE >= MAX_ASSET_BYTES:
                        raise ValueError(f"Release asset must be smaller than 2 GiB: {group}")
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)
            digest = sha256(temporary)
            name = asset_name(group, digest)
            # The published manifest always points to a complete generation.
            os.replace(temporary, assets / name)
            sums.append(f"{digest}  {name}\n")
            print(f"Built {name} ({(assets / name).stat().st_size:,} bytes)")
        manifest = staging / "SHA256SUMS"
        manifest.write_text("".join(sums), encoding="utf-8")
        os.replace(manifest, assets / manifest.name)


def verified_assets(assets: Path) -> list[tuple[str, Path]]:
    selected = []
    seen = set()
    for line in (assets / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        group = next((key for key in BUNDLES if name == asset_name(key, digest)), None)
        if group is None or group in seen:
            raise ValueError(f"Unknown or duplicate M26 asset: {name}")
        seen.add(group)
        path = assets / name
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        required = {f"checkpoints/{group}/{filename}" for filename in BUNDLES[group]}
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if not member.isfile() or member.size <= 0 or member.name not in required:
                    raise ValueError(f"Invalid archive member: {member.name}")
                required.remove(member.name)
        if required:
            raise ValueError(f"Missing checkpoint files in {name}: {sorted(required)}")
        selected.append((group, path))
        print(f"Verified {name}")
    if seen != set(BUNDLES):
        raise ValueError(f"Missing M26 checkpoint bundles: {sorted(set(BUNDLES) - seen)}")
    return selected


def install(root: Path, assets: Path, *, overwrite: bool = False) -> None:
    selected = verified_assets(assets)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".worldedit-checkpoints-", dir=root) as temporary:
        staging = Path(temporary)
        for _, path in selected:
            with tarfile.open(path, "r:") as archive:
                for member in archive:
                    destination = staging / member.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target)
        check(staging)
        files = sorted(p for p in staging.rglob("*") if p.is_file())
        # Check every conflict before changing existing files.
        for path in files:
            destination = root / path.relative_to(staging)
            if not destination.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Destination escapes project directory: {destination}")
            if destination.exists() and sha256(destination) != sha256(path) and not overwrite:
                raise ValueError(f"Existing file differs: {destination}. Use --overwrite to replace it.")
        for path in files:
            destination = root / path.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, destination)
    check(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify", "install", "check"])
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project directory")
    parser.add_argument("--assets", type=Path, default=PROJECT_ROOT / "dist" / "releases" / "m26",
                        help="Directory containing release tar files and SHA256SUMS")
    parser.add_argument("--overwrite", action="store_true", help="Replace conflicting files on install")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(args.root.resolve(), args.assets.resolve())
        elif args.command == "verify":
            verified_assets(args.assets.resolve())
        elif args.command == "install":
            install(args.root.resolve(), args.assets.resolve(), overwrite=args.overwrite)
        else:
            check(args.root.resolve())
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
