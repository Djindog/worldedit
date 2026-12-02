"""Build, verify, and install local checkpoint bundles for GitHub Releases."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import PROJECT_ROOT

BUNDLES = {
    name: f"worldedit-{name.replace('_', '-')}.tar"
    for name in ("world_model", "vae_decoder_pixelart", "odometry", "sdxl_ortho_lora", "pixelart_lora")
}
REQUIRED = (
    "world_model/world_model_best.pt",
    "vae_decoder_pixelart/decoder_fp16.pt",
    "odometry/odometry.pt",
    "sdxl_ortho_lora/adapter_model.safetensors",
    "sdxl_ortho_lora/adapter_config.json",
)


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
    for group, name in BUNDLES.items():
        source = root / "checkpoints" / group
        if not source.is_dir():
            continue
        destination = assets / name
        temporary = destination.with_suffix(".tar.part")
        try:
            with tarfile.open(temporary, "w") as archive:
                for path in sorted(source.rglob("*")):
                    if path.is_symlink():
                        raise ValueError(f"Checkpoint bundles cannot contain symlinks: {path}")
                    if not path.is_file() or "__pycache__" in path.parts:
                        continue
                    info = archive.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    info.mode = 0o644
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)
            if temporary.stat().st_size >= 2 * 1024**3:
                raise ValueError(f"Release asset must be smaller than 2 GiB: {name}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        sums.append(f"{sha256(destination)}  {name}\n")
        print(f"Built {destination} ({destination.stat().st_size:,} bytes)")
    (assets / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")


def verified_assets(assets: Path) -> list[tuple[str, Path]]:
    allowed = {name: group for group, name in BUNDLES.items()}
    selected = []
    seen = set()
    for line in (assets / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        if name not in allowed or name in seen:
            raise ValueError(f"Unknown or duplicate asset in SHA256SUMS: {name}")
        seen.add(name)
        path = assets / name
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        group = allowed[name]
        with tarfile.open(path, "r:") as archive:
            members = set()
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if (not member.isfile() or member.name.startswith("/") or ".." in parts
                        or "\\" in member.name or len(parts) < 3
                        or parts[:2] != ("checkpoints", group) or member.name in members):
                    raise ValueError(f"Invalid archive member: {member.name}")
                members.add(member.name)
        selected.append((group, path))
        print(f"Verified {name}")
    required_bundles = {BUNDLES[name.split("/")[0]] for name in REQUIRED}
    if not required_bundles <= seen:
        raise ValueError("SHA256SUMS must include all four inference checkpoint bundles.")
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
    parser.add_argument("--assets", type=Path, default=PROJECT_ROOT / "dist" / "releases",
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
