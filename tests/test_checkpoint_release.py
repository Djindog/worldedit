"""CPU-only checks for Release packaging, integrity, and installation."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from scripts import checkpoints


class CheckpointReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / "source"
        self.assets = self.base / "assets"
        self.target = self.base / "target"
        for name in checkpoints.REQUIRED:
            path = self.source / "checkpoints" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("fixture: " + name).encode())
        self.silence = contextlib.redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)

    def build(self):
        checkpoints.build(self.source, self.assets)

    def test_round_trip_installs_active_weights_and_skips_intermediate_checkpoints(self):
        extra = self.source / "checkpoints/sdxl_ortho_lora/step_300/README.md"
        extra.parent.mkdir(parents=True)
        extra.write_text("intermediate adapter metadata\n")
        self.build()
        checkpoints.install(self.target, self.assets)
        files = sorted(p.relative_to(self.target / "checkpoints").as_posix()
                       for p in self.target.rglob("*") if p.is_file())
        self.assertEqual(files, sorted(checkpoints.REQUIRED))
        for name in files:
            relative = Path("checkpoints") / name
            self.assertEqual((self.source / relative).read_bytes(), (self.target / relative).read_bytes())
        self.assertFalse((self.target / extra.relative_to(self.source)).exists())

    def test_corruption_is_rejected_before_installation(self):
        self.build()
        asset = next(self.assets.glob("worldedit-world-model-*.tar"))
        with asset.open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            checkpoints.install(self.target, self.assets)
        self.assertFalse(self.target.exists())

    def test_existing_conflict_requires_explicit_overwrite(self):
        self.build()
        path = self.target / "checkpoints" / checkpoints.REQUIRED[0]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"local checkpoint")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            checkpoints.install(self.target, self.assets)
        self.assertEqual(path.read_bytes(), b"local checkpoint")
        self.assertFalse((self.target / "checkpoints/pixel_translator_v3_1").exists())
        checkpoints.install(self.target, self.assets, overwrite=True)
        checkpoints.check(self.target)

    def test_archive_path_traversal_is_rejected_even_with_valid_checksum(self):
        import tarfile

        self.build()
        path = next(self.assets.glob("worldedit-world-model-*.tar"))
        name = path.name
        with tarfile.open(path, "w") as archive:
            payload = b"must not escape"
            info = tarfile.TarInfo("checkpoints/world_model/../../../escaped.txt")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        digest = checkpoints.sha256(path)
        new_name = checkpoints.asset_name("world_model", digest)
        path.rename(self.assets / new_name)
        sums = self.assets / "SHA256SUMS"
        lines = sums.read_text().splitlines()
        sums.write_text("\n".join(
            f"{digest}  {new_name}" if line.endswith("  " + name) else line
            for line in lines
        ) + "\n")
        with self.assertRaisesRegex(ValueError, "Invalid archive member"):
            checkpoints.install(self.target, self.assets)
        self.assertFalse((self.base / "escaped.txt").exists())

    def test_missing_active_translator_rejected_before_build(self):
        (self.source / "checkpoints/pixel_translator_v3_1/translator_best.pt").unlink()
        with self.assertRaisesRegex(ValueError, "translator_best.pt"):
            self.build()
        self.assertFalse(self.assets.exists())

    def test_verify_checks_required_files_inside_checksummed_bundle(self):
        import tarfile

        self.build()
        old = next(self.assets.glob("worldedit-world-model-*.tar"))
        empty = self.assets / "empty.tar"
        with tarfile.open(empty, "w"):
            pass
        digest = checkpoints.sha256(empty)
        name = checkpoints.asset_name("world_model", digest)
        empty.rename(self.assets / name)
        sums = self.assets / "SHA256SUMS"
        sums.write_text("\n".join(
            f"{digest}  {name}" if line.endswith(old.name) else line
            for line in sums.read_text().splitlines()
        ) + "\n")
        with self.assertRaisesRegex(ValueError, "Missing checkpoint files"):
            checkpoints.verified_assets(self.assets)

    def test_build_is_deterministic(self):
        self.build()
        expected = (self.assets / "SHA256SUMS").read_bytes()
        self.build()
        self.assertEqual(expected, (self.assets / "SHA256SUMS").read_bytes())


if __name__ == "__main__":
    unittest.main()
