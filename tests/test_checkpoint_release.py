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

    def test_round_trip_preserves_weights_and_nested_metadata(self):
        extra = self.source / "checkpoints/sdxl_ortho_lora/step_300/README.md"
        extra.parent.mkdir(parents=True)
        extra.write_text("intermediate adapter metadata\n")
        self.build()
        checkpoints.install(self.target, self.assets)
        for original in self.source.rglob("*"):
            if original.is_file():
                restored = self.target / original.relative_to(self.source)
                self.assertEqual(original.read_bytes(), restored.read_bytes())

    def test_corruption_is_rejected_before_installation(self):
        self.build()
        asset = self.assets / checkpoints.BUNDLES["odometry"]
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
        self.assertFalse((self.target / "checkpoints/odometry").exists())
        checkpoints.install(self.target, self.assets, overwrite=True)
        checkpoints.check(self.target)

    def test_archive_path_traversal_is_rejected_even_with_valid_checksum(self):
        import tarfile

        self.build()
        name = checkpoints.BUNDLES["odometry"]
        path = self.assets / name
        with tarfile.open(path, "w") as archive:
            payload = b"must not escape"
            info = tarfile.TarInfo("checkpoints/odometry/../../../escaped.txt")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        sums = self.assets / "SHA256SUMS"
        lines = sums.read_text().splitlines()
        sums.write_text("\n".join(
            f"{checkpoints.sha256(path)}  {name}" if line.endswith("  " + name) else line
            for line in lines
        ) + "\n")
        with self.assertRaisesRegex(ValueError, "Invalid archive member"):
            checkpoints.install(self.target, self.assets)
        self.assertFalse((self.base / "escaped.txt").exists())

    def test_build_is_deterministic(self):
        self.build()
        expected = (self.assets / "SHA256SUMS").read_bytes()
        self.build()
        self.assertEqual(expected, (self.assets / "SHA256SUMS").read_bytes())


if __name__ == "__main__":
    unittest.main()
