"""File-only fixtures for the two-pass checkpoint archive."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.archive_transferred_checkpoints import archive, inventory, payload
from src.artifacts.store import ArtifactStore, digest, file_digest


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.source = self.home / "transferred_ckpts"
        self.root = self.home / "artifacts"
        self.store = ArtifactStore(self.root)
        self.inputs = self.source / "synthetic"
        self.inputs.mkdir(parents=True)
        self.a, self.b = (self.inputs / f"epoch_{i}.pt" for i in (1, 2))
        self.a.write_bytes(b"one")
        self.b.write_bytes(b"two")
        self.missing = self.home / "old.pt"
        self.missing.write_bytes(self.a.read_bytes())
        self.version = self.store.register_checkpoint(self.missing, {"run_id": "fixture"})
        self.missing.unlink()
        self.inventory = digest(inventory(self.source))
        self.n = 0

    def run_archive(self, checksum=None):
        self.n += 1
        self.output = self.home / str(self.n)
        self.output.mkdir()
        return archive(self.root, self.output, "publish" if checksum else "check",
                       self.inventory, checksum)

    def test_restore_and_archive(self):
        manifest = self.store.path("checkpoints", self.version) / "manifest.json"
        original = manifest.read_bytes()
        report = self.run_archive()
        self.assertEqual((report["count"], report["matched"]), (2, 1))
        self.assertFalse((self.root / "checkpoints/payloads").exists())
        self.assertFalse((self.output / "registration.json").exists())
        with patch("shutil.copy2", side_effect=AssertionError("unexpected copy")):
            for _ in range(2):
                self.run_archive(report["plan_sha256"])
                rows = json.loads((self.output / "registration.json").read_text())
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["versionId"], self.version)
                self.assertEqual(manifest.read_bytes(), original)
                for source, row in zip((self.a, self.b), rows, strict=True):
                    path = self.store.checkpoint_path(row["versionId"])
                    self.assertTrue(path.samefile(source))
                    self.assertEqual(path.stat().st_nlink, 2)
                    self.assertEqual(row["locations"][0]["path"], str(path))
                training = self.store.read("checkpoints", rows[1]["versionId"])["recipe"]["training"]
                self.assertEqual(training, {"provenance": "unknown",
                                            "transferred_filename": "synthetic/epoch_2.pt"})
        self.a.unlink()
        self.b.unlink()
        self.assertEqual([self.store.checkpoint_path(r["versionId"]).read_bytes() for r in rows],
                         [b"one", b"two"])

    def test_extra_directory(self):
        (self.source / "unexpected").mkdir()
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_archive()

    def test_pending_publication(self):
        (self.root / ".working/publication/pending").mkdir()
        with self.assertRaisesRegex(ValueError, "Pending publication"):
            self.run_archive()

    def test_changed_source_rejected_before_writing(self):
        check = self.run_archive()
        timestamp = self.b.stat().st_mtime_ns
        self.b.write_bytes(b"new")
        os.utime(self.b, ns=(timestamp, timestamp))
        with self.assertRaisesRegex(ValueError, "Reviewed plan changed"):
            self.run_archive(check["plan_sha256"])
        self.assertFalse((self.root / "checkpoints/payloads").exists())

    def test_crash_before_link_resumes(self):
        check = self.run_archive()
        link = os.link

        def interrupt(path, target, **kwargs):
            if path == self.b:
                raise OSError("simulated interruption")
            link(path, target, **kwargs)

        with patch("os.link", side_effect=interrupt), self.assertRaises(OSError):
            self.run_archive(check["plan_sha256"])
        self.assertFalse((self.output / "registration.json").exists())
        self.assertEqual(self.b.read_bytes(), b"two")
        self.run_archive(check["plan_sha256"])
        self.assertEqual(self.b.stat().st_nlink, 2)

    def test_ambiguous_existing_versions(self):
        self.store.register_checkpoint(self.a, {"run_id": "other"})
        with self.assertRaisesRegex(ValueError, "Ambiguous checkpoint"):
            self.run_archive()

    def test_unexpected_copy(self):
        target = payload(self.store, file_digest(self.b))
        target.parent.mkdir(parents=True)
        target.write_bytes(self.b.read_bytes())
        with self.assertRaisesRegex(ValueError, "Competing checkpoint"):
            self.run_archive()

    def test_existing_original(self):
        self.missing.write_bytes(self.a.read_bytes())
        with self.assertRaisesRegex(ValueError, "live or ambiguous"):
            self.run_archive()

    def test_duplicate_bytes(self):
        self.b.write_bytes(self.a.read_bytes())
        self.inventory = digest(inventory(self.source))
        with self.assertRaisesRegex(ValueError, "Repeated transfer"):
            self.run_archive()

    def test_linked_source(self):
        self.b.unlink()
        self.b.symlink_to(self.a)
        with self.assertRaises(ValueError):
            self.run_archive()

    def test_linked_target(self):
        (self.root / "checkpoints/payloads").symlink_to(self.home)
        with self.assertRaises(ValueError):
            self.run_archive()

    def test_extra_source(self):
        (self.inputs / "epoch_3.pt").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_archive()


if __name__ == "__main__":
    unittest.main()
