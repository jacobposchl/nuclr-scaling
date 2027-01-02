"""Retiring a trainer preserves epoch lookups without moving future writes."""

import json
from pathlib import Path
import tempfile
import unittest

from src.artifacts.checkpoint_discovery import checkpoint_records
from src.artifacts.lifecycle import archived_record, resolve_path, working_path
from src.artifacts.store import ArtifactStore


class ArchivedReceipts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = ArtifactStore(Path(temp.name) / "artifacts")
        self.root = self.store.root
        self.directory = self.root / ".working/pretraining/run/checkpoints/model"
        self.logical = self.directory / "epoch_2.pt"
        source = self.root.parent / "weights.pt"
        source.write_bytes(b"sample")
        self.version = self.store.publish_checkpoint(
            source, {"run_id": "trial", "completed_epochs": 2})
        self.payload = self.store.checkpoint_path(self.version)
        self.receipt = self.archive(1)

    def archive(self, number):
        row = {"role": "epoch", "epoch": 2, "artifact_id": self.version,
               "path": str(self.payload)}
        content = {"schema_version": 1, "run_id": "trial", "checkpoints": {"epoch:2": row}}
        recipe = {"operation": "working_runs_archive_v1", "example": number}
        relative = Path("records/pretraining/run/checkpoints/model/checkpoint_artifacts.json")
        with self.store.build("analyses", recipe) as (stage, version):
            (stage / relative).parent.mkdir(parents=True)
            (stage / relative).write_text(json.dumps(content))
        return self.store.path("analyses", version) / relative

    def test_lookup_and_discovery(self):
        self.assertEqual(resolve_path(self.logical, self.root), self.payload)
        self.assertEqual(self.store.checkpoint_id_for_path(self.logical), self.version)
        records = checkpoint_records(self.directory, self.root, epochs_only=True)
        self.assertEqual([(r["epoch"], r["path"]) for r in records], [(2, str(self.payload))])
        self.assertFalse(self.directory.exists())
        self.assertEqual(working_path(self.directory, self.root), self.directory)
        self.assertEqual(resolve_path(self.directory / "last.pt", self.root), self.directory / "last.pt")

    def test_active_directory_supersedes_archive(self):
        self.directory.mkdir(parents=True)
        self.assertEqual(resolve_path(self.logical, self.root), self.logical)
        self.assertEqual(checkpoint_records(self.directory, self.root), [])

    def test_reject_damaged_or_conflicting_receipts(self):
        self.receipt.write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            resolve_path(self.logical, self.root)

    def test_package_inventory_is_read_from_archive(self):
        pointer = self.root / ".working/packages/dataset/subset/package.json"
        recipe = {"operation": "preserve_working_packages_v1"}
        relative = Path("records/dataset/subset/package.json")
        with self.store.build("analyses", recipe) as (stage, version):
            (stage / relative).parent.mkdir(parents=True)
            (stage / relative).write_text("{}")
        self.assertEqual(archived_record(self.root, pointer),
                         self.store.path("analyses", version) / relative)
        pointer.parent.mkdir(parents=True)
        self.assertEqual(archived_record(self.root, pointer), pointer)

    def test_ambiguous_history(self):
        self.archive(2)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            resolve_path(self.logical, self.root)
