"""Real checkpoint packages and Eden-compatible receipts with tiny local fixtures."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.run_joint_seed_queue import command
from src.artifacts.epoch_receipts import EpochReceipts
from src.artifacts.lifecycle import atomic_json
from src.artifacts.store import ArtifactStore, file_digest


class EpochReceiptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = ArtifactStore(self.root / "artifacts")
        self.out = self.root / "output"
        self.out.mkdir()
        self.files = [self.root / "commit_id.txt", self.root / "diff.patch"]
        self.files[0].write_text("a" * 40)
        self.files[1].write_text("")
        self.inputs = [dict(collectionId="teacher", versionId="f" * 64)]
        self.writer = self.open_writer()

    def open_writer(self, seed=42, run_id="run"):
        return EpochReceipts(self.out, self.store, seed, run_id, 3658, self.inputs)

    def checkpoint(self, epoch, seed=42, run_id="run", extra=b""):
        step = epoch * 3658
        source = self.root / f"epoch_{epoch}.pt"
        source.write_bytes(str(epoch).encode() + extra)
        training = dict(run_id=run_id, model="nuclr", checkpoint_role="epoch",
                        code={f.name: file_digest(f) for f in self.files},
                        completed_epochs=epoch, train_step=step, config=dict(seed=seed))
        version = self.store.publish_checkpoint(source, training, remove_source=True,
                                               provenance_files=self.files)
        return dict(artifact_id=version, path=str(self.store.checkpoint_path(version)),
                    role="epoch", epoch=epoch, train_step=step)

    def outputs(self):
        manifest = json.loads((self.out / "eden-artifacts.json").read_text())
        self.assertEqual(manifest["inputs"], self.inputs)
        for item in manifest["outputs"]:
            receipt = json.loads((self.out / item["path"]).read_text())
            self.assertEqual(item["versionId"], receipt["versionId"])
        return manifest["outputs"]

    def test_all_epochs_including_final_survive_a_second_seed(self):
        with self.store.defer_checkpoint_catalog():
            for epoch in range(1, 42):
                record = self.checkpoint(epoch)
                self.writer.publish(record, epoch, epoch * 3658)
                self.assertEqual(len(self.outputs()), epoch)
        self.open_writer(43).publish(self.checkpoint(1, 43), 1, 3658)
        rows = self.outputs()
        self.assertEqual(len(rows), 42)
        self.assertEqual(rows[-2], dict(kind="checkpoint", versionId=record["artifact_id"],
                                        seed=42, epoch=41, step=149978,
                                        path=f"checkpoints/{record['artifact_id']}.json"))
        self.assertEqual(rows[-1]["seed"], 43)
        folder = self.store.path("checkpoints", rows[-2]["versionId"])
        self.assertEqual({p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()},
                         {"manifest.json", "reference.json", "checkpoint.pt",
                          "provenance/commit_id.txt", "provenance/diff.patch"})
        self.assertFalse(list(self.out.rglob("*.pt")))

    def test_resume_from_retained_versions_only(self):
        first, second = self.checkpoint(1), self.checkpoint(2)
        del first["train_step"]  # Older inherited pointers omit this field.
        atomic_json(self.root / "checkpoint_artifacts.json", dict(checkpoints={
            "epoch:2": second, "epoch:1": first, "epoch:3": self.checkpoint(3),
            "last": dict(role="last", path="last.pt"),
        }))
        resumed = self.open_writer(run_id="resumed")
        resumed.restore(self.root, 2)
        self.assertEqual([r["epoch"] for r in self.outputs()], [1, 2])
        resumed.publish(self.checkpoint(3, run_id="resumed"), 3, 3 * 3658)
        self.assertEqual([r["epoch"] for r in self.outputs()], [1, 2, 3])

    def test_interrupted_snapshot_retries_once_and_rejects_replacement(self):
        self.writer.publish(self.checkpoint(1), 1, 3658)
        second = self.checkpoint(2)
        with patch.object(self.writer, "_write", side_effect=OSError()):
            with self.assertRaises(OSError):
                self.writer.publish(second, 2, 7316)
        self.assertEqual(len(self.outputs()), 1)
        self.open_writer().publish(second, 2, 7316)
        self.open_writer().publish(second, 2, 7316)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.open_writer().publish(self.checkpoint(2, extra=b"changed"), 2, 7316)
        self.assertEqual(len(self.outputs()), 2)

    def test_incomplete_package_and_stale_resume_are_refused(self):
        self.writer.publish(self.checkpoint(1), 1, 3658)
        with self.assertRaisesRegex(ValueError, "ahead"):
            self.open_writer().restore(self.root, 0)
        self.files.pop()
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.writer.publish(self.checkpoint(2), 2, 7316)
        self.assertEqual(len(self.outputs()), 1)

    def test_wrong_seed_run_epoch_role_path_step_gap_or_corrupt_payload(self):
        first = self.checkpoint(1)
        for record in [None, self.checkpoint(1, 43), self.checkpoint(1, run_id="other"),
                       self.checkpoint(2), dict(first, role="last"), dict(first, path="last.pt"),
                       dict(first, train_step=0)]:
            with self.assertRaises(ValueError):
                self.writer.publish(record, 1, 3658)
        with self.assertRaisesRegex(ValueError, "preceding"):
            self.writer.publish(self.checkpoint(2), 2, 7316)
        Path(first["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.writer.publish(first, 1, 3658)
        self.assertFalse((self.out / "eden-artifacts.json").exists())

    def test_training_command_opt_in_does_not_change_scientific_settings(self):
        args = SimpleNamespace(workers=56, grouped_loss=True, indexed_windows=False,
                               ram_windows=True, ram_preload_workers=24,
                               artifact_root=self.store.root, deadline_unix=123, publish_epochs=False)
        original = command(args, 42, self.root)
        self.assertNotIn("--publish-epochs", original)
        args.publish_epochs = True
        enabled = command(args, 42, self.root)
        enabled.remove("--publish-epochs")
        self.assertEqual(enabled, original)


if __name__ == "__main__":
    unittest.main()
