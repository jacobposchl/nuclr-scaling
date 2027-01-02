"""Local CPU fixtures. All artifacts and Eden records are synthetic."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.verify_permanent_inventory import bound_state, directory, index, pin, run
from src.artifacts.inputs import registration
from src.artifacts.store import ArtifactStore, digest


class TestInventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "artifacts"
        self.store = ArtifactStore(self.root)
        self.source = self.base / "epoch_1.pt"
        self.source.write_bytes(b"test-only weights")
        self.epoch = self.store.publish_checkpoint(self.source, {
            "run_id": "test", "completed_epochs": 1, "config": {"seed": 42}})
        self.old = self.store.register_checkpoint(self.source, {"family": "test"})
        self.owned = self.store.materialize_checkpoint(self.old, copy_source=False)
        self.source.unlink()
        with self.store.build("collections", {"checkpoint_id": self.old},
                              parents=[{"kind": "checkpoints", "id": self.old}]) as (stage, version):
            self.collection = version
            (stage / "session-00001").mkdir()
            (stage / "session-00001/units.json").write_text("[]")
        self.units = self.root / "collections" / self.collection / "session-00001/units.json"
        with self.store.build("analyses", {"operation": "test"},
                              parents=[{"kind": "collections", "id": version}]) as (stage, analysis):
            self.analysis = analysis
            (stage / "records").mkdir()
            (stage / "records/empty").write_bytes(b"")
        self.output = self.base / "output"
        self.output.mkdir()
        self.catalog = self.root / "catalog"
        self.catalog.mkdir()
        (self.catalog / "locations.json").write_text("not valid JSON")
        self.pin = self.compute_pin()

    def compute_pin(self):
        with directory(self.root) as fd:
            return pin(index(fd))

    def attempt(self, **kw):
        return run(self.root, self.output, "betty", "a" * 32, self.pin, 2, **kw)

    def rows(self):
        lines = (self.output / "inventory.jsonl").read_bytes().splitlines()
        return {r["versionId"]: r for r in map(json.loads, lines[1:])}

    def retry(self):
        self.output = Path(tempfile.mkdtemp(dir=self.base))

    def test_full_receipt_matches_existing_registration_and_hashes(self):
        report = self.attempt()
        data = (self.output / "inventory.jsonl").read_bytes()
        self.assertEqual(report["receiptSha256"], hashlib.sha256(data).hexdigest())
        rows = self.rows()
        self.assertEqual(report["stateSha256"], digest({k: r["stateSha256"] for k, r in rows.items()}))
        self.assertEqual(len(rows), 4)
        for k, row in rows.items():
            expected, = registration(self.store, "betty", row["metadata"]["kind"], [k])
            self.assertEqual(row["locations"], expected["locations"])
            for field, value in expected["metadata"].items():
                self.assertEqual(row["metadata"][field], value)
        self.assertEqual(rows[self.old]["locations"][0]["path"], str(self.owned))
        self.assertEqual((self.catalog / "locations.json").read_text(), "not valid JSON")
        with self.assertRaisesRegex(ValueError, "Existing"):
            self.attempt()
        self.retry()
        with self.assertRaisesRegex(ValueError, "still present"):
            self.attempt(absent=True)
        self.catalog.rename(self.base / "saved")
        self.assertEqual(self.attempt(expected_state=report["stateSha256"], absent=True)["mode"], "recheck")
        self.retry()
        self.units.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "state"):
            self.attempt(expected_state=report["stateSha256"])

    def test_corrupt_data_rejected_with_partial_evidence_and_targeted_retry(self):
        self.owned.write_bytes(b"bad")
        self.units.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Rejected"):
            self.attempt()
        rows = self.rows()
        self.assertEqual({k for k, r in rows.items() if "error" in r}, {self.old, self.collection})
        self.assertIn("SHA256 mismatch", rows[self.old]["reason"])
        self.assertEqual(json.loads((self.output / "inventory.json").read_text())["status"], "rejected")
        self.retry()
        self.units.write_text("[]")
        self.owned.write_bytes(b"test-only weights")
        self.attempt(only=[self.old, self.collection])
        self.assertEqual(set(self.rows()), {self.old, self.collection})

    def test_links_and_extra_files(self):
        self.units.parent.rename(self.base / "other")
        self.units.parent.symlink_to(self.base / "other", target_is_directory=True)
        self.owned.rename(self.base / "other-weight")
        self.owned.symlink_to(self.base / "other-weight")
        (self.root / "analyses" / self.analysis / "extra").touch()
        with self.assertRaisesRegex(ValueError, "Rejected"):
            self.attempt()
        bad = {k for k, r in self.rows().items() if "error" in r}
        self.assertEqual(bad, {self.old, self.collection, self.analysis})

    def test_bad_lineage_and_escaping_paths(self):
        f = self.root / "analyses" / self.analysis / "manifest.json"
        record = json.loads(f.read_text())
        record["parents"][0]["id"] = "0" * 64
        f.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "pin mismatch"):
            self.attempt()
        self.pin = self.compute_pin()
        with self.assertRaisesRegex(ValueError, "Rejected"):
            self.attempt()
        self.assertIn("parent", self.rows()[self.analysis]["reason"])
        self.retry()
        record["parents"][0]["id"] = self.collection
        record["files"] = {"../unsafe": "f" * 64}
        f.write_text(json.dumps(record))
        self.pin = self.compute_pin()
        with self.assertRaisesRegex(ValueError, "Rejected"):
            self.attempt()
        self.assertIn("Unsafe", self.rows()[self.analysis]["reason"])

    def test_shared_mount_binding_preserves_every_other_field(self):
        meta = (47, 10, 1, 2, 3, 4, 5, 6, 7)
        other = (80,) + meta[1:]
        state = digest([meta, {"x": meta}, meta])
        self.assertEqual(bound_state(other, {"x": other}, other, 47), state)
        self.assertNotEqual(bound_state(other, {"x": other[:-1] + (8,)}, other, 47), state)
        first = self.attempt()
        self.retry()
        inode = self.root.stat().st_ino
        opts = dict(expected_state=first["stateSha256"], baseline_device=self.root.stat().st_dev)
        with self.assertRaisesRegex(ValueError, "root inode"):
            self.attempt(**opts, root_inode=inode + 1)
        second = self.attempt(**opts, root_inode=inode)
        self.assertEqual(second["observedDevice"], second["stateDevice"])
        self.assertEqual(second["rootInode"], inode)
        self.retry()
        opts["baseline_device"] += 1
        with self.assertRaisesRegex(ValueError, "state"):
            self.attempt(**opts, root_inode=inode)

    def test_pinned_empty_archive_directories(self):
        plan = {"entries": {".": ["d"], "empty": ["d"]}, "sha256": {}}
        recipe = {"operation": "catalog_history_v1", "inventory_sha256": digest(plan["entries"]),
                  "plan_sha256": digest(plan)}
        with self.store.build("analyses", recipe) as (stage, version):
            (stage / "catalog-plan.json").write_text(json.dumps(plan))
            (stage / "records/empty").mkdir(parents=True)
        self.pin = self.compute_pin()
        self.attempt(only=[version])
        self.retry()
        (self.root / "analyses" / version / "records/empty").rmdir()
        with self.assertRaisesRegex(ValueError, "Rejected"):
            self.attempt(only=[version])

    def test_cli_is_cpu_only(self):
        args = [sys.executable, "-B", "scripts/verify_permanent_inventory.py", "--host", "betty",
                "--mode", "verify", "--store", str(self.root), "--inventory-sha256", self.pin,
                "--workers", "2"]
        env = dict(os.environ, EDEN_OUTPUT_DIR=str(self.output), EDEN_JOB_ID="b" * 32,
                   WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
        for gpu, n in (("0", "2"), ("", "1"), ("", "2")):
            result = subprocess.run(args, capture_output=True, text=True, timeout=20,
                                    env=dict(env, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS=n))
            if gpu or n == "1":
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(list(self.output.iterdir()), [])
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], "passed")


if __name__ == "__main__":
    unittest.main()
