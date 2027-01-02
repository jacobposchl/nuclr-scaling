"""Linux file-only tests for historical catalog preservation."""

import fcntl
import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.archive_catalog_history import archive, MAP, WORK_SUMMARY, WORK_LOG, held_path, locked, pinned
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "artifacts"
        self.src = self.root / "catalog"
        self.working = self.root / ".working"
        self.history = self.src / "migration"
        self.record = self.history / "run.wandb"
        (self.history / "empty").mkdir(parents=True)
        self.working.mkdir()
        (self.root / "analyses").mkdir()
        (self.root / "checkpoints").mkdir()
        self.record.write_bytes(b"private provenance")
        (self.history / "to-root").symlink_to(self.root)
        (self.history / "missing").symlink_to("missing-original")
        self.old = self.base / "legacy"
        self.inner = self.base / "intermediate"
        self.locations = {str(self.old): str(self.inner), str(self.inner): str(self.history)}
        self.write_locations()
        self.store = ArtifactStore(self.root)
        self.handoff = None

    def write_locations(self):
        write_json(self.src / "locations.json", {"schema_version": 1, "locations": self.locations})

    def run_mode(self, mode="check", pins=None, **options):
        self.out = Path(tempfile.mkdtemp(dir=self.base))
        store = self.store if mode != "verify" else ArtifactStore(self.root, inputs=self.handoff)
        if pins:
            options.update(inventory_sha=pins["inventory_sha256"], plan_sha=pins["plan_sha256"])
        result = archive(store, self.out, "betty", mode, **options)
        if mode == "publish":
            [item] = json.loads((self.out / "registration.json").read_text())
            self.assertEqual(item["locations"][0]["host"], "betty")
            self.folder = Path(item["locations"][0]["path"])
            self.handoff = {item["versionId"]: dict(kind="analysis", path=str(self.folder),
                                                    filesSha256=item["metadata"]["filesSha256"],
                                                    parentsSha256=digest(item["metadata"]["parents"]))}
        return result

    def test_private_bytes_empty_directories_inert_links_and_retired_read(self):
        before = file_digest(self.record)
        proof = self.run_mode()
        self.assertEqual((proof["files"], proof["directories"], proof["links"]), (2, 3, 2))
        self.assertFalse(any((self.root / "analyses").iterdir()))
        self.assertEqual(self.run_mode("publish", proof)["archive_id"], proof["archive_id"])
        self.assertEqual(self.run_mode("publish", proof)["archive_id"], proof["archive_id"])
        self.assertFalse(self.folder.stat().st_mode & 0o077)
        copy = self.folder / "records/migration/run.wandb"
        self.assertNotEqual(copy.stat().st_ino, self.record.stat().st_ino)
        self.assertEqual(file_digest(copy), before)
        self.assertTrue((copy.parent / "empty").is_dir())
        self.assertFalse(any(p.is_symlink() for p in self.folder.rglob("*")))
        plan = json.loads((self.folder / MAP).read_text())
        self.assertEqual(plan["entries"]["migration/missing"][-1], "missing-original")
        self.assertEqual(plan["entries"]["migration/to-root"][-1], str(self.root))
        self.run_mode("verify", proof)
        with self.assertRaises(ValueError):
            self.run_mode("verify", proof, retired=True)
        self.src.rename(self.base / "held")
        self.run_mode("verify", proof, retired=True, lookup=str(self.old))
        lookup = json.loads((self.out / "lookup.json").read_text())
        self.assertEqual(lookup["resolved"], str(copy.parent))
        self.assertFalse(self.src.exists())
        self.assertFalse(any(self.working.iterdir()))
        copy.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_mode("verify", proof, retired=True)

    def test_cross_worker_device_numbers_still_require_one_local_mount(self):
        a = {".": ["d", 42, 1], "a": ["f", 42, 2]}
        b = {".": ["d", 77, 1], "a": ["f", 77, 2]}
        self.assertEqual(pinned(a), pinned(b))
        b["a"][1] = 42
        with self.assertRaises(ValueError):
            pinned(b)

    def test_distinct_check_lock_and_verified_held_bytes(self):
        with locked(self.root, fcntl.LOCK_EX), locked(self.src, fcntl.LOCK_SH):
            with self.assertRaises(BlockingIOError), locked(self.src, fcntl.LOCK_EX):
                self.fail("An exclusive writer was allowed")
            proof = self.run_mode()
        self.run_mode("publish", proof)
        with self.assertRaises(ValueError):
            self.run_mode("verify", proof, held=True)
        wrapper = self.root / (".catalog-" + proof["archive_id"] + ".held")
        wrapper.mkdir(mode=0o700)
        held = wrapper / ("a" * 32)
        self.src.rename(held)
        self.assertEqual(held_path(self.root, proof["archive_id"]), held)
        (wrapper / "collision").mkdir()
        with self.assertRaises(ValueError):
            self.run_mode("verify", proof, retired=True, held=True)
        (wrapper / "collision").rmdir()
        result = self.run_mode("verify", proof, retired=True, held=True)
        self.assertTrue(result["inspect_held"])
        self.assertEqual(len(result["source_ctime_sha256"]), 64)
        record = held / self.record.relative_to(self.src)
        before = record.stat()
        record.write_bytes(b"X" * before.st_size)
        os.utime(record, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "Held catalog"):
            self.run_mode("verify", proof, retired=True, held=True)
        self.assertFalse(self.src.exists())
        self.run_mode("verify", proof, retired=True)

    def test_incomplete_publication_stays_invisible_and_cannot_be_overwritten(self):
        proof = self.run_mode()
        archive_dir = self.root / "analyses" / proof["archive_id"]
        with patch("scripts.archive_catalog_history.os.link", side_effect=OSError("cannot link")):
            with self.assertRaises(OSError):
                self.run_mode("publish", proof)
        self.assertFalse((archive_dir / "manifest.json").exists())
        self.assertFalse((self.out / "registration.json").exists())
        self.assertTrue((self.out / "publication-intent.json").is_file())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run_mode("publish", proof)
        self.assertEqual(self.record.read_bytes(), b"private provenance")

    def test_manifest_install_race_never_overwrites(self):
        proof = self.run_mode()
        archive_dir = self.root / "analyses" / proof["archive_id"]
        original = os.link

        def race(*args, **kwargs):
            (archive_dir / "manifest.json").write_bytes(b"other publisher")
            return original(*args, **kwargs)

        with patch("scripts.archive_catalog_history.os.link", side_effect=race):
            with self.assertRaises(FileExistsError):
                self.run_mode("publish", proof)
        self.assertEqual((archive_dir / "manifest.json").read_bytes(), b"other publisher")
        self.assertFalse((self.out / "registration.json").exists())

    def test_reject_alias_collision_and_changed_bytes_under_same_stat(self):
        proof = self.run_mode()
        with self.assertRaises(ValueError):
            self.run_mode("publish")
        original = self.record.stat()
        self.record.write_bytes(b"X" * original.st_size)
        os.utime(self.record, ns=(original.st_atime_ns, original.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            self.run_mode("publish", proof)
        self.assertFalse(any((self.root / "analyses").iterdir()))
        self.locations[str(self.inner)] = str(self.old)
        self.write_locations()
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            self.run_mode()

    def test_reject_links_and_unreviewed_entries(self):
        os.link(self.record, self.base / "another")
        with self.assertRaises(ValueError):
            self.run_mode()
        (self.base / "another").unlink()
        proof = self.run_mode()
        (self.history / "extra").mkdir()
        with self.assertRaises(ValueError):
            self.run_mode("publish", proof)
        self.assertFalse(any((self.root / "analyses").iterdir()))

    def test_reject_unselected_archive_and_topology_changes(self):
        proof = self.run_mode()
        self.run_mode("publish", proof)
        row = self.handoff[proof["archive_id"]]
        with patch.dict(row, {"filesSha256": "0" * 64}):
            with self.assertRaises(ValueError):
                self.run_mode("verify", proof)
        with patch.dict(row, {"parentsSha256": "0" * 64}):
            with self.assertRaises(ValueError):
                self.run_mode("verify", proof)
        (self.folder / "records" / "new").mkdir()
        with self.assertRaises(ValueError):
            self.run_mode("verify", proof)

    def test_separate_working_inspection_no_redirects_or_removals(self):
        source = self.base / "epoch.pt"
        source.write_bytes(b"published")
        version = self.store.publish_checkpoint(source, {"run_id": "run", "completed_epochs": 3,
                                                        "checkpoint_role": "epoch"})
        published = self.store.checkpoint_path(version)
        folder = self.working / "pretraining/run"
        folder.mkdir(parents=True)
        os.link(published, folder / "best.pt")
        (folder / "last.pt").write_bytes(source.read_bytes())
        (folder / "other.pt").write_bytes(b"different")
        (folder / "links").symlink_to(self.root)
        (folder / "config.yaml").write_text("resume: catalog/previous.pt")
        item = {"role": "epoch", "epoch": 3, "artifact_id": version, "path": str(published)}
        write_json(folder / "checkpoint_artifacts.json", {"run_id": "run", "checkpoints": {"e": item}})
        self.locations[str(folder / "epoch_3.pt")] = str(published)
        self.write_locations()
        proof = self.run_mode(working=True)
        report = json.loads((self.out / WORK_SUMMARY).read_text())
        self.assertEqual(report["unstable_or_skipped"], {})
        self.assertEqual(report["mapped_checkpoints"], {"receipt_present": 1})
        stats = report["categories"]["pretraining"]
        self.assertEqual((stats["shared_weights"], stats["matching_weights"], stats["weights"]), (1, 1, 3))
        self.assertEqual(stats["catalog_references"], 1)
        self.assertEqual(stats["resume_candidates"], 1)
        with gzip.open(self.out / WORK_LOG, "rt") as stream:
            entries = {name: extra for name, _, _, extra in map(json.loads, stream)}
        self.assertEqual(entries["pretraining/run/last.pt"]["same_bytes"]["version_id"], version)
        self.assertNotIn("same_bytes", entries["pretraining/run/other.pt"])
        self.assertFalse((folder / "epoch_3.pt").exists())
        receipt = folder / "checkpoint_artifacts.json"
        receipt.rename(self.base / "outside")
        receipt.symlink_to(self.base / "outside")
        with patch("scripts.archive_catalog_history.lifecycle.epoch_payload",
                   side_effect=AssertionError("Linked receipt was followed")):
            self.run_mode(working=True)
        report = json.loads((self.out / WORK_SUMMARY).read_text())
        self.assertEqual(report["mapped_checkpoints"], {"missing_receipt": 1})
        (folder / "last.pt").write_bytes(b"new restart state")
        self.run_mode("publish", proof)
        self.assertFalse((self.out / WORK_LOG).exists())
        self.assertEqual((folder / "last.pt").read_bytes(), b"new restart state")
