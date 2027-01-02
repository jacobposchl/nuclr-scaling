"""File-only fixtures for the working-storage audit. No training or tracking."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_working_storage as audit
from scripts import verify_permanent_inventory as permanent
from src.artifacts.store import ArtifactStore, file_digest


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.root = self.home / "artifacts"
        self.work = self.root / ".working"
        self.source = self.work / "extraction/group/trial/session-1"
        self.source.mkdir(parents=True)
        self.store = ArtifactStore(self.root)
        for name in ("collections", "analyses", "checkpoints"):
            (self.root / name).mkdir()
        weight = self.home / "epoch.pt"
        weight.write_bytes(b"checkpoint")
        self.weight = self.store.publish_checkpoint(weight, {"run_id": "sample", "completed_epochs": 3})
        self.payload = self.store.checkpoint_path(self.weight)
        self.last = self.work / "legacy-resume/runs/one/last.pt"
        self.last.parent.mkdir(parents=True)
        self.last.write_bytes(self.payload.read_bytes())
        self.other = self.last.with_name("best.pt")
        self.other.write_bytes(b"different!")
        with self.store.build("collections", {"input": "test"}) as (stage, self.version):
            sub = stage / "session-1"
            sub.mkdir()
            (sub / "units.json").write_bytes(b"[]")
            (sub / "windows.json").write_bytes(b"[1]")
            (sub / "embeddings.h5").write_bytes(b"content")
        self.published = self.store.path("collections", self.version) / "session-1"
        os.link(self.published / "units.json", self.source / "units.json")
        os.link(self.published / "windows.json", self.source / "windows.json")
        (self.source / "embeddings.h5").write_bytes(b"content")
        (self.source / "complete.json").write_bytes(b"only record")
        (self.source / "shortcut").symlink_to(self.root / "collections")
        (self.source / "missing").symlink_to("absent")
        (self.source / "private").mkdir()
        self.shared = self.work / "packages/example/checkpoint.pt"
        self.shared.parent.mkdir(parents=True)
        os.link(self.payload, self.shared)
        with permanent.directory(self.root) as root:
            self.pin = permanent.pin(permanent.index(root))

    def out(self):
        return Path(tempfile.mkdtemp(dir=self.home))

    def run_audit(self, pin=None, workers=3, **opts):
        output = self.out()
        result = audit.run(self.root, output, "betty", "a" * 32, pin or self.pin, workers, **opts)
        self.assertEqual(file_digest(output / audit.WEIGHT_REPORT), result["weightsSha256"])
        self.assertEqual(file_digest(output / audit.DETAIL), result["compressedSha256"])
        with gzip.open(output / audit.DETAIL) as f:
            raw = f.read()
        self.assertEqual(len(raw), result["evidenceBytes"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), result["evidenceSha256"])
        self.assertEqual(json.loads((output / audit.REPORT).read_text()), result)
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(rows), result["entries"])
        self.rows = {r["path"]: r for r in rows}
        return result

    def item(self, path):
        return self.rows[path.relative_to(self.work).as_posix()]

    def test_full_verifier_state_and_pinned_cross_worker_identity(self):
        original = permanent.run(self.root, self.out(), "betty", "b" * 32, self.pin, 2)
        prior = self.run_audit(workers=1, baseline_device=original["observedDevice"],
                               root_inode=original["rootInode"], expected_state=original["stateSha256"])
        again = self.run_audit()
        self.assertEqual(prior["stateSha256"], original["stateSha256"])
        for key in ("sourceSha256", "evidenceSha256", "stateSha256"):
            self.assertEqual(prior[key], again[key])
        portable = self.run_audit(baseline_device=original["observedDevice"] + 1,
                                  root_inode=original["rootInode"])
        self.assertEqual(prior["sourceSha256"], portable["sourceSha256"])
        self.assertNotEqual(prior["stateSha256"], portable["stateSha256"])
        with self.assertRaises(ValueError):
            self.run_audit(baseline_device=2, root_inode=1)

    def test_shared_payloads_never_read_model_or_session_bytes_for_identity(self):
        read_paths = []
        actual = audit.content_digest

        def observe(fd, path, expected):
            read_paths.append(path)
            return actual(fd, path, expected)

        with patch.object(audit, "content_digest", side_effect=observe):
            report = self.run_audit()
        for basename in ("units.json", "windows.json"):
            item = self.item(self.source / basename)
            self.assertEqual(item["match"], "same_inode")
            self.assertEqual(item["anchor"]["versionId"], self.version)
            self.assertEqual(item["anchor"]["path"], (self.published / basename).relative_to(self.root).as_posix())
            self.assertEqual(item["decision"], "review")
            self.assertEqual(item["unknownLinks"], 0)
            self.assertFalse(any(path.endswith(basename) for path in read_paths))
        self.assertEqual(self.item(self.source / "embeddings.h5")["match"], "same_bytes")
        self.assertEqual(self.item(self.source / "complete.json")["decision"], "retain")
        self.assertEqual(self.item(self.source / "shortcut")["kind"], "symlink")
        self.assertEqual(self.item(self.source / "missing")["target"], "absent")
        self.assertEqual(self.item(self.source / "private")["kind"], "directory")
        self.assertEqual(self.item(self.shared)["decision"], "retain")
        self.assertEqual(self.item(self.shared)["match"], "same_inode")
        self.assertEqual(self.item(self.last)["match"], "same_bytes")
        self.assertEqual(self.item(self.last)["decision"], "retain")
        self.assertEqual(self.item(self.last)["anchor"]["versionId"], self.weight)
        self.assertEqual(self.item(self.other)["match"], "no_match")
        self.assertEqual(report["groups"]["extraction"]["independentCandidateBytes"],
                         (self.source / "embeddings.h5").stat().st_blocks * 512)

    def test_unaccounted_and_protected_links_never_candidates(self):
        os.link(self.published / "units.json", self.home / "extra")
        self.run_audit()
        self.assertEqual(self.item(self.source / "units.json")["unknownLinks"], 1)
        self.assertEqual(self.item(self.source / "units.json")["decision"], "retain")
        self.run_audit(protect=["extraction/group", "legacy-resume"])
        self.assertEqual(self.item(self.source / "windows.json")["decision"], "protected")
        self.assertIsNone(self.item(self.last)["sha256"])
        with self.assertRaises(ValueError):
            self.run_audit(protect=["../other"])

    def test_no_unique_removal_or_inference_from_same_size(self):
        (self.source / "embeddings.h5").write_bytes(b"changed")
        self.run_audit()
        item = self.item(self.source / "embeddings.h5")
        self.assertEqual(item["match"], "no_match")
        self.assertIsNone(item["anchor"])
        self.assertEqual(item["decision"], "retain")
        self.run_audit(compare_gib=0)
        self.assertEqual(self.item(self.last)["match"], "deferred")

    def test_tampered_permanent_data_rejected(self):
        self.payload.write_bytes(b"different!")
        with self.assertRaisesRegex(ValueError, "Changed permanent copy"):
            self.run_audit()

    def test_pin_and_state_mismatch(self):
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_audit(pin="f" * 64)
        with self.assertRaisesRegex(ValueError, "state differs"):
            self.run_audit(expected_state="e" * 64)

    def test_linked_permanent_file_denied(self):
        path = self.published / "windows.json"
        path.unlink()
        path.symlink_to(self.source / "windows.json")
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_unsafe_output_or_input_refused(self):
        with self.assertRaises(ValueError):
            audit.run(self.root, self.source, "betty", "a" * 32, self.pin, 1)
        link = self.home / "linked"
        link.symlink_to(self.root)
        with self.assertRaises(ValueError):
            audit.run(link, self.out(), "betty", "a" * 32, self.pin, 1)
