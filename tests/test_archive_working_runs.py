"""File-only Linux fixtures for the working-run archive."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.archive_working_runs import archive, inventory, MAP, owned, RECEIPT
from src.artifacts import lifecycle
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


class WorkingRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.root = self.home / "artifacts"
        self.source = self.root / ".working"
        self.store = ArtifactStore(self.root)
        self.out = None
        self.vc = self.source / "pretraining/vc/checkpoints/run1/last.pt"
        self.vc.parent.mkdir(parents=True)
        self.vc.write_bytes(b"VC bytes")
        self.vc_sha = file_digest(self.vc)
        self.vc_id = self.store.register_checkpoint(self.vc, {"family": "NuCLR", "epoch": 3})
        retained = self.home / "epoch.pt"
        retained.write_bytes(b"retained")
        epoch = self.store.publish_checkpoint(retained, {
            "family": "NuCLR", "completed_epochs": 3, "checkpoint_role": "epoch", "run_id": "run1"})
        self.epoch = self.store.checkpoint_path(epoch)
        row = dict(artifact_id=epoch, epoch=3, path=str(self.epoch), role="epoch")
        write_json(self.vc.parent / RECEIPT, {"run_id": "run1", "checkpoints": {"epoch:3": row}})
        with self.store.build("collections", {"task": "sample"}) as (stage, version):
            write_json(stage / "index.json", {})
            (stage / "session-1").mkdir()
            (stage / "session-1/embeddings.h5").write_bytes(b"published")
        shard = self.root / "collections" / version / "session-1/embeddings.h5"
        self.shard = self.source / "extraction" / version / "session-1/embeddings.h5"
        self.shard.parent.mkdir(parents=True)
        os.link(shard, self.shard)
        for run in ["run2", "run3"]:
            best = self.home / run
            best.write_bytes(run.encode())
            training = dict(run_id=run, family="ZEN", checkpoint_role="best", completed_epochs=8,
                            train_step=100, config={"seed": 4},
                            parents=[{"kind": "collections", "id": version}])
            checkpoint = self.store.publish_checkpoint(best, training)
            folder = self.source / "training/checkpoints" / run
            folder.mkdir(parents=True)
            os.link(self.store.checkpoint_path(checkpoint), folder / "best.pt")
            (folder / "last.pt").write_bytes(b"final" if run == "run2" else best.read_bytes())
        self.last = self.source / "training/checkpoints/run2/last.pt"
        self.log = self.source / "training.log"
        self.log.write_bytes(b"original")
        (self.source / "package-import").mkdir()
        (self.source / "packages").mkdir()
        (self.source / "packages/leave-alone").write_bytes(b"package")
        (self.source / "link-to-root").symlink_to(self.root)
        (self.source / "broken").symlink_to("no-such-file")
        self.inv = digest(inventory(self.source)[0])

    def run_mode(self, mode, proof=None, retired=False, absent=False, state_sha256=None):
        self.out = Path(tempfile.mkdtemp(dir=self.home))
        store = self.store
        if mode == "verify":
            store = ArtifactStore(self.root, inputs=self.handoff)
        summary = archive(store, self.out, mode, self.inv, self.vc_id, self.vc_sha, proof,
                          retired, absent, state_sha256)
        if mode == "publish":
            item, weight = json.loads((self.out / "registration.json").read_text())
            meta = item["metadata"]
            self.handoff = {item["versionId"]: dict(kind="analysis", path=item["locations"][0]["path"],
                                                    filesSha256=meta["filesSha256"],
                                                    parentsSha256=digest(meta["parents"]))}
            self.folder = Path(item["locations"][0]["path"])
            self.weight = weight["versionId"]
        return summary

    def test_no_source_mutation_and_cold_lookup(self):
        check = self.run_mode("check")
        self.assertEqual((check["comparisons"], check["identical"], check["aliases"]), (2, 1, 1))
        self.assertFalse((self.root / "analyses").exists())
        self.assertFalse((self.root / "checkpoints/payloads").exists())
        plan = json.loads((self.out / MAP).read_text())
        proof = digest(plan)
        self.assertEqual(check["plan_sha256"], proof)
        for mode in ("publish", "publish", "verify"):
            self.assertEqual(self.run_mode(mode, proof)["archive_id"], check["archive_id"])
            self.assertEqual(digest(inventory(self.source)[0]), self.inv)
            self.assertEqual(self.vc.stat().st_nlink, 2)
            self.assertEqual(self.last.stat().st_nlink, 2)
        self.assertEqual(self.store.checkpoint_path(self.vc_id), owned(self.store, self.vc_sha))
        self.assertEqual((self.folder / "records/training.log").read_bytes(), self.log.read_bytes())
        self.assertFalse((self.folder / "records/training.log").samefile(self.log))
        self.assertFalse(os.path.lexists(self.folder / "records/broken"))
        self.assertFalse((self.folder / "records/packages").exists())
        self.assertEqual(plan["entries"]["link-to-root"][-1], str(self.root))
        self.assertEqual(plan["entries"]["broken"][-1], "no-such-file")
        self.assertEqual(plan["entries"], inventory(self.source)[0])
        facts = self.store.read("checkpoints", self.weight)["recipe"]["training"]
        self.assertEqual((facts["run_id"], facts["checkpoint_role"], facts["config"]["seed"]),
                         ("run2", "last", 4))
        self.assertNotIn("completed_epochs", facts)
        self.assertNotIn("train_step", facts)
        with self.assertRaisesRegex(ValueError, "still present"):
            self.run_mode("verify", proof, retired=True)
        held = self.source.rename(self.home / "held")
        logical = self.root / ".working/pretraining/vc/checkpoints/run1/epoch_3.pt"
        with self.assertRaisesRegex(ValueError, "surviving payload links"):
            self.run_mode("verify", proof, retired=True)
        with patch.object(lifecycle, "resolve_path", return_value=self.epoch):
            self.assertTrue(self.run_mode("verify", proof, absent=True)["require_absent"])
        shutil.rmtree(held)  # Disposable synthetic fixture only.
        if hasattr(lifecycle, "checkpoint_receipt"):
            self.assertEqual(lifecycle.resolve_path(logical, self.root), self.epoch)
            self.run_mode("verify", proof, retired=True)
        else:
            # Exercise the post-retirement check independently of a newer reader.
            with patch.object(lifecycle, "resolve_path", return_value=self.epoch) as resolve:
                self.run_mode("verify", proof, retired=True)
                resolve.assert_called_once_with(logical, self.root)
        self.assertEqual(self.store.checkpoint_path(self.weight).read_bytes(), b"final")
        self.assertEqual(self.store.checkpoint_path(self.vc_id).read_bytes(), b"VC bytes")
        self.assertFalse(self.source.exists())

    def test_retired_metadata_pin_and_empty_workspace(self):
        from src.artifacts.collection_dedup import scan

        paths = []
        for i in range(2):
            with self.store.build("collections", {"replica": i}) as (stage, version):
                (stage / "session-2").mkdir()
                write_json(stage / "session-2/units.json", [{"unit_uid": "u1"}])
            path = self.store.path("collections", version) / "session-2/units.json"
            os.utime(path, ns=(10**9, (1 + i) * 10**9))
            paths.append(path)
        donor, original = paths
        working = self.source / "extraction" / version / "session-2/units.json"
        working.parent.mkdir(parents=True)
        os.link(original, working)
        self.inv = digest(inventory(self.source)[0])
        plan = self.run_mode("check")["plan_sha256"]
        self.run_mode("publish", plan)
        shutil.rmtree(self.source)
        original.unlink()
        donor.chmod(donor.stat().st_mode & 0o444)
        os.link(donor, original)
        pin = digest(scan(self.root))

        def verify(state=pin):
            return self.run_mode("verify", plan, retired=True, state_sha256=state)

        with self.assertRaisesRegex(ValueError, "surviving payload links"):
            verify(None)
        self.source.mkdir()
        with self.assertRaisesRegex(ValueError, "still present"):
            verify(None)
        with self.assertRaisesRegex(ValueError, "requires --mode verify"):
            self.run_mode("verify", plan, absent=True, state_sha256=pin)
        with self.assertRaisesRegex(ValueError, "Unexpected collection state"):
            verify("0" * 64)
        self.assertEqual(verify()["state_sha256"], pin)
        (self.source / "new").touch()
        with self.assertRaisesRegex(ValueError, "not empty"):
            verify()
        self.source.rename(self.home / "new-run")
        empty = self.home / "empty"
        empty.mkdir()
        self.source.symlink_to(empty)
        with self.assertRaisesRegex(ValueError, "direct owned path"):
            verify()
        self.source.unlink()
        os.link(self.store.checkpoint_path(self.weight), self.home / "other-weight")
        with self.assertRaisesRegex(ValueError, "surviving payload links"):
            verify()
        (self.home / "other-weight").unlink()
        os.utime(donor, ns=(10**9, 3 * 10**9))
        with self.assertRaisesRegex(ValueError, "Unverified shared collection metadata"):
            verify(digest(scan(self.root)))

    def test_changed_bytes_and_replaced_source(self):
        proof = self.run_mode("check")["plan_sha256"]
        before = self.log.stat()
        self.log.write_bytes(b"modified")
        os.utime(self.log, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "plan changed"):
            self.run_mode("publish", proof)
        self.assertFalse((self.root / "analyses").exists())
        self.log.unlink()
        self.log.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_mode("publish", proof)

    def test_missing_best(self):
        self.last.with_name("best.pt").unlink()
        self.inv = digest(inventory(self.source)[0])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.run_mode("check")

    def test_bad_link_or_changed_collection(self):
        self.shard.write_bytes(b"damaged")
        self.inv = digest(inventory(self.source)[0])
        with self.assertRaisesRegex(ValueError, "collection link"):
            self.run_mode("check")

    def test_extra_link(self):
        os.link(self.log, self.home / "other")
        with self.assertRaises(ValueError):
            self.run_mode("check")

    def test_wrong_vc_identity(self):
        self.vc_sha = "0" * 64
        with self.assertRaisesRegex(ValueError, "Registered last"):
            self.run_mode("check")

    def test_conflicting_target(self):
        proof = self.run_mode("check")["plan_sha256"]
        existing = owned(self.store, file_digest(self.last))
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Competing"):
            self.run_mode("publish", proof)
        self.assertEqual(existing.read_bytes(), b"bad")

    def test_reject_symlink_at_payload_directory(self):
        proof = self.run_mode("check")["plan_sha256"]
        (self.root / "checkpoints/payloads").symlink_to(self.home)
        with self.assertRaises(ValueError):
            self.run_mode("publish", proof)
        self.assertFalse((self.home / self.vc_sha).exists())

    def test_rerun_after_interrupted_publication(self):
        proof = self.run_mode("check")["plan_sha256"]
        with patch("shutil.copy2", side_effect=OSError("interruption")), self.assertRaises(OSError):
            self.run_mode("publish", proof)
        self.assertFalse((self.out / "registration.json").exists())
        self.run_mode("publish", proof)
        self.run_mode("verify", proof)
        (self.folder / "records/training.log").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Corrupt archived record"):
            self.run_mode("verify", proof)
