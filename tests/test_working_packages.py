"""Local CPU fixtures for verified and no-copy package preservation."""

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import packages, working_packages as archive
from src.artifacts.store import ArtifactStore, digest, file_digest, write_json


class PackagePreservationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.origin = ArtifactStore(self.home / "origin")
        self.store = ArtifactStore(self.home / "target")
        self.source = self.store.root / ".working/packages"
        self.checkpoint = self.home / "weights.pt"
        self.checkpoint.write_bytes(b"original")
        self.version = self.origin.publish_checkpoint(self.checkpoint, {"run_id": "tiny", "epoch": 1})
        recipe = {"checkpoint_id": self.version}
        parent = {"kind": "checkpoints", "id": self.version}
        with self.origin.build("collections", recipe, parents=[parent]) as (d, self.collection):
            (d / "part").mkdir()
            (d / "part/embeddings.h5").write_bytes(b"features")
        self.ready = self.package("tiny", ("checkpoints", "collections"))
        self.legacy = self.home / "external.pt"
        self.legacy.write_bytes(b"earlier")
        self.external = self.origin.register_checkpoint(self.legacy, {"run_id": "external", "epoch": 2})
        self.other = self.package("external", ("checkpoints",))
        self.legacy.unlink()
        self.incoming = self.source / ".incoming-test/artifacts/checkpoints" / self.version
        shutil.copytree(self.ready / "artifacts/checkpoints" / self.version, self.incoming)
        (self.source / "transfer-plan.json").write_text("{}")
        self.expected = digest(archive.inventory(self.source))

    def package(self, run, products):
        plan = packages.plan_package(self.origin, [run], products=products)
        folder = packages.build_package(self.origin, plan, run,
                                        output_parent=self.source / "bundle", copy=True)
        return Path(folder["path"])

    def inspect(self):
        return archive.inspect_source(self.store, self.expected)

    def existing(self):
        target = self.store.path("collections", self.collection)
        shutil.copytree(self.ready / "artifacts/collections" / self.collection, target)
        return target / "manifest.json"

    def test_promotion_and_retry(self):
        manifest = self.existing()
        write_json(manifest, dict(json.loads(manifest.read_text()), created_at="another timestamp"))
        preserved = manifest.read_bytes()
        plan = self.inspect()
        self.assertEqual(len(plan["locations"]), 3)
        self.assertEqual(len(plan["packages"]), 2)
        checksum = digest(plan)
        with patch("shutil.copy2", side_effect=AssertionError("unexpected copy")):
            for _ in range(2):
                version = archive.publish(self.store, self.inspect(), self.expected, checksum)
                self.assertEqual(archive.read_archive(self.store, version, self.expected, checksum), plan)
                self.assertEqual(len(archive.verify_products(self.store, plan)), 3)
                self.assertEqual(manifest.read_bytes(), preserved)
                self.assertTrue(self.store.checkpoint_path(self.version).samefile(
                    self.ready / "artifacts/checkpoints" / self.version / "checkpoint.pt"))
        self.assertTrue(self.incoming.is_dir())
        self.assertEqual(set(self.store.root.joinpath(".working").iterdir()), {self.source})
        self.store.root.joinpath(".working").rename(self.home / "held")
        self.assertEqual(self.store.checkpoint_path(self.external).read_bytes(), b"earlier")
        self.assertEqual(archive.read_archive(self.store, version, self.expected, checksum), plan)
        archive.verify_products(self.store, plan)
        self.assertFalse((self.store.root / ".working").exists())

    def test_wrong_plan(self):
        with self.assertRaisesRegex(ValueError, "Unexpected package plan"):
            archive.publish(self.store, self.inspect(), self.expected, "0" * 64)
        self.assertFalse((self.store.root / "checkpoints").exists())

    def test_incoming_mismatch(self):
        (self.incoming / "checkpoint.pt").write_bytes(b"mismatch")
        self.expected = digest(archive.inventory(self.source))
        with self.assertRaisesRegex(ValueError, "Incoming file"):
            self.inspect()

    def test_changed_destination(self):
        path = self.existing()
        write_json(path, dict(json.loads(path.read_text()), label="unexpected"))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.inspect()

    def test_corrupt_package_bytes(self):
        (self.ready / "artifacts/checkpoints" / self.version / "checkpoint.pt").write_bytes(b"changed!")
        self.expected = digest(archive.inventory(self.source))
        with self.assertRaises(ValueError):
            self.inspect()

    def test_no_undocumented_data(self):
        (self.source / "orphan.pt").write_bytes(b"not matched")
        self.expected = digest(archive.inventory(self.source))
        with self.assertRaisesRegex(ValueError, "Unclassified transport"):
            self.inspect()

    def test_linked_input(self):
        (self.source / "linked").symlink_to(self.other)
        with self.assertRaises(ValueError):
            self.inspect()

    def test_refuse_collision(self):
        target = self.home / "competing"
        with self.assertRaises(FileExistsError):
            with archive._new_directory(target) as stage:
                (stage / "file").write_text("incoming")
                target.mkdir()
        self.assertTrue(target.is_dir())
        self.assertFalse((target / "file").exists())

    def test_concurrent_publication(self):
        with archive.locked(self.store.root), self.assertRaises(BlockingIOError):
            with archive.locked(self.store.root):
                self.fail("competing writer entered")

    def test_cli_with_archived_selection_only(self):
        def job(mode, *args):
            dest = self.home / mode
            dest.mkdir()
            cmd = [sys.executable, "-B", "-m", "scripts.publish_working_packages",
                   "--host", "workstation", "--store", str(self.store.root),
                   "--mode", mode, "--inventory-sha256", self.expected, *args]
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    cwd=Path(__file__).resolve().parents[1],
                                    env=dict(os.environ, EDEN_OUTPUT_DIR=str(dest),
                                             CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled"))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(gzip.decompress((dest / "proof.json.gz").read_bytes()),
                             (dest / "proof.json").read_bytes())
            self.assertEqual(file_digest(dest / "proof.json"), report["plan_sha256"])
            return report
        planned = job("check")
        checksum = planned["plan_sha256"]
        published = job("publish", "--plan-sha256", checksum)
        row, = json.loads((self.home / "publish/registration.json").read_text())
        selected = dict(versionId=row["versionId"], path=row["locations"][0]["path"],
                        kind="analysis", filesSha256=row["metadata"]["filesSha256"],
                        parentsSha256=digest(row["metadata"]["parents"]))
        handoff = dict(schema_version=1, host="workstation", project="nuclr-scaling",
                       versions=[selected])
        self.store.root.joinpath(".working").rename(self.home / "removed")
        verified = job("verify", "--plan-sha256", checksum, "--eden-inputs",
                       json.dumps(handoff), "--require-retired")
        self.assertEqual(verified["archive_id"], published["archive_id"])
        self.assertFalse(self.store.root.joinpath(".working").exists())
