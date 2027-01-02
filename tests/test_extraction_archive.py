"""Tiny CPU fixtures for provenance archival and historical selection."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import extraction_archive as archive
from src.artifacts.store import ArtifactStore, digest, write_json


class ExtractionArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.store = ArtifactStore(self.base / "artifacts")
        self.source = self.store.root / "extraction_runs"
        self.configs = [Path("configs/analyses") / (key + ".json") for key in archive.CONFIGS]
        self.member = json.loads(self.configs[0].read_text())["archive_member"]
        self.run = self.member.split("/")[0]
        self.rows = []
        for epoch in (2, 1):
            label = f"epoch-{epoch}"
            with self.store.build("collections", {"epoch": epoch}, label) as (stage, version):
                write_json(stage / "index.json", {})
                shard = stage / "session-00000"
                shard.mkdir()
                (shard / "embeddings.h5").write_text(label)
                write_json(shard / "units.json", [{"unit_uid": "shared"}])
                write_json(shard / "windows.json", [{"start": 0, "end": 20}])
            folder = self.store.path("collections", version)
            self.rows.append(dict(epoch=epoch, collection_id=version, label=label, path=str(folder)))
        for run in (self.run, "replica"):
            root = self.source / run
            for row in self.rows:
                session = root / row["collection_id"] / "session-00000"
                session.mkdir(parents=True)
                for name in archive.PAYLOADS:
                    os.link(Path(row["path"]) / session.name / name, session / name)
                if run == "replica":
                    os.link(self.source / self.run / session.relative_to(root) / "complete.json",
                            session / "complete.json")
                else:
                    write_json(session / "complete.json", row)
            write_json(root / "collections.json", self.rows)
            write_json(root / "completed.json", {"collections": self.rows})
            (root / "extraction.log").write_text("original")
        self.expected = digest(archive.inventory(self.store))
        self.provenance = digest(archive.inspect_source(self.store, self.expected)[2])

    def run_job(self, mode, *extra, error=None):
        output = Path(tempfile.mkdtemp(dir=self.base))
        args = [sys.executable, "-B", "-m", "scripts.archive_extraction_runs", "--mode", mode,
                "--inventory-sha256", self.expected, "--host", "workstation",
                "--store", str(self.store.root), *extra]
        if mode != "check":
            args.extend(["--provenance-sha256", self.provenance])
        env = dict(os.environ, EDEN_OUTPUT_DIR=str(output), WANDB_MODE="disabled", CUDA_VISIBLE_DEVICES="")
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, env=env)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertEqual(list(output.iterdir()), [])
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((output / "archive-summary.json").read_text())
        self.assertEqual((report["payload_links"], report["provenance_files"]), (12, 10))
        self.assertFalse((self.store.root / "catalog").exists())
        if mode == "publish":
            row, = json.loads((output / "registration.json").read_text())
            self.published = Path(row["locations"][0]["path"])
            facts = row["metadata"]
            selected = dict(versionId=row["versionId"], kind="analysis", path=str(self.published),
                            filesSha256=facts["filesSha256"], parentsSha256=digest(facts["parents"]))
            self.handoff = json.dumps(dict(project="nuclr-scaling", schema_version=1,
                                           host="workstation", versions=[selected]))
        return report

    def test_publication_selection_and_retirement(self):
        self.assertEqual(self.run_job("check")["provenance_sha256"], self.provenance)
        self.run_job("publish")
        self.run_job("publish", error="already exists")
        handoff = ["--eden-inputs", self.handoff]
        self.run_job("verify", *handoff, "--require-retired", error="Source still present")
        verified = self.run_job("verify", *handoff)
        self.assertEqual(len(verified["selections"]), 3)
        for config in self.configs:
            with patch.object(sys, "argv", ["reader", "--config", str(config), "--store",
                                           str(self.store.root), "--host", "workstation", *handoff]):
                selected = archive.analysis_config("test")
            self.assertEqual(selected["collections"], str(self.published / self.member))
            self.assertEqual(selected["archive_id"], self.published.name)
        archived = self.published / self.run / "extraction.log"
        original = self.source / self.run / "extraction.log"
        self.assertFalse(archived.samefile(original))
        original.write_text("modified")
        self.assertEqual(archived.read_text(), "original")
        self.run_job("verify", *handoff, error="inventory mismatch")
        shutil.rmtree(self.source)
        after = self.run_job("verify", *handoff, "--require-retired")
        self.assertEqual(verified["selections"], after["selections"])
        (self.published / self.member).write_text("[]")
        self.run_job("verify", *handoff, "--require-retired", error="Changed archive receipt")

    def test_reviewed_retired_metadata_only(self):
        from src.artifacts.collection_dedup import scan

        self.run_job("check", "--state-sha256", "0" * 64, error="requires --mode verify")
        self.run_job("publish")
        args = ["--eden-inputs", self.handoff, "--require-retired"]
        shutil.rmtree(self.source)
        folders = [Path(row["path"]) / "session-00000" for row in self.rows]
        for name in ("units.json", "windows.json"):
            first, second = sorted((p / name for p in folders), key=lambda p: p.stat().st_mtime_ns)
            first.chmod(first.stat().st_mode & 0o444)
            second.unlink()
            os.link(first, second)

        def reviewed(**kwargs):
            pin = digest(scan(self.store.root))
            return self.run_job("verify", *args, "--state-sha256", pin, **kwargs)

        self.run_job("verify", *args, error="identities differ")
        self.run_job("verify", *args, "--state-sha256", "0" * 64, error="Unexpected collection state")
        self.assertEqual(reviewed()["state_sha256"], digest(scan(self.store.root)))
        # A new pin alone cannot approve a change to the archived access policy.
        mode = first.stat().st_mode & 0o444
        first.chmod(mode ^ 0o040)
        reviewed(error="Unverified shared collection metadata")
        first.chmod(mode)
        os.link(first, self.base / "external")
        reviewed(error="identities differ")
        (self.base / "external").unlink()
        os.link(folders[0] / "embeddings.h5", self.base / "external")
        reviewed(error="identities differ")

    def test_rejects_changed_evidence_even_with_preserved_metadata(self):
        log = self.source / self.run / "extraction.log"
        info = log.stat()
        log.write_text("modified")
        os.utime(log, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.run_job("publish", error="Provenance digest mismatch")
        self.assertFalse((self.store.root / "analyses").exists())

    def test_fail_closed_on_changed_inventory_or_detached_shard(self):
        (self.source / "unexpected").touch()
        self.run_job("publish", error="Unexpected top-level entry")
        (self.source / "unexpected").unlink()
        row = self.rows[0]
        payload = self.source / self.run / row["collection_id"] / "session-00000/embeddings.h5"
        data = payload.read_bytes()
        payload.unlink()
        payload.write_bytes(data)
        self.expected = digest(archive.inventory(self.store))
        self.run_job("publish", error="Unexpected external link")
        self.assertFalse((self.store.root / "analyses").exists())

    def test_legacy_lists_and_conflicts(self):
        config = self.base / "legacy.json"
        document = {"collections": str(self.source / self.member), "store": str(self.store.root)}
        write_json(config, document)
        with patch.object(sys, "argv", ["reader", "--config", str(config)]):
            self.assertEqual(archive.analysis_config("test"), document)
        write_json(self.source / self.run / "completed.json", {"collections": []})
        self.run_job("publish", error="conflicting completion")
        (self.source / self.run / "linked").symlink_to(config)
        self.run_job("check", error="Unexpected owner, type or filesystem")
