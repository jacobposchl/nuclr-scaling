"""Offline CPU tests with tiny synthetic files and no ML dependencies."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.artifacts import packages
from src.artifacts.catalog import checkpoint_inventory, export_report
from src.artifacts.checkpoint_discovery import checkpoint_records
from src.artifacts.inputs import extraction_path, parse_handoff, registration
from src.artifacts.lifecycle import atomic_json, working_path
from src.artifacts.store import ArtifactStore, digest, file_digest
from src.artifacts.training_splits import encoder_training_splits


def split(session="train"):
    return {"schema_version": 1, "partitions": {
        "pretrain": [{"dataset_id": "VB", "sessions": [session]}],
        "eval": [{"dataset_id": "VB", "sessions": ["eval"]}]}}


def handoff(rows):
    versions = []
    for row in rows:
        facts = row["metadata"]
        versions.append({"versionId": row["versionId"], "path": row["locations"][0]["path"],
                         "parentsSha256": digest(facts["parents"]),
                         **{k: facts[k] for k in ("kind", "filesSha256", "checkpointSha256")
                            if k in facts}})
    return {"schema_version": 1, "project": "nuclr-scaling", "host": "workstation",
            "versions": versions}


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = ArtifactStore(self.root / "artifacts")
        self.training = {"run_id": "testrun1", "completed_epochs": 1, "train_step": 3,
                         "checkpoint_role": "epoch", "config": {"seed": 42}}
        self.weights = self.root / "epoch_1.pt"
        self.weights.write_bytes(b"retained")
        self.enterContext(patch.dict(os.environ, EDEN_OUTPUT_DIR=""))

    def assert_no_catalog(self):
        self.assertFalse((self.store.root / "catalog").exists())

    def artifact(self, kind, parent, recipe):
        with self.store.build(kind, recipe, parents=[parent]) as (stage, version):
            if stage:
                (stage / "result.json").write_text("{}")
        return version

    def create(self, training=None):
        checkpoint = self.store.publish_checkpoint(self.weights, training or self.training)
        collection = self.artifact("collections", {"kind": "checkpoints", "id": checkpoint},
                                   {"checkpoint_id": checkpoint})
        analysis = self.artifact("analyses", {"kind": "collections", "id": collection},
                                 {"operation": "measure", "input": collection})
        return checkpoint, collection, analysis

    def selected(self, data, *, root=None):
        return ArtifactStore(root or self.root / "other", inputs=parse_handoff(json.dumps(data), "workstation"))

    def test_all_kinds_cli_and_selected_root(self):
        versions = self.create()
        rows = []
        for kind, version in zip(("checkpoint", "collection", "analysis"), versions):
            rows.extend(registration(self.store, "workstation", kind, [version]))
        self.assertEqual(rows[0]["metadata"]["seed"], 42)
        self.assertEqual(rows[0]["metadata"]["epoch"], 1)
        copy, = registration(self.store, "workstation", "collection", [versions[1]], copy=True)
        self.assertNotIn("manifestSha256", copy["metadata"])
        self.assertEqual(copy["metadata"]["parents"], rows[1]["metadata"]["parents"])
        data = handoff(rows)
        selected = self.selected(data)
        self.assertEqual({m["id"] for m in selected.list()}, set(versions))
        self.assertEqual(extraction_path(selected, {"checkpoint_id": versions[0]}).read_bytes(), b"retained")
        with self.assertRaises(ValueError):
            extraction_path(selected, {"checkpoint_id": versions[0], "path": str(self.weights)})
        with self.assertRaises(ValueError):
            extraction_path(selected, {"path": str(self.weights)})
        with self.assertRaises(ValueError):
            with selected.build("collections", {"checkpoint_id": versions[0]}):
                self.fail()
        args = [sys.executable, "-B", "scripts/artifact_registration.py",
                "--host", "workstation", "--kind", "checkpoint", "--id", versions[0],
                "--store", str(selected.root), "--eden-inputs", json.dumps(data)]
        self.assertEqual(json.loads(subprocess.check_output(args)), [rows[0]])
        self.assertFalse(selected.root.exists())
        self.assert_no_catalog()

    def test_rollout_verifies_connected_real_paths_without_catalog(self):
        package = ArtifactStore(self.store.root / ".working/packages/input/artifacts")
        encoder = package.publish_checkpoint(self.weights, self.training)
        collection = self.artifact("collections", {"kind": "checkpoints", "id": encoder},
                                   {"checkpoint_id": encoder})
        analysis = self.artifact("analyses", {"kind": "collections", "id": collection},
                                 {"operation": "anatomy"})
        decoder = self.store.publish_checkpoint(self.weights, self.training | {
            "parents": [{"kind": "collections", "id": collection}, {"kind": "analyses", "id": analysis}]})
        versions = [(self.store, "checkpoint", decoder), (package, "checkpoint", encoder),
                    (self.store, "collection", collection), (self.store, "analysis", analysis)]
        data = handoff([registration(s, "workstation", k, [v])[0] for s, k, v in versions])
        receipt = self.store.root / ".working/pretraining/run/checkpoint_artifacts.json"
        payload = self.store.checkpoint_path(decoder)
        record = {"schema_version": 1, "run_id": self.training["run_id"], "checkpoints": {
            "epoch:1": {"role": "epoch", "epoch": 1, "artifact_id": decoder, "path": str(payload)}}}
        atomic_json(receipt, record)
        expected = digest({str(receipt.parent / "epoch_1.pt"): str(payload)})

        def check(*options, host="workstation", declared=None, error=None):
            with tempfile.TemporaryDirectory(dir=self.root) as out:
                env = dict(os.environ, EDEN_OUTPUT_DIR=out, CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled")
                run = subprocess.run([sys.executable, "-B", "-m", "scripts.validate_registry_rollout",
                                      "--host", host, "--store", str(self.store.root),
                                      "--eden-inputs", json.dumps(data | {"host": declared or host}), *options],
                                     env=env, text=True, capture_output=True, timeout=30)
                if error:
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(error, run.stderr)
                    self.assertEqual(list(Path(out).iterdir()), [])
                    return
                self.assertEqual(run.returncode, 0, run.stderr)
                result = Path(out) / "validation.json"
                self.assertEqual(list(Path(out).iterdir()), [result])
                report = json.loads(result.read_text())
                self.assertEqual(report["host"], host)
                self.assertTrue(report["rejected_bad_receipt"])
                self.assertEqual(report["chains"], [[decoder, collection, analysis, encoder]])
                return report

        self.assertEqual(check("--require-absent")["retained_epochs"], 0)
        check("--require-absent", "--epoch-dir", "run", "--epochs-sha256", expected, host="betty")
        check("--require-absent", host="betty", declared="workstation", error="explicit target host")
        # A malformed live fallback must never be consulted or repaired.
        bad = self.store.root / "catalog/locations.json"
        atomic_json(bad, {})
        before = bad.read_bytes()
        check("--require-absent", error="still present")
        check("--require-absent", host="betty", error="still present")
        check(host="betty")
        self.assertEqual(check("--epoch-dir", "run", "--epochs-sha256", expected)["retained_epochs"], 1)
        check("--epoch-dir", "run", "--epochs-sha256", "0" * 64, error="digest mismatch")
        record["run_id"] = "other"
        atomic_json(receipt, record)
        check("--epoch-dir", "run", "--epochs-sha256", expected, error="run mismatch")
        (package.path("checkpoints", encoder) / "checkpoint.pt").write_bytes(b"tampered")
        check(error="corrupt")
        self.assertEqual(bad.read_bytes(), before)

    def test_execution_receipt_records_ids_without_a_second_location_map(self):
        from src.artifacts.tracking import tracked_execution
        version, _, _ = self.create()
        data = handoff(registration(self.store, "workstation", "checkpoint", [version]))
        selected, text = self.selected(data), json.dumps(data)
        for args in (["--eden-inputs", text], ["--eden-inputs=" + text]):
            with patch.object(sys, "argv", ["extract"] + args):
                with tracked_execution(selected, "extract", {"arguments": {"eden_inputs": text}}):
                    pass
        logs = list((selected.root / ".working/executions").glob("*/execution.json"))
        self.assertEqual(len(logs), 2)
        for log in logs:
            self.assertNotIn(data["versions"][0]["path"], log.read_text())
            self.assertEqual(json.loads(log.read_text())["config"]["execution"]["selected_ids"], [version])

    def test_handoff_rejects_bad_input_and_changed_lineage(self):
        _, cid, _ = self.create()
        data = handoff(registration(self.store, "workstation", "collection", [cid]))
        row, = data["versions"]
        for bad in (data | {"host": "betty"}, data | {"project": "other"},
                    data | {"versions": [row, row]}, data | {"versions": [row | {"path": "/../tmp"}]}):
            with self.assertRaises(ValueError):
                self.selected(bad)
        for field in ("parentsSha256", "filesSha256"):
            with self.assertRaisesRegex(ValueError, "disagrees"):
                self.selected(data | {"versions": [row | {field: "0" * 64}]}).read("collections", cid)
        path = self.store.path("collections", cid) / "manifest.json"
        atomic_json(path, json.loads(path.read_text()) | {"parents": []})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.selected(data).read("collections", cid)
        (path.parent / "result.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            registration(self.store, "workstation", "collection", [cid])

    def test_alternate_checkpoint_preserves_original_reference(self):
        version = self.store.register_checkpoint(self.weights, self.training)
        rows = registration(self.store, "workstation", "checkpoint", [version])
        ref = self.store.path("checkpoints", version) / "reference.json"
        before = ref.read_bytes()
        alternate = self.weights.rename(self.root / "alternate.pt")
        data = handoff(rows)
        data["versions"][0]["path"] = str(alternate)
        selected = self.selected(data, root=self.store.root)
        self.assertEqual(selected.checkpoint_path(version), alternate)
        alternate.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "changed"):
            selected.checkpoint_path(version)
        with self.assertRaisesRegex(ValueError, "changed"):
            registration(selected, "workstation", "checkpoint", [version])
        self.assertEqual(ref.read_bytes(), before)
        self.assert_no_catalog()

    def test_materialized_checkpoint_rejects_reused_name(self):
        version = self.store.register_checkpoint(self.weights, self.training)
        owned = self.store.materialize_checkpoint(version, copy_source=True)
        self.assertEqual(self.store.checkpoint_id_for_path(self.weights), version)
        self.weights.write_bytes(b"new training")
        self.assertIsNone(self.store.checkpoint_id_for_path(self.weights))
        self.assertEqual(self.store.checkpoint_path(version).read_bytes(), b"retained")
        self.weights.unlink()
        self.assertEqual(self.store.checkpoint_path(version), owned)
        self.assert_no_catalog()

    def test_no_retirement_through_alias_or_changed_source(self):
        missing = self.root / "missing.pt"
        legacy = self.store.root / "catalog/locations.json"
        atomic_json(legacy, {"schema_version": 1, "locations": {str(missing): str(self.weights)}})
        before = legacy.read_bytes()
        with self.assertRaisesRegex(ValueError, "direct"):
            self.store.publish_checkpoint(missing, self.training, remove_source=True)
        def change(*args):
            self.weights.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.store.publish_checkpoint(self.weights, self.training, remove_source=True,
                                          before_retire=change)
        self.assertEqual(self.weights.read_bytes(), b"replacement")
        version = next(self.store.list("checkpoints"))["id"]
        self.assertEqual(self.store.checkpoint_path(version).read_bytes(), b"retained")
        self.assertEqual(legacy.read_bytes(), before)

    def test_epoch_receipt_interruption_and_mutable_best(self):
        def fail(*args):
            raise OSError("failed receipt")
        with self.assertRaisesRegex(OSError, "receipt"):
            self.store.publish_checkpoint(self.weights, self.training, remove_source=True, before_retire=fail)
        self.assertTrue(self.weights.exists())
        receipt = self.root / "checkpoint_artifacts.json"
        def publish(version, location):
            self.assertTrue(self.weights.exists())
            row = dict(artifact_id=version, path=str(location), epoch=1, role="epoch")
            atomic_json(receipt, {"schema_version": 1, "checkpoints": {
                "epoch:1": row, "best:1": row | {"role": "best"}}})
        version = self.store.publish_checkpoint(self.weights, self.training, remove_source=True, before_retire=publish)
        self.assertFalse(self.weights.exists())
        self.assertEqual(self.store.resolve_path(self.weights), self.store.checkpoint_path(version))
        self.assertFalse(self.store.resolve_path(self.root / "best.pt").exists())
        epoch, = checkpoint_records(self.root, self.store.root, epochs_only=True)
        self.assertEqual(epoch["artifact_id"], version)
        data = json.loads(receipt.read_text())
        data["checkpoints"]["epoch:1"]["path"] = "/wrong"
        atomic_json(receipt, data)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.store.resolve_path(self.weights)
        self.assert_no_catalog()

    def test_cross_run_receipt_requires_explicit_matching_producer(self):
        version = self.store.publish_checkpoint(self.weights, self.training)
        location = self.store.checkpoint_path(version)
        resumed = self.root / "another"
        path = resumed / "epoch_1.pt"
        receipt = resumed / "checkpoint_artifacts.json"
        row = dict(artifact_id=version, path=str(location), epoch=1, role="epoch")
        def record(**inheritance):
            atomic_json(receipt, {"schema_version": 1, "run_id": "another",
                                  "checkpoints": {"epoch:1": row | inheritance}})
        record()
        with self.assertRaisesRegex(ValueError, "run mismatch"):
            self.store.resolve_path(path)
        record(inherited_from=str(self.weights), source_run_id="wrong")
        with self.assertRaisesRegex(ValueError, "producer mismatch"):
            checkpoint_records(resumed, self.store.root, epochs_only=True)
        record(inherited_from=str(self.weights), source_run_id=self.training["run_id"])
        self.assertEqual(self.store.resolve_path(path), location)
        self.assert_no_catalog()

    def test_directory_retirement_refused_and_export_only_when_requested(self):
        folder = self.root / "finished"
        folder.mkdir()
        (folder / "file").write_text("analysis")
        with self.assertRaisesRegex(ValueError, "retirement"):
            self.store.publish_directory(folder, "analyses", {"x": 1}, remove_source=True)
        self.store.publish_directory(folder, "analyses", {"x": 1})
        self.assertEqual((folder / "file").read_text(), "analysis")
        self.assertEqual(checkpoint_inventory(self.store)["checkpoints"], [])
        outside = self.root / "report.json"
        export_report(self.store, b"{}", outside)
        with self.assertRaises(FileExistsError):
            export_report(self.store, b"bad", outside)
        with self.assertRaises(ValueError):
            export_report(self.store, b"bad", self.store.root / "catalog/new.json")
        self.assert_no_catalog()

    def training_entry(self, training):
        version, cid, _ = self.create(training)
        return dict(checkpoint_id=version, collection_id=cid, run_id="testrun1", epoch=training["completed_epochs"])

    def validate(self, *entries):
        return encoder_training_splits(self.store, entries, {("VB", "eval")})

    def test_training_trace_requires_epoch_lineage_and_consistent_splits(self):
        def entry(epoch, value):
            config = {"data_provenance": {"split_manifest": value}}
            return self.training_entry(self.training | {"completed_epochs": epoch, "config": config})
        first, second = entry(1, split()), entry(2, split())
        evidence, = self.validate(first, second)
        self.assertEqual(evidence["split_sha256"], digest(split()))
        self.assertEqual(len(evidence["checkpoints"]), 2)
        for bad in (first | {"epoch": 3}, first | {"run_id": "another"},
                    first | {"checkpoint_id": second["checkpoint_id"]}):
            with self.assertRaises(ValueError):
                self.validate(bad)
        for bad in ({}, split(""), split() | {"partitions": {"pretrain": []}}, split("eval")):
            with self.assertRaises(ValueError):
                self.validate(entry(1, bad))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.validate(first, entry(2, split("different")))
        leaked = split("eval")
        leaked["partitions"]["eval"] = []
        with self.assertRaisesRegex(ValueError, "saw eval"):
            self.validate(entry(1, leaked))
        self.assert_no_catalog()

    def test_external_training_evidence_checks_original_paths(self):
        location = self.root / "split.json"
        atomic_json(location, split())
        args = self.training | {"config": {"dataset": {"split_manifest": str(location)},
                                          "data_provenance": {"split_manifest": split()}}}
        entry = self.training_entry(args)
        row, = self.validate(entry)
        self.assertEqual(row["split_sha256"], file_digest(location))
        atomic_json(location, split("changed"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.validate(entry)
        args.pop("config")
        with self.assertRaisesRegex(ValueError, "Missing encoder"):
            self.validate(self.training_entry(args | {"run_directory": str(self.root)}))
        config = self.root / "resolved_config.yaml"
        config.write_text(json.dumps({"dataset": {"split_manifest": str(location)}}))
        row, = self.validate(self.training_entry(args | {"run_directory": str(self.root)}))
        self.assertEqual(row["configuration_sha256"], file_digest(config))
        config.write_text(json.dumps({"dataset": {"split_manifest": str(location)},
                                      "wandb": {"run_id": "other123"}}))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.validate(self.training_entry(args | {"run_directory": str(self.root)}))
        config.write_text(json.dumps({"dataset": {"split_manifest": str(location)}}))
        location.unlink()
        with self.assertRaisesRegex(ValueError, "Missing encoder training split"):
            self.validate(self.training_entry(args | {"run_directory": str(self.root)}))

    def test_package_inputs_cannot_be_retired_or_used_as_scratch(self):
        version, _, _ = self.create()
        plan = packages.plan_package(self.store, ["testrun1"])
        package = Path(packages.build_package(self.store, plan, "protected", copy=True)["path"])
        weight = package / "artifacts/checkpoints" / version / "checkpoint.pt"
        with self.assertRaises(ValueError):
            working_path(weight.parent, self.store.root)
        with self.assertRaises(ValueError):
            self.store.publish_checkpoint(weight, self.training, remove_source=True)
        self.assertEqual(weight.read_bytes(), b"retained")
        self.assertEqual(packages.verify_package(package)["artifacts"], 1)

    def test_legacy_package_conflict_and_interrupted_copy(self):
        vid = self.store.register_checkpoint(self.weights, self.training)
        plan = packages.plan_package(self.store, ["testrun1"])
        folder = Path(packages.build_package(self.store, plan, "tiny", copy=True)["path"])
        other = ArtifactStore(self.root / "other")
        self.weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Conflicting destination"):
            packages.import_package(other, folder)
        self.assertFalse((other.root / "checkpoints").exists())
        self.weights.unlink()
        with patch.object(packages.shutil, "copy2", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                packages.import_package(other, folder)
        self.assertFalse(other.path("checkpoints", vid).exists())
        packages.import_package(other, folder)
        self.assertEqual(other.checkpoint_path(vid).read_bytes(), b"retained")
        self.assertFalse((other.root / "catalog").exists())
        self.assert_no_catalog()
