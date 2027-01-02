"""No production data or network access. Uses the normal CPU analysis reader."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import h5py
    import numpy as np
except ImportError:
    h5py = np = None

from src.artifacts.inputs import registration
from src.artifacts.store import ArtifactStore, digest, write_json


@unittest.skipIf(h5py is None, "Requires analysis dependencies h5py and NumPy")
class ConsumerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "artifacts"
        self.store = ArtifactStore(self.root)
        source = self.base / "model.pt"
        source.write_bytes(b"synthetic, never deserialized")
        self.encoder = self.store.publish_checkpoint(source, {"run_id": "r", "completed_epochs": 1})
        self.collection = self.make_collection()
        self.analysis = self.make_analysis()
        folder = self.root / ".working/pretraining/sample"
        folder.mkdir(parents=True)
        weight = self.store.checkpoint_path(self.encoder)
        self.receipt = folder / "checkpoint_artifacts.json"
        write_json(self.receipt, {"run_id": "r", "checkpoints": {
            "e": {"role": "epoch", "epoch": 1, "path": str(weight), "artifact_id": self.encoder}}})
        self.epochs = digest({str(folder / "epoch_1.pt"): str(weight)})
        self.catalog = self.root / "catalog"
        self.catalog.mkdir()
        (self.catalog / "locations.json").write_text("invalid, must not be read")

    def make_collection(self):
        with self.store.build("collections", {"checkpoint_id": self.encoder},
                              parents=[{"kind": "checkpoints", "id": self.encoder}]) as (stage, version):
            item = dict(shard="session-00000", units=2, windows=1,
                        session_id="s", dataset_id="allen_visual_coding")
            write_json(stage / "index.json", {"sessions": [item], "dimension": 2})
            folder = stage / item["shard"]
            folder.mkdir()
            write_json(folder / "units.json", [
                dict(unit_uid=k, dataset_id=item["dataset_id"], session_id="s", split="eval")
                for k in ("x", "y")])
            write_json(folder / "windows.json", [{"start": 0, "end": 1}])
            with h5py.File(folder / "embeddings.h5", "w") as f:
                f["unit_mean"] = np.array([[1., -1.], [0., 1.]], dtype=np.float32)
                f["observation_count"] = np.ones(2, dtype=int)
        return version

    def make_analysis(self, wrong=False):
        recipe = dict(operation="allen_inductive_logistic_trajectories", test_mismatch=wrong,
                      entries=[dict(dataset="VC", epoch=1, run_id="r", collection_id=self.collection)])
        with self.store.build("analyses", recipe,
                              parents=[{"kind": "collections", "id": self.collection}]) as (stage, version):
            decoder = stage / "VC/E1/visual_region"
            decoder.mkdir(parents=True)
            classes = np.array(["a", "b"])
            np.savez_compressed(decoder / "decoder.npz", classes=classes,
                                coef=np.array([[1., -1.]]), intercept=np.zeros(1))
            p = 1 / (1 + np.exp(-np.array([-1., 2.])))
            np.savez_compressed(decoder / "predictions.npz", classes=classes,
                                unit_uid=["y", "x"], probabilities=np.column_stack([1-p, p]),
                                predicted=classes[::-1] if wrong else classes)
        return version

    def run_validation(self, *extra, host="betty", error=None, alter=False):
        rows = []
        for kind, key in zip(("checkpoint", "collection", "analysis"),
                             (self.encoder, self.collection, self.analysis)):
            row, = registration(self.store, host, kind, [key])
            facts = row["metadata"]
            record = dict(kind=kind, versionId=key, path=row["locations"][0]["path"],
                          filesSha256=facts["filesSha256"], parentsSha256=digest(facts["parents"]))
            if kind == "checkpoint":
                record["checkpointSha256"] = facts["checkpointSha256"]
            rows.append(record)
        if alter:
            rows[-1]["parentsSha256"] = "0" * 64
        handoff = dict(schema_version=1, project="nuclr-scaling", host=host, versions=rows)
        out = Path(tempfile.mkdtemp(dir=self.base))
        env = dict(os.environ, EDEN_OUTPUT_DIR=str(out), EDEN_JOB_ID="a" * 32,
                   CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled")
        cmd = [sys.executable, "-B", "scripts/verify_registry_consumers.py", "--store", str(self.root),
               "--host", host, "--task", "visual_region", "--eden-inputs", json.dumps(handoff),
               "--epoch-dir", "sample", "--epochs-sha256", self.epochs, *extra]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse((out / "consumers.json").exists())
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "consumers.json").read_text())
        self.assertEqual(json.loads(result.stdout), report)
        self.assertEqual((report["retained_epochs"], report["evaluation_units"]), (1, 2))
        return report["evidence_sha256"]

    def test_before_after_and_repeat(self):
        previous = self.run_validation()
        self.run_validation("--require-absent", "--expected-sha256", previous, error="absent catalog")
        self.catalog.rename(self.base / "held")
        pin = self.run_validation("--require-absent", "--expected-sha256", previous)
        self.assertEqual(previous, pin)
        self.run_validation("--require-absent", "--expected-sha256", "0" * 64,
                            error="Different consumer evidence")
        self.assertFalse(self.catalog.exists())
        self.assertEqual(self.run_validation(host="workstation"), previous)

    def test_reject_different_lineage_receipt_or_decoder(self):
        self.run_validation(alter=True, error="Selected version disagrees")
        self.analysis = self.make_analysis(wrong=True)
        self.run_validation(error="Archived decoder replay mismatch")
        self.analysis = self.store.identity("analyses", dict(
            operation="allen_inductive_logistic_trajectories", test_mismatch=False,
            entries=[dict(dataset="VC", epoch=1, run_id="r", collection_id=self.collection)]))
        self.epochs = "f" * 64
        self.run_validation(error="Epoch inventory mismatch")


if __name__ == "__main__":
    unittest.main()
