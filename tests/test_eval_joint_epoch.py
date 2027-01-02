"""Offline workstation contracts. Fixtures contain no recordings or model weights."""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import eval_joint_epoch as epoch
from scripts import eval_ot_transfer as transfer


class JointEpochTests(unittest.TestCase):
    def setUp(self):
        # Linux file locks are unused when reading the synthetic package on Windows.
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": SimpleNamespace()}))
        from src.artifacts.store import ArtifactStore, file_digest, write_json

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.split = json.loads(transfer.SPLIT.read_text())
        self.inbox = ArtifactStore(self.root / "inbox")
        cfg = dict(seed=42, data_provenance=dict(split_manifest=self.split))
        training = dict(checkpoint_role="epoch", completed_epochs=3, model="nuclr",
                        train_step=10974, run_id="training", code={}, config=cfg)
        source = self.root / "weights"
        source.write_bytes(b"weights")
        recipe = dict(checkpoint_sha256=file_digest(source), training=training)
        self.cid = self.inbox.identity("checkpoints", recipe)
        folder = self.inbox.path("checkpoints", self.cid)
        folder.mkdir(parents=True)
        self.weights = folder / "checkpoint.pt"
        self.weights.write_bytes(source.read_bytes())
        write_json(folder / "reference.json", dict(relative=True, path="checkpoint.pt", size=7))
        files = {p.name: file_digest(p) for p in folder.iterdir()}
        write_json(folder / "manifest.json", dict(schema_version=1, id=self.cid, kind="checkpoints",
                                                  recipe=recipe, files=files, parents=[]))
        self.args = epoch.arguments(["--store", str(self.root / "store"), "--package-root",
                                     str(self.inbox.root), "--checkpoint-id", self.cid,
                                     "--checkpoint-collection", "joint", "--seed", "42",
                                     "--epoch", "3", "--labels-collection", "labels"])

    def test_checkpoint_binding_and_corruption(self):
        result = epoch.checkpoint(self.inbox, self.args, self.split)
        self.assertEqual(result["path"], str(self.weights))
        self.assertEqual(result["train_step"], 10974)
        for key in ("seed", "epoch"):
            with patch.object(self.args, key, 1), self.assertRaises(ValueError):
                epoch.checkpoint(self.inbox, self.args, self.split)
        with self.assertRaises(ValueError):
            epoch.checkpoint(self.inbox, self.args, {"partitions": {}})
        self.weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            epoch.checkpoint(self.inbox, self.args, self.split)

    def test_only_the_complete_allen_panel_is_accepted(self):
        sessions = [dict(dataset_id=d["dataset_id"], session_id=str(sid), split=d["split"])
                    for d in epoch.allen_panel(self.split) for sid in d["sessions"]]
        self.assertEqual(len(transfer._sessions(sessions, allen_only=True)), 161)
        for invalid in (sessions[:-1], [sessions[1]] + sessions[1:], sessions + [dict(
                dataset_id="ibl_brain_wide_bench_2026", session_id="extra", split="eval")]):
            with self.assertRaises(ValueError):
                transfer._sessions(invalid, allen_only=True)
        with self.assertRaises(ValueError):
            transfer._sessions(sessions)  # The full OT comparison still requires IBL.

    def test_receipt_binds_completed_summary(self):
        from src.artifacts.store import file_digest

        report = dict(checkpoint_id=self.cid, epoch=3, train_step=10974, seconds=1.)
        epoch.publish(self.args, self.root, report)
        summary = self.root / "summary.json"
        self.assertEqual(json.loads(summary.read_text())["stage"], "complete")
        receipt = json.loads((self.root / "eden-artifacts.json").read_text())
        self.assertEqual(receipt["outputs"], [dict(kind="analysis", versionId=file_digest(summary),
                                                   path="summary.json", epoch=3, seed=42, step=10974)])
        self.assertEqual(receipt["inputs"], [dict(collectionId="joint", versionId=self.cid),
                                             dict(collectionId="labels", versionId=epoch.LABEL_ID)])

    def test_incomplete_panel_or_wrong_checkpoint_stops_before_receipt(self):
        data = dict(firing_rate_hz=np.ones(1))
        for cid in ("wrong", self.cid):
            with patch.object(transfer, "_load", return_value=(data, [], [], cid, "hash")), \
                    patch.object(transfer, "_labels", return_value=[]), \
                    patch.object(transfer, "_classify", return_value=[]), self.assertRaises(ValueError):
                epoch.score(None, "collection", self.args, self.root)
        self.assertFalse((self.root / "eden-artifacts.json").exists())

    def test_worker_keeps_checkpoint_and_output_stores_separate(self):
        def extract(config, checkpoint_store, **options):
            self.assertEqual(checkpoint_store.root, self.inbox.root)
            self.assertEqual(config["store"], str(self.args.store.resolve()))
            self.assertEqual(config["output"], "unit_mean")
            self.assertEqual(config["step_seconds"], 20)
            self.assertEqual(config["checkpoints"][0]["checkpoint_id"], self.cid)
            return [dict(collection_id="c" * 64)]

        env = dict(EDEN_OUTPUT_DIR=str(self.root), EDEN_JOB_ID="a" * 32, SLURM_JOB_ID="")
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1, empty_cache=lambda: None)),
            "src.artifacts.multi_extract": SimpleNamespace(extract_many=extract),
            "src.datasets.allen_vc_optotagging": SimpleNamespace(load_label_lookup=lambda path: True),
        }
        with patch.dict(os.environ, env), patch.dict(sys.modules, modules), \
                patch.object(epoch, "inputs", return_value={"vc_repair": epoch.WORKSTATION_REPAIR}), \
                patch.object(epoch, "score", return_value={"classification": ["fixture"]}):
            epoch.run(self.args)
            with self.assertRaises(FileExistsError):
                epoch.run(self.args)
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(summary["checkpoint_id"], self.cid)
        self.assertEqual(summary["collection_id"], "c" * 64)
        self.assertEqual(summary["train_step"], 10974)
        self.assertEqual(len(summary["derivation_id"]), 64)
        self.assertFalse((self.inbox.root / "catalog").exists())
        self.assertEqual(self.weights.read_bytes(), b"weights")

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scikit-learn and SciPy")
    def test_bidirectional_and_within_mouse_held_out_metrics(self):
        dataset = np.repeat(["VB", "VC", "VB", "VC"], 18)
        split = np.repeat(["pretrain", "eval"], 36)
        x = np.random.default_rng(3).normal(size=(72, 8))
        x[split == "eval"] += 7.0  # Detect train/test standardization leakage.
        labels = np.tile(["Sst", "Vip", "Pvalb"], 24).astype("U6")
        labels[(dataset == "VB") & (labels == "Pvalb")] = ""
        data = dict(x=x, dataset=dataset, split=split, subject_uid=np.repeat(list("abcd"), 18),
                    area=np.tile(transfer.VIS, 12), session_id=np.repeat(list("wxyz"), 18),
                    firing_rate_hz=np.ones(len(dataset)))
        with patch.object(transfer, "_load", return_value=(data, [], [], self.cid, "hash")), \
                patch.object(transfer, "_labels", return_value=labels):
            report = epoch.score(None, "collection", self.args, self.root)
        self.assertEqual(len(report["classification"]), 8)
        self.assertEqual(report["coverage"]["VC"]["eval"], dict(sessions=1, mice=1, units=18))
        with np.load(self.root / "sst_vip.npz") as probes:
            np.testing.assert_allclose(probes["VC_mean"], x[18:36].mean(axis=0))
            self.assertEqual(probes["VC_classes"].tolist(), ["Pvalb", "Sst", "Vip"])
        for row in report["classification"]:
            self.assertEqual(row["n_test"], 18 if row["task"] == "visual_area" else 12)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
