"""Synthetic source shards exercise the frozen five-area fit without target labels."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

from scripts import steinmetz_source_probe as probe


class SourceProbeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = Mock()
        self.store.path.return_value = self.root
        self.entry = {"checkpoint_id": "encoder"}
        self.store.read.return_value = dict(recipe=dict(
            **self.entry, output="unit_mean", representation="encoder", normalization="none",
            dtype="bfloat16", window=dict(duration_seconds=20, step_seconds=20)))
        self.rng = np.random.default_rng(42)
        self.index = dict(dimension=256, sessions=[])
        self.partitions = {"pretrain": [], "eval": []}
        self.training = {}
        self.labels = [*probe.VIS, "VISp", "VISp"]
        for name, dataset in probe.DATASETS.items():
            sessions = [name]
            if name == "VC":
                sessions.append(probe.FLAGGED)
                self.shard(dataset, probe.FLAGGED, ["VISp"] * 634, [0] * 634)
            self.partitions["pretrain"].append(dict(dataset_id=dataset, sessions=sessions))
            self.partitions["eval"].append(dict(dataset_id=dataset, sessions=[name + "-test"]))
            # A missing eval payload will catch any accidental load of a held-out shard.
            self.index["sessions"].append(dict(dataset_id=dataset, session_id=name + "-test",
                                               split="eval", shard="unread"))
            raw = self.labels if name != "IBL" else [s + "2/3" for s in self.labels]
            self.training[name] = self.shard(dataset, name, raw + ["VISal", "VISa", "VISp"],
                                              [1] * (len(raw) + 2) + [0])[:len(raw)]
        (self.root / "index.json").write_text(json.dumps(self.index))
        split = self.root / "split.json"
        split.write_text(json.dumps(dict(partitions=self.partitions)))
        for key, value in (("SPLIT", split), ("EXPECTED", dict.fromkeys(probe.DATASETS, (1, 1, 3, 1, 1)))):
            change = patch.object(probe, key, value)
            change.start()
            self.addCleanup(change.stop)

    def shard(self, dataset, session, labels, rates):
        folder = self.root / session
        folder.mkdir()
        self.index["sessions"].append(dict(dataset_id=dataset, session_id=session, split="pretrain",
                                           shard=session, units=len(labels), windows=4))
        rows = [dict(dataset_id=dataset, session_id=session, subject_uid="m" + session,
                     unit_uid=f"{session}-{i}", split="pretrain", firing_rate_hz=rate,
                     brain_region=label, qc_neural="PASS" if i % 2 else "WARNING")
                for i, (label, rate) in enumerate(zip(labels, rates))]
        (folder / "units.json").write_text(json.dumps(rows))
        x = self.rng.normal(size=(len(rows), 256)).astype(np.float32)
        x[len(self.labels):] = 1e6
        with h5py.File(folder / "embeddings.h5", "w") as f:
            f["unit_mean"] = x
            f["observation_count"] = np.full(len(rows), 4)
        return x

    def fit(self, *sources):
        return probe.fit_source_head(self.store, self.entry, "source-id", sources)

    def test_single_and_joint_match_original_probe_and_exported_predictions(self):
        from scripts.decode_pretrain_eval_cosmos import fit_logreg

        target = self.rng.normal(size=(12, 256))
        identities = {}
        for sources in (("VB",), ("VC",), ("IBL",), ("VB", "VC", "IBL")):
            head, metadata = self.fit(*sources)
            self.store.read.assert_called_with("collections", "source-id", verify=True)
            json.dumps(metadata, allow_nan=False)
            x = np.concatenate([self.training[s] for s in sources])
            y = np.asarray(self.labels * len(sources))
            reference = fit_logreg(x, y, np.asarray(probe.VIS))
            self.assertEqual(metadata["n"], len(y))
            self.assertEqual(metadata["support"]["VISp"], 3 * len(sources))
            self.assertEqual(tuple(head["classes"]), probe.VIS)
            np.testing.assert_allclose(head["scaler_mean"], x.mean(axis=0, dtype=np.float64))
            np.testing.assert_allclose(head["coef"], reference.named_steps["classifier"].coef_)
            for source, info in metadata["datasets"].items():
                digest = info["assignment_sha256"]
                self.assertEqual(identities.setdefault(source, digest), digest)
                if source == "VC":
                    self.assertEqual(info["flagged_session"]["eligible"], 0)
            buffer = io.BytesIO()
            np.savez(buffer, **head)
            buffer.seek(0)
            with np.load(buffer, allow_pickle=False) as saved:
                np.testing.assert_array_equal(probe.predict_source_head(saved, self.entry, target),
                                              reference.predict(target))

    def test_reject_wrong_encoder_or_label_space(self):
        head, _ = self.fit("VB")
        x = self.training["VB"]
        with self.assertRaisesRegex(ValueError, "Target checkpoint"):
            probe.predict_source_head(head, {"checkpoint_id": "different"}, x)
        head["classes"] = np.asarray(["VISal", *probe.VIS])
        with self.assertRaisesRegex(ValueError, "five-area"):
            probe.predict_source_head(head, self.entry, x)
        with self.assertRaisesRegex(ValueError, "Source checkpoint"):
            self.entry["checkpoint_id"] = "different"
            self.fit("VB")

    def test_reject_unmatched_split_or_observation_counts(self):
        with self.assertRaisesRegex(ValueError, "one source"):
            self.fit("VB", "VC")
        with h5py.File(self.root / "VB/embeddings.h5", "r+") as f:
            f["observation_count"][0] = 3
        with self.assertRaisesRegex(ValueError, "window counts"):
            self.fit("VB")
        self.index["sessions"][-1]["session_id"] = "wrong"
        (self.root / "index.json").write_text(json.dumps(self.index))
        with self.assertRaisesRegex(ValueError, "session coverage"):
            self.fit("IBL")

    def test_reject_wrong_qc_duplicates_leakage_and_lost_support(self):
        path = self.root / "IBL/units.json"
        original = path.read_text()
        for key, value, error in (("qc_neural", "FAIL", "QC"), ("unit_uid", "IBL-1", "alignment"),
                                  ("split", "eval", "alignment"), ("brain_region", "VISal4", "support")):
            rows = json.loads(original)
            rows[0][key] = value
            path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, error):
                self.fit("IBL")
