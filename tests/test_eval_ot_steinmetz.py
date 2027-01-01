"""Synthetic tests for uncalibrated, source-only VIS5 transfer."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts import eval_ot_steinmetz as vis


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_source_only_scaling_weights_and_scores(self):
        parts = []
        for i in range(3):
            y = np.repeat(vis.VIS, np.arange(1, 6) + i)
            x = self.rng.normal(size=(len(y), 8)).astype(np.float32) + i
            parts.append((x, y))
        query = self.rng.normal(size=(20, 8)) + 3
        truth = np.tile(vis.VIS, 4)
        mice = np.repeat(["a", "b"], 10)
        for sources in (parts[:1], parts):
            logits, head, _ = vis.fit(sources, query)
            x = np.concatenate([b[0] for b in sources]).astype(float)
            y = np.concatenate([b[1] for b in sources])
            scaler = StandardScaler().fit(x)
            np.testing.assert_allclose(scaler.mean_, head["scaler_mean"])
            np.testing.assert_allclose(scaler.scale_, head["scaler_scale"])
            weights = None
            if len(sources) == 3:
                weights = np.array([len(y) / (15 * (labels == a).sum())
                                    for _, labels in sources for a in labels])
            with threadpool_limits(limits=1):
                ref = LogisticRegression(C=0.03, solver="newton-cg", max_iter=1000,
                                         class_weight="balanced" if weights is None else None)
                ref.fit(scaler.transform(x), y, sample_weight=weights)
                np.testing.assert_allclose(logits, ref.decision_function(scaler.transform(query)))
            metrics = vis.scores(logits, truth, mice)
            auc = roc_auc_score(truth, softmax(logits, axis=1), multi_class="ovr", average="macro")
            self.assertAlmostEqual(metrics["macro_auroc_ovr"], auc)

    def test_corrected_mixed_collection_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = {"pretrain": [], "eval": []}
            shards = []
            for name, dataset in vis.DATASETS.items():
                sessions = [name] + ([vis.REPAIRED] if name == "VC" else [])
                split["pretrain"].append(dict(dataset_id=dataset, sessions=sessions))
                split["eval"].append(dict(dataset_id=dataset, sessions=[name + "-test"]))
                # Deliberately no files for held-out sources. Even reading them would fail.
                shards.append(dict(dataset_id=dataset, session_id=name + "-test", split="eval", shard="unread"))
                for session in sessions:
                    folder = root / session
                    folder.mkdir()
                    areas = [a + ("2/3" if name == "IBL" else "") for a in vis.VIS]
                    areas += ["VISp", "VISa", "VISal", "VISp7"]
                    if session == vis.REPAIRED:
                        areas = ["VISp"] + ["TH"] * 633
                    rows = [dict(unit_uid=f"{session}/{i}", subject_uid="mouse", dataset_id=dataset,
                                 session_id=session, split="pretrain", brain_region=area,
                                 firing_rate_hz=float(i != 5), qc_neural="WARNING")
                            for i, area in enumerate(areas)]
                    (folder / "units.json").write_text(json.dumps(rows))
                    with h5py.File(folder / "embeddings.h5", "w") as handle:
                        handle["unit_mean"] = self.rng.normal(size=(len(rows), 256)).astype(np.float32)
                        handle["observation_count"] = np.full(len(rows), 2)
                    shards.append(dict(dataset_id=dataset, session_id=session, split="pretrain",
                                       shard=session, windows=2, units=len(rows)))
            (root / "index.json").write_text(json.dumps(dict(dimension=256, sessions=shards)))
            split_path = root / "split.json"
            split_path.write_text(json.dumps(dict(partitions=split)))
            store = Mock()
            store.path.return_value = root
            store.read.return_value = dict(recipe=dict(
                checkpoint_id="e41", output="unit_mean", representation="encoder", normalization="none",
                population="all_source_units_grouped_by_probe_no_dropout", dtype="bfloat16",
                window=dict(duration_seconds=20, step_seconds=20)))
            query = self.rng.normal(size=(20, 256))
            cols = dict(id=np.arange(20), area=np.tile(vis.VIS, 4), mouse=np.repeat(["a", "b"], 10))
            with (patch.object(vis, "SPLIT", split_path),
                  patch.dict(vis.SUPPORT, dict.fromkeys(vis.DATASETS, (1,) * 5)),
                  patch.object(vis, "target_batch", return_value=(query, cols))):
                result = vis.evaluate(store, "mixed", "mixed", "e41", root)
                store.read.assert_called_once_with("collections", "mixed", verify=True)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["coverage"]["sources"]["VC"]["repaired_session"]["eligible"], 1)
                self.assertEqual([result["probes"][k]["n_train"] for k in (*vis.DATASETS, "Pooled")],
                                 [5, 6, 5, 16])
                with (np.load(root / "steinmetz-heads.npz", allow_pickle=False) as heads,
                      np.load(root / "steinmetz-predictions.npz", allow_pickle=False) as predictions):
                    for name in result["probes"]:
                        x = (query - heads[name + "_scaler_mean"]) / heads[name + "_scaler_scale"]
                        logits = x @ heads[name + "_coef"].T + heads[name + "_intercept"]
                        np.testing.assert_allclose(predictions[name + "_logits"], logits)
                with self.assertRaisesRegex(ValueError, "encoder"):
                    vis.evaluate(store, "mixed", "mixed", "different", root)
                split["pretrain"][0]["sessions"].append("VB-test")
                with self.assertRaisesRegex(ValueError, "pretraining split"):
                    vis.source_batch((root, shards), split, "VB")
                path = root / vis.REPAIRED / "units.json"
                rows = json.loads(path.read_text())
                for row in rows:
                    row["firing_rate_hz"] = 0
                path.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, "unrepaired"):
                    vis.source_batch((root, shards), split, "VC")

    def test_target_digest_and_session_sorting(self):
        index = [dict(dataset_id=vis.TARGET, session_id=f"{i}_p0", windows=1, units=2) for i in range(92)]
        index[0].update(windows=14871 - 91, units=48661 - 182)
        rows = [dict(unit_id=f"u{i}", subject_id=f"m{i % 23 % 9}", session_id=f"s{i % 23}_p1",
                     brain_region=vis.VIS[i % 5], firing_rate_hz=1.) for i in reversed(range(4746))]
        digest = vis.assignment_hash((r["unit_id"], r["subject_id"], r["brain_region"]) for r in rows)
        with (patch.object(vis, "TARGET_SHA", digest),
              patch.object(vis, "unit_rows", return_value=[(r, [i]) for i, r in enumerate(rows)])):
            x, cols = vis.target_batch((None, index))
            self.assertEqual(cols["id"][0], "u0")
            self.assertEqual(cols["session"][0], "s0")
            self.assertEqual(x[0, 0], 4745)
            rows[0]["subject_id"] = "m1"
            with self.assertRaisesRegex(ValueError, "cohort"):
                vis.target_batch((None, index))


if __name__ == "__main__":
    unittest.main()
