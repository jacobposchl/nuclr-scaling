"""Synthetic source and target collections for the all-session VIS5 matrix."""
from contextlib import nullcontext
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import evaluate_steinmetz_matrix as matrix
from scripts import evaluate_steinmetz_source_transfer as transfer
from scripts import steinmetz_source_probe as source


class MatrixTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "cross-sources.json"
        self.cross = {e: {d: dict(collectionId="cross", versionId=e + d)
                          for d in matrix.SINGLES if e != d} for e in matrix.SINGLES}
        self.path.write_text(json.dumps(self.cross))

    def test_grid_prevents_missing_duplicate_or_overridden_slots(self):
        self.assertEqual(len(matrix.source_grid([self.path])), 12)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            matrix.source_grid([self.path, self.path])
        self.cross["VB"].pop("IBL")
        self.path.write_text(json.dumps(self.cross))
        with self.assertRaisesRegex(ValueError, "all six"):
            matrix.source_grid([self.path])
        self.cross["VB"]["VB"] = "replacement"
        self.path.write_text(json.dumps(self.cross))
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            matrix.source_grid([self.path])

    def test_restricted_sessions_still_require_original_assignments(self):
        partition = json.loads(source.SPLIT.read_text())["partitions"]["pretrain"][0]
        sid = partition["sessions"][0]
        shard = dict(session_id=sid, dataset_id=source.DATASETS["VB"], split="pretrain")
        path = self.root / "index.json"
        path.write_text(json.dumps(dict(dimension=256, sessions=[shard])))
        store = Mock()
        store.path.return_value = self.root
        entry = dict(checkpoint_id="encoder")
        store.read.return_value = dict(recipe=dict(
            **entry, output="unit_mean", representation="encoder", normalization="none",
            dtype="bfloat16", window=dict(duration_seconds=20, step_seconds=20)))
        n = transfer.SOURCE_COUNTS["VB"]
        expected = {"VB": dict(n=n, sessions=88, assignment_sha256="original")}
        info = dict(expected["VB"], sessions=1)
        with patch.object(source, "_source_rows", return_value=(None, range(n), info)):
            matrix.source_batches(store, entry, {"VB": "cross"}, expected)
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                matrix.source_batches(store, entry, {"VB": "joint"}, expected, joint=True)
            info["assignment_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                matrix.source_batches(store, entry, {"VB": "cross"}, expected)
            shard["session_id"] = "held-out"
            path.write_text(json.dumps(dict(dimension=256, sessions=[shard])))
            with self.assertRaisesRegex(ValueError, "sessions"):
                matrix.source_batches(store, entry, {"VB": "cross"}, expected)
            with self.assertRaisesRegex(ValueError, "encoder"):
                matrix.source_batches(store, dict(checkpoint_id="other"), {"VB": "cross"}, expected)

    def test_full_and_joint_cli(self):
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with stub:
            from src.artifacts.store import file_digest
            self.run_matrix(file_digest)

    def run_matrix(self, digest):
        spec = json.loads(matrix.SPEC.read_text())
        plan = list(transfer.conditions(spec))
        grid = matrix.source_grid([self.path])
        rng = np.random.default_rng(18)
        counts = dict(VB=20, VC=15, IBL=10)
        cohorts = {s: dict(n=n, sessions=1, assignment_sha256=s) for s, n in counts.items()}
        query = rng.normal(size=(46, 256))
        truth = np.resize(matrix.VIS, len(query))
        mice = np.asarray([f"m{i % 9}" for i in range(len(query))])
        units = {f"id{i}": dict(session=str(i % 23)) for i in range(len(query))}
        ids = np.asarray(list(units))
        reference = dict(classes=matrix.VIS, conditions={}, probe=dict(
            scaler="source-only StandardScaler", class_weight="balanced", C=1.0, penalty="l2",
            solver="newton-cg", max_iter=1000))
        fixed = dict(id=ids, mouse=mice, session=[u["session"] for u in units.values()], area=truth)
        features, batches = {}, {}
        for i, (encoder, entry, datasets, _, target) in enumerate(plan):
            for j, s in enumerate(matrix.SINGLES):
                x = rng.normal(size=(counts[s], 256)) + i + j
                y = np.resize(matrix.VIS, counts[s])
                features[encoder, s] = x
                batches[encoder, s] = (x, y, 1)
            train = np.concatenate([features[encoder, s] for s in datasets])
            labels = np.concatenate([batches[encoder, s][1] for s in datasets])
            head, logits = matrix.fit_head(entry, train, labels, query)
            version = transfer.SOURCES[encoder][1]
            np.savez(self.root / f"heads-{encoder}.npz", **head, sources=datasets, source_id=version)
            fixed[encoder] = head["classes"][logits.argmax(1)]
            meta = dict(checkpoint_id=entry["checkpoint_id"], source_id=version, sources=datasets,
                        datasets={s: cohorts[s] for s in datasets}, n=len(labels),
                        support=dict.fromkeys(matrix.VIS, len(labels) // 5))
            reference["conditions"][encoder] = dict(source=meta, target_id=target)
        (self.root / "summary.json").write_text(json.dumps(reference))
        baseline = {p.name: digest(p) for p in self.root.iterdir()}
        previous = self.root / "predictions.csv.gz"
        with gzip.open(previous, "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fixed.keys())
            writer.writerows(zip(*fixed.values(), strict=True))

        def read_batches(store, entry, versions, expected, *, joint):
            self.assertEqual(expected, cohorts)
            if entry["epoch"] == 41:
                encoder = "Joint"
                self.assertEqual(versions, dict.fromkeys(matrix.SINGLES, spec["ibl"]["42-41"]))
            else:
                encoder, = [name for name, item, *_ in plan if item == entry]
                self.assertEqual(versions, {s: grid[encoder, s][1] for s in matrix.SINGLES})
            self.assertEqual(joint, encoder == "Joint")
            return {s: batches[encoder, s] for s in matrix.SINGLES}

        for mode in ("--cross-sources", "--joint-only", "--joint-e41"):
            joint_only = mode != "--cross-sources"
            output = self.root / mode
            args = ["run", "--store", str(self.root), "--processed", str(self.root),
                    "--source-results", str(self.root), "--reference-predictions", str(previous)]
            args.extend([mode] if joint_only else [mode, str(self.path)])
            data = (query, ids, mice, truth, None)
            with (patch.object(matrix, "ORIGINAL", baseline),
                  patch.object(matrix, "REFERENCE_SHA", digest(previous)),
                  patch.object(matrix, "target_data", return_value=data),
                  patch.object(matrix, "all_visual", side_effect=lambda target: target),
                  patch.object(matrix, "load_units", return_value=units),
                  patch.object(matrix, "source_batches", side_effect=read_batches),
                  patch.object(transfer, "SOURCE_COUNTS", counts),
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=str(output)),
                  patch.object(sys, "argv", args)):
                matrix.main()
            with (output / "scores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4 if joint_only else 16)
            records = json.loads((output / "summary.json").read_text())["conditions"]
            self.assertEqual(set(records), {"Joint"} if joint_only else set(transfer.SOURCES))
            with np.load(output / "predictions.npz", allow_pickle=False) as predictions:
                for row in rows:
                    encoder, probe = row["encoder"], row["probe"]
                    key = f"{encoder}_{probe}"
                    entry = records[encoder]
                    item = entry["probes"][probe]
                    if mode == "--joint-e41":
                        self.assertFalse(item["archived"])
                        self.assertEqual((row["seed"], row["epoch"], row["steps"]), ("42", "41", "149978"))
                        self.assertEqual(entry["target_id"], spec["steinmetz"]["42-41"])
                    else:
                        self.assertEqual(item["archived"], probe == ("Pooled" if encoder == "Joint" else encoder))
                    train = np.concatenate([features[encoder, s] for s in matrix.PROBES[probe]])
                    self.assertEqual(int(row["n_train"]), len(train))
                    with np.load(output / f"heads-{key}.npz", allow_pickle=False) as head:
                        np.testing.assert_allclose(head["scaler_mean"], train.mean(0))
                        logits = source.source_logits(head, entry, query)
                        np.testing.assert_allclose(logits, predictions[key + "_logits"])
                        np.testing.assert_array_equal(predictions[key], head["classes"][logits.argmax(1)])
            receipts = json.loads((output / "eden-artifacts.json").read_text())
            if mode == "--joint-e41":
                self.assertEqual({i["versionId"] for i in receipts["inputs"]},
                                 {matrix.DATA_SHA, spec["ibl"]["42-41"], spec["steinmetz"]["42-41"]})
            self.assertEqual(len(receipts["outputs"]), len(rows) + 3)
            for item in receipts["outputs"]:
                self.assertEqual(item["versionId"], digest(output / item["path"]))
