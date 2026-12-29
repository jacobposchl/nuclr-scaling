"""Fixed Steinmetz visual transfer must score the unsupported test class."""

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
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

from scripts import evaluate_steinmetz_fixed_vis as driver
from scripts import evaluate_steinmetz_source_transfer as transfer


def fixture():
    rows = []
    for split, names, counts in (
        ("train", ["m0", "m1", "m2", "m3", "m4", "m5"], [1154, 0, 1016, 383, 167]),
        ("test", driver.MICE, [252, 531, 715, 317, 211]),
    ):
        for area, count in zip(driver.VIS, counts):
            rows.extend((f"{split}-{area}-{i}", names[i % len(names)], area, split) for i in range(count))
    rows.append(("other", "richards", "VISa", "train"))
    ids, mice, areas, split = np.asarray(rows).T
    x = np.zeros((len(ids), 256), dtype=np.float32)
    for i, area in enumerate(driver.VIS):
        x[areas == area, i] = 1
    x[split == "test", -1] = 100  # Must not affect the scaler fitted on source rows.
    x[-1] = np.nan
    return (x, ids, mice, areas, np.full(len(ids), "VIS"), split)


class FixedVisTest(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        _, ids, mice, areas, _, split = self.data
        def digest(part):
            sel = (split == part) & np.isin(areas, driver.VIS)
            return driver.assignment_hash(zip(ids[sel], mice[sel], areas[sel]))

        for module, name, value in ((driver, "TRAIN_SHA", digest("train")),
                                    (driver, "COHORT_SHA", digest("test")),
                                    (transfer, "COHORT_SHA", digest("test"))):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)

    def test_reject_changed_training_and_test_assignments(self):
        ids = self.data[1]
        for i in (0, -2):
            previous = ids[i]
            ids[i] = "changed"
            with self.assertRaisesRegex(ValueError, "assignments"):
                driver.evaluate(self.data, None)
            ids[i] = previous

    def test_fixed_split_cli(self):
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with tempfile.TemporaryDirectory() as tmp, stub:
            from src.artifacts.store import file_digest

            root = Path(tmp)
            with (patch("src.artifacts.store.ArtifactStore"), patch.object(driver, "load_units"),
                  patch.object(driver, "target_data", return_value=self.data) as load,
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=tmp),
                  patch.object(sys, "argv", ["run", "--store", tmp, "--processed", tmp])):
                driver.main()
            _, entry, mapping, _, key = load.call_args.args
            self.assertEqual((entry["epoch"], entry["step"], entry["seed"]), (424, 50032, 42))
            self.assertEqual(mapping["steinmetz"][key], driver.COLLECTION)
            summary = json.loads((root / "summary.json").read_text())
            record = summary["conditions"]["Steinmetz"]
            source, scores = record["source"], record["scores"]
            self.assertEqual((source["n"], source["support"]["VISl"]), (2720, 0))
            self.assertEqual((len(source["assigned_mice"]), len(source["contributing_mice"])), (7, 6))
            with np.load(root / "heads.npz", allow_pickle=False) as head:
                self.assertEqual(tuple(head["classes"]), ("VISam", "VISp", "VISpm", "VISrl"))
                self.assertEqual(head["scaler_mean"][-1], 0)
                self.assertEqual(head["coef"].shape, (4, 256))
            with gzip.open(root / "predictions.csv.gz", "rt", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2026)
            self.assertEqual({r["mouse"] for r in rows}, set(driver.MICE))
            truth, calls = [r["area"] for r in rows], [r["Steinmetz"] for r in rows]
            self.assertNotIn("VISl", calls)
            self.assertEqual(truth.count("VISl"), 531)
            self.assertAlmostEqual(scores["balanced_accuracy"], 4 / 5)
            self.assertAlmostEqual(scores["macro_f1"], f1_score(truth, calls, labels=driver.VIS, average="macro"))
            receipts = json.loads((root / "eden-artifacts.json").read_text())
            self.assertEqual({r["collectionId"]: r["versionId"] for r in receipts["inputs"]},
                             {driver.DATA: driver.DATA_SHA, driver.EMBEDDINGS: driver.COLLECTION})
            self.assertEqual({r["kind"] for r in receipts["outputs"]}, {"metrics", "heads", "predictions"})
            for receipt in receipts["outputs"]:
                self.assertEqual(receipt["versionId"], file_digest(root / receipt["path"]))
