"""Exercise the four-checkpoint transfer CLI with synthetic source and target rows."""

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

from scripts import evaluate_steinmetz_source_transfer as driver
from scripts.evaluate_steinmetz_all_vis import visual_auroc
from scripts import steinmetz_source_probe as source


def synthetic_target():
    # Match the published per-mouse support; no single mouse covers all five areas.
    counts = ((189, 235, 422, 317, 0), (0, 0, 40, 0, 0), (63, 296, 253, 0, 211))
    rows = [(f"{mouse}_{area}_{i}", mouse, area, "test")
            for mouse, group in zip(driver.MICE, counts, strict=True)
            for area, n in zip(driver.VIS, group, strict=True) for i in range(n)]
    sha = driver.assignment_hash(r[:3] for r in rows)
    rows.extend([("a", "tatum", "VISp", "train"), ("b", "cori", "VISa", "test")])
    ids, mice, areas, split = np.array(rows).T
    x = np.zeros((len(ids), 256), dtype=np.float32)
    for i, area in enumerate(driver.VIS):
        x[areas == area, i] = 1
    x[-2:] = np.nan  # Any accidental use of a training or sixth-area row fails prediction.
    return (x, ids, mice, areas, np.full(len(ids), "VIS"), split), sha


def source_rows(root, index, name, partitions):
    y = np.repeat(driver.VIS, 3)
    x = np.repeat(np.eye(5, 256), 3, axis=0)
    return x, y, dict(n=len(y), support=dict.fromkeys(driver.VIS, 3), assignment_sha256=name)


class TransferTest(unittest.TestCase):
    def test_pooled_visual_auroc(self):
        from scipy.special import softmax
        from sklearn.metrics import roc_auc_score

        truth = np.repeat(driver.VIS, [1, 3, 5, 7, 11])
        logits = np.random.default_rng(123).normal(size=(len(truth), len(driver.VIS)))
        logits[0] = logits[-1]  # A positive/negative tie.
        expected = roc_auc_score(truth, softmax(logits, axis=1), labels=list(driver.VIS),
                                 multi_class="ovr", average=None)
        result = visual_auroc(truth, logits)
        np.testing.assert_allclose([result["auroc_ovr"][k] for k in driver.VIS], expected)
        self.assertAlmostEqual(result["macro_auroc_ovr"], expected.mean())
        self.assertEqual(visual_auroc(truth, logits * 0)["macro_auroc_ovr"], 0.5)

    def test_held_out_assignments_and_coverage(self):
        data, sha = synthetic_target()
        with patch.object(driver, "COHORT_SHA", sha):
            x, ids, mice, areas = driver.held_out(data)
            self.assertEqual(len(ids), 2026)
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(set(mice), set(driver.MICE))
            self.assertEqual(set(areas), set(driver.VIS))
            data[1][0] = "new_id"
            with self.assertRaisesRegex(ValueError, "assignments"):
                driver.held_out(data)
            data[3][data[3] == "VISrl"] = "VISpm"
            with self.assertRaisesRegex(ValueError, "cohort"):
                driver.held_out(data)

    def test_mismatched_source(self):
        n = driver.SOURCE_COUNTS["IBL"]
        support = dict(zip(driver.VIS, source.EXPECTED["IBL"], strict=True))
        meta = dict(checkpoint_id="encoder", source_id="collection", sources=["IBL"], n=n,
                    support=support, datasets={"IBL": dict(n=n, assignment_sha256="a")})
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            driver.validate_source(meta, dict(checkpoint_id="encoder"), "collection",
                                   ("IBL",), {"IBL": "b"})

    def test_full_cli(self):
        data, sha = synthetic_target()
        spec = json.loads(driver.SPEC.read_text())
        plan = list(driver.conditions(spec))
        self.assertEqual([e["epoch"] for _, e, *_ in plan], [112, 214, 45, 14])
        self.assertEqual([s for _, _, s, *_ in plan], [("VB",), ("VC",), ("IBL",), ("VB", "VC", "IBL")])
        checkpoints = {driver.SOURCES[k][1]: e["checkpoint_id"] for k, e, *_ in plan}

        def read(kind, aid, verify):
            self.assertTrue(verify)
            return dict(recipe=dict(checkpoint_id=checkpoints[aid], output="unit_mean",
                                    representation="encoder", normalization="none", dtype="bfloat16",
                                    window=dict(duration_seconds=20, step_seconds=20)))

        def target(store, entry, mapping, units, key):
            match, = [r for r in plan if r[0] == key]
            self.assertEqual(entry["checkpoint_id"], match[1]["checkpoint_id"])
            self.assertEqual(mapping["steinmetz"][key], match[-1])
            order = np.random.default_rng(entry["epoch"]).permutation(len(data[1]))
            return tuple(column[order] for column in data)

        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with tempfile.TemporaryDirectory() as tmp, stub:
            root = Path(tmp)
            (root / "index.json").write_text('{"dimension":256}')
            store = Mock()
            store.read.side_effect = read
            store.path.return_value = root
            from src.artifacts.store import file_digest

            with (patch("src.artifacts.store.ArtifactStore", return_value=store),
                  patch.object(source, "_source_rows", side_effect=source_rows) as rows,
                  patch.object(driver, "load_units"), patch.object(driver, "target_data", side_effect=target),
                  patch.object(driver, "COHORT_SHA", sha),
                  patch.object(driver, "SOURCE_COUNTS", dict.fromkeys(driver.SOURCE_COUNTS, 15)),
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=tmp),
                  patch.object(sys, "argv", ["run", "--store", tmp, "--processed", tmp])):
                driver.main()
            self.assertEqual(rows.call_count, 6)
            summary = json.loads((root / "summary.json").read_text())
            records = summary["conditions"]
            self.assertEqual(set(records), set(driver.SOURCES))
            for name, result in records.items():
                self.assertEqual(result["source"]["n"], 45 if name == "Joint" else 15)
                scores = result["scores"]
                self.assertEqual((scores["n"], scores["macro_f1"], scores["balanced_accuracy"]), (2026, 1, 1))
                self.assertEqual(scores["per_mouse"]["forssmann"]["confusion"][2][2], 40)
                with np.load(root / f"heads-{name}.npz", allow_pickle=False) as saved:
                    self.assertEqual(saved["checkpoint_id"].item(), result["checkpoint_id"])
                    np.testing.assert_allclose(saved["scaler_mean"][:5], 0.2)
            with gzip.open(root / "predictions.csv.gz", "rt", newline="") as stream:
                calls = list(csv.DictReader(stream))
            self.assertEqual(len(calls), 2026)
            self.assertTrue(all(row[k] == row["area"] for row in calls for k in driver.SOURCES))
            manifest = json.loads((root / "eden-artifacts.json").read_text())
            self.assertEqual(len(manifest["inputs"]), 9)
            self.assertEqual(len(manifest["outputs"]), 6)
            for r in manifest["outputs"]:
                self.assertEqual(file_digest(root / r["path"]), r["versionId"])
