"""Check strict four-area fitting, identity controls, exported scores and heads."""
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
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from scripts import evaluate_steinmetz_four_vis as driver
from scripts.evaluate_steinmetz_regions import VIS, assignment_hash


def fixture():
    rows = []
    support = ((189, 235, 422, 317, 0), (0, 0, 40, 0, 0), (63, 296, 253, 0, 211))
    for mouse, counts in zip(driver.transfer.MICE, support, strict=True):
        for area, n in zip(VIS, counts, strict=True):
            rows.extend((f"{mouse}_{area}_{i}", mouse, area, "test") for i in range(n))
    for area, n in zip(driver.CLASSES, (1154, 1016, 383, 167), strict=True):
        rows.extend((f"train_{area}_{i}", f"m{i % 6}", area, "train") for i in range(n))
    rows.append(("other", "richards", "VISa", "train"))
    ids, mice, areas, split = np.asarray(rows).T
    x = np.zeros((len(ids), 256), dtype=np.float32)
    for i, area in enumerate(driver.CLASSES):
        x[areas == area, i] = 1
    x[split == "test", -1] = 1000  # A test-set scaler would be different.
    x[~np.isin(areas, driver.CLASSES)] = np.nan
    return x, ids, mice, areas, np.full(len(ids), "VIS"), split


class FourVisualTest(unittest.TestCase):
    def test_metrics_ties_and_softmax_rankings(self):
        truth = np.repeat(driver.CLASSES, [7, 9, 4, 12])
        logits = np.random.default_rng(11).normal(size=(len(truth), 4))
        logits[0] = logits[-1]
        mice = np.repeat("mouse", len(truth))
        scores, calls = driver.metrics(truth, mice, logits)
        expected = roc_auc_score(truth, softmax(logits, axis=1), multi_class="ovr", average=None)
        np.testing.assert_allclose(list(scores["auroc_ovr"].values()), expected)
        self.assertAlmostEqual(scores["macro_auroc_ovr"], expected.mean())
        self.assertAlmostEqual(scores["macro_f1"], f1_score(truth, calls, average="macro"))
        tied, _ = driver.metrics(truth, mice, logits * 0)
        self.assertEqual(tied["macro_auroc_ovr"], 0.5)

    def test_reject_overlap_and_wrong_classes(self):
        data = fixture()
        data[1][-2] = data[1][0]
        with self.assertRaisesRegex(ValueError, "training split"):
            driver.local_training(data)
        with self.assertRaisesRegex(ValueError, "Four areas"):
            driver.evaluate(None, VIS, None, driver.CLASSES, None)

    def test_all_five_probes_exclude_visl_before_fit_and_scoring(self):
        data = fixture()
        _, ids, mice, areas, _, split = data

        def digest(mask):
            return assignment_hash(zip(ids[mask], mice[mask], areas[mask], strict=True))

        def target(store, entry, mapping, units, key):
            order = np.random.default_rng(entry["epoch"]).permutation(len(ids))
            return tuple(c[order] for c in data)

        def source_rows(root, index, name, partitions):
            y = np.repeat(VIS, 3)
            x = np.zeros((len(y), 256))
            for i, area in enumerate(driver.CLASSES):
                x[y == area, i] = 1
            x[y == "VISl"] = np.nan
            return x, y, dict(n=len(y), assignment_sha256=name)

        spec = json.loads(driver.SPEC.read_text())
        checkpoints = {driver.transfer.SOURCES[k][1]: e["checkpoint_id"]
                       for k, e, *_ in driver.transfer.conditions(spec)}
        store = Mock()
        store.read.side_effect = lambda kind, aid, verify: dict(recipe=dict(
            checkpoint_id=checkpoints[aid], output="unit_mean", normalization="none",
            representation="encoder", dtype="bfloat16", window=dict(duration_seconds=20, step_seconds=20)))
        counts = dict(VB=12, VC=12, IBL=12, Joint=36, Steinmetz=2720)
        stub = patch.dict(sys.modules, {"fcntl": ModuleType("fcntl")}) if sys.platform == "win32" else nullcontext()
        with tempfile.TemporaryDirectory() as tmp, stub:
            from src.artifacts.store import file_digest

            root = Path(tmp)
            store.path.return_value = root
            (root / "index.json").write_text('{"dimension":256}')
            with (patch("src.artifacts.store.ArtifactStore", return_value=store),
                  patch.object(driver, "load_units"), patch.object(driver, "target_data", side_effect=target),
                  patch.object(driver.source, "_source_rows", side_effect=source_rows) as loaded,
                  patch.object(driver.transfer, "SOURCE_COUNTS", dict(VB=15, VC=15, IBL=15)),
                  patch.object(driver.transfer, "COHORT_SHA", digest(split == "test")),
                  patch.object(driver.fixed, "TRAIN_SHA", digest((split == "train") & (areas != "VISa"))),
                  patch.object(driver, "TEST_SHA", digest((split == "test") & (areas != "VISl"))),
                  patch.object(driver, "TRAIN_N", counts), patch.object(driver, "LOCAL_F1", 1),
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=tmp),
                  patch.object(sys, "argv", ["run", "--store", tmp, "--processed", tmp])):
                driver.main()
            self.assertEqual(loaded.call_count, 6)
            with (root / "scores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["encoder"] for r in rows], list(counts))
            self.assertEqual([int(r["epoch"]) for r in rows], [112, 214, 45, 14, 424])
            with np.load(root / "predictions.npz", allow_pickle=False) as saved:
                self.assertEqual(tuple(saved["classes"]), driver.CLASSES)
                self.assertEqual(len(set(saved["id"])), 1495)
                for row in rows:
                    name = row["encoder"]
                    self.assertEqual(int(row["n_train"]), counts[name])
                    self.assertEqual(int(row["n_test"]), 1495)
                    self.assertAlmostEqual(float(row["macro_f1_pct"]), 100)
                    self.assertAlmostEqual(float(row["macro_auroc_ovr_pct"]), 100)
                    np.testing.assert_array_equal(saved[name], saved["area"])
                    with np.load(root / f"heads-{name}.npz", allow_pickle=False) as head:
                        self.assertEqual(tuple(head["classes"]), driver.CLASSES)
                        self.assertEqual(head["scaler_mean"][-1], 0)
            manifest = json.loads((root / "eden-artifacts.json").read_text())
            self.assertEqual((len(manifest["inputs"]), len(manifest["outputs"])), (10, 8))
            for r in manifest["outputs"]:
                self.assertEqual(r["versionId"], file_digest(root / r["path"]))

            # Reuse all five heads. The original local table includes the 531 VISl queries.
            data[0][areas == "VISl"] = 0
            original = root / "original"
            original.mkdir()
            with np.load(root / "heads-Steinmetz.npz", allow_pickle=False) as f:
                head = {k: f[k] for k in f.files if k != "sources"}
            np.savez(original / "heads.npz", **head)
            select = np.flatnonzero(split == "test")
            select = select[np.argsort(ids[select])]
            calls = head["classes"][driver.decision(head, data[0][select]).argmax(1)]
            path = original / "predictions.csv.gz"
            with gzip.open(path, "wt", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "mouse", "area", "Steinmetz"))
                writer.writerows(zip(ids[select], mice[select], areas[select], calls, strict=True))
            hashes = {n: file_digest(root / f"heads-{n}.npz") for n in counts}
            hashes["Steinmetz"] = file_digest(original / "heads.npz")
            new = root / "rescore"
            with (patch("src.artifacts.store.ArtifactStore", return_value=store),
                  patch.object(driver, "load_units"), patch.object(driver, "target_data", side_effect=target),
                  patch.object(driver.source, "_source_rows", side_effect=source_rows),
                  patch.object(driver.transfer, "SOURCE_COUNTS", dict(VB=15, VC=15, IBL=15)),
                  patch.object(driver.transfer, "COHORT_SHA", digest(split == "test")),
                  patch.object(driver.fixed, "TRAIN_SHA", digest((split == "train") & (areas != "VISa"))),
                  patch.object(driver, "TEST_SHA", digest((split == "test") & (areas != "VISl"))),
                  patch.object(driver, "TRAIN_N", counts), patch.object(driver, "HEAD_SHA", hashes),
                  patch.object(driver, "CALL_SHA", file_digest(path)),
                  patch.object(driver, "EXTERNAL_SHA",
                               "aed1c845bf706fb1786854711d115b4dc1ff1ac0f0ee3117ef06ba3db48398ae"),
                  patch.object(driver, "evaluate", wraps=driver.evaluate) as refit,
                  patch.dict(os.environ, EDEN_OUTPUT_DIR=str(new)),
                  patch.object(sys, "argv", ["run", "--store", tmp, "--processed", tmp,
                        "--external-heads", tmp, "--original-steinmetz", str(original)])):
                driver.main()
            self.assertEqual(refit.call_count, 1)
            self.assertEqual((root / "scores.csv").read_bytes(), (new / "scores.csv").read_bytes())
            local = json.loads((new / "summary.json").read_text())["conditions"]["Steinmetz"]
            comparison = local["training"]["comparison"]
            self.assertEqual(comparison["verified_original_calls"], 2026)
            self.assertEqual(comparison["refit_changed_calls"], 0)
            self.assertFalse(comparison["archive_matches_prior"])


if __name__ == "__main__":
    unittest.main()
