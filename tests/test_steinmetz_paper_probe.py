"""Synthetic checks for the published Steinmetz probe and checkpoint selection."""

import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

from scripts import steinmetz_paper_probe as probe


def fixture():
    groups = (("lederberg", "moniz"), ("muller", "radnitz"), ("richards", "tatum"),
              ("theiler",), ("cori", "forssmann", "hench"))
    rows = []
    for i, group in enumerate(groups):
        for mouse in group:
            for j, label in enumerate(("HPF", "TH", "VIS", "TH", "MB", "HPF", "TH")):
                if mouse == "theiler" and label == "MB":
                    continue  # The released fourth validation fold has no midbrain units.
                rows.append((f"{mouse}_u{j * 5}", mouse, "area", label,
                             "test" if i == 4 else "train", str(i if i < 4 else -1)))
    return rows


class PaperProbeTest(unittest.TestCase):
    def test_resampling_order(self):
        y = np.array("TH HPF VIS HPF TH TH VIS VIS TH TH MB MB".split())
        # RandomOverSampler(default strategy, random_state=42), HPF then MB then VIS.
        expected = [*range(12), 1, 3, 1, 10, 10, 11, 2, 2]
        for _ in range(2):
            np.testing.assert_array_equal(probe.resample_indices(y), expected)
        with self.assertRaisesRegex(ValueError, "training class"):
            probe.resample_indices(y[:-2])

    def test_split_guards(self):
        ids, mice, areas, labels, split, _ = np.array(fixture()).T
        data = (np.ones((len(ids), 2), np.float32), ids, mice, areas, labels, split)
        with self.assertRaisesRegex(ValueError, "CV assignment"):
            probe.ordered_data(data)
        split[0] = "test"
        with self.assertRaisesRegex(ValueError, "held-out"):
            probe.ordered_data(data)
        ids[0] = ids[1]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            probe.ordered_data(data)
        with self.assertRaisesRegex(ValueError, "E424"):
            probe.evaluate_epochs([], None)

    def test_selection_and_saved_fits(self):
        rows = fixture()
        ids, mice, areas, y, split, folds = np.array(sorted(rows)).T
        cv = folds.astype(int)
        test = cv == -1
        x = np.eye(4, dtype=np.float32)[np.searchsorted(probe.FOUR, y)]
        datasets, features = [], {}
        for epoch in (85, 170, 424):
            # The first two epochs tie on validation but fail on the held-out mice.
            features[epoch] = x.copy()
            shifted = cv == 0 if epoch == 424 else test
            features[epoch][shifted] = np.roll(x[shifted], 1, axis=1)
            perm = np.random.default_rng(epoch).permutation(len(ids))
            data = tuple(v[perm] for v in (features[epoch], ids, mice, areas, y, split))
            datasets.append((dict(epoch=epoch, step=118 * epoch, checkpoint_id=str(epoch),
                                  target_id=f"collection{epoch}"), data))

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                probe, "CV_SHA256", probe.assignment_hash(rows)):
            output = Path(tmp)
            result = probe.evaluate_epochs(datasets, output)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["winning_epoch"], 85)
            self.assertEqual(result["scores"]["macro_f1"], 0)
            self.assertGreater(result["e424_scores"]["macro_f1"], 0)
            self.assertEqual(result["scores"]["n"], int(test.sum()))
            self.assertEqual({p.name for p in output.iterdir()}, {"heads.npz", "predictions.csv.gz"})
            with gzip.open(output / "predictions.csv.gz", "rt", newline="") as stream:
                calls = list(csv.DictReader(stream))
            self.assertEqual(len(calls), 3 * len(ids))
            with np.load(output / "heads.npz", allow_pickle=False) as heads:
                for record in result["cv"]:
                    epoch = record["epoch"]
                    part = [r for r in calls if int(r["epoch"]) == epoch]
                    np.testing.assert_array_equal([r["id"] for r in part], ids)
                    np.testing.assert_array_equal([r["cv_fold"] for r in part], folds)
                    pred = np.array([r["prediction"] for r in part])
                    pooled = f1_score(y[~test], pred[~test], average="macro")
                    self.assertAlmostEqual(pooled, record["scores"]["macro_f1"])
                    for k in (-1, 0, 1, 2, 3):
                        query = cv == k
                        train = ~test & ~query
                        prefix = f"e{epoch}_" + ("test" if k == -1 else f"cv{k}")
                        sampled = heads[prefix + "_rows"]
                        np.testing.assert_array_equal(np.unique(sampled), np.flatnonzero(train))
                        self.assertEqual(len(set(np.unique(y[sampled], return_counts=True)[1])), 1)
                        ref = features[epoch][sampled].astype(np.float64)
                        mean, scale = heads[prefix + "_scaler_mean"], heads[prefix + "_scaler_scale"]
                        np.testing.assert_allclose(mean, ref.mean(axis=0))
                        np.testing.assert_allclose(scale, ref.std(axis=0))
                        logits = ((features[epoch][query] - mean) / scale) @ heads[prefix + "_coef"].T
                        choices = (logits + heads[prefix + "_intercept"]).argmax(axis=1)
                        np.testing.assert_array_equal(heads[prefix + "_classes"][choices], pred[query])
