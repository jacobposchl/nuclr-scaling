"""Regional checkpoint selection and class-weighted holdout tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from scripts import decode_original_regions as region


class RegionProbeTests(unittest.TestCase):
    def test_inventory(self):
        entries = [dict(run_id=run, model=model, steps=rate*epoch, epoch=epoch,
                        collection_id=f"{run}_{epoch}")
                   for model, (run, rate, epochs, _) in region.RUNS.items() for epoch in epochs]
        region.check_inventory(entries)
        with self.assertRaises(ValueError):
            region.check_inventory(entries[:-1])
        entries[-1]["steps"] += 1
        with self.assertRaises(ValueError):
            region.check_inventory(entries)

    def test_held_out_predictions(self):
        for d, classes in region.AREAS.items():
            with self.subTest(d=d), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                rng = np.random.default_rng(32)
                labels = np.repeat(classes, np.arange(len(classes)) + 7)
                test = np.arange(len(labels)) % 4 == 0
                x = rng.normal(size=(len(labels), 8)) * np.arange(1, 9)
                x[test] += 3
                indices = rng.permutation(len(labels))
                np.savez(dest/"cohort.npz", labels=labels, animals=test.astype(int), test=test, indices=indices)
                entry = dict(collection_id="fit", checkpoint_id="example", source=".", run_id="test",
                             epoch=5, steps=5550)
                with patch.object(region, "read_means", return_value=x):
                    result, counts = region.fit_one(dest, dest, d, entry, "id", dest/"cohort.npz")
                features = x[indices]
                scale = StandardScaler().fit(features[~test])
                head = LogisticRegression(class_weight="balanced", solver="newton-cg", C=1., max_iter=1000)
                head.fit(scale.transform(features[~test]), labels[~test])
                predicted = head.predict(scale.transform(features[test]))
                with np.load(dest/f"{d}_fit.npz") as saved:
                    np.testing.assert_allclose(saved["mean"], scale.mean_)
                    np.testing.assert_array_equal(saved["predictions"], predicted)
                self.assertAlmostEqual(result["macro_f1"], f1_score(labels[test], predicted, average="macro"))
                self.assertEqual(len(counts), len(classes))
                self.assertEqual(sum(r["actual"] for r in counts), test.sum())
