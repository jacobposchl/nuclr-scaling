import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.transfer_inductive_vis_regions import REGIONS, confusion, write_rows
from scripts.transfer_vis_regions_to_ibl import observed_scores

OBSERVED = [0, 1, 3, 5]  # VISal, VISam, VISp, VISrl


class ObservedAreaTests(unittest.TestCase):
    def test_different_metrics_preserved_across_cohorts(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'conditions.csv'
            write_rows(file, [dict(scope='heldout', observed_f1=.25), dict(scope='pretrain', macro_f1=.5)])
            with file.open(newline='') as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[0]['macro_f1'], '')
            self.assertEqual(rows[1]['macro_f1'], '0.5')
            self.assertEqual(rows[1]['observed_f1'], '')

    def test_predictions_in_unobserved_areas_still_count(self):
        true = np.array(['VISal', 'VISal', 'VISam', 'VISp', 'VISrl', 'VISrl'])
        pred = np.array(['VISal', 'VISl', 'VISam', 'VISp', 'VISpm', 'VISrl'])
        s = observed_scores(confusion(true, pred), OBSERVED)
        self.assertAlmostEqual(float(s['observed_recall']), (0.5 + 1 + 1 + 0.5) / 4)
        f1 = [2 * 1 / (2 + 1), 1.0, 1.0, 2 * 1 / (2 + 1)]
        self.assertAlmostEqual(float(s['observed_f1']), np.mean(f1))
        self.assertAlmostEqual(float(s['accuracy']), 4 / 6)
        self.assertTrue(np.isnan(s['balanced_accuracy']))  # six-area score undefined
        self.assertTrue(np.isnan(s['macro_f1']))
        self.assertEqual(int(s['predicted'][REGIONS.index('VISl')]), 1)

    def test_missing_observed_area_in_draw_is_undefined(self):
        true = np.array(['VISal', 'VISam', 'VISp'])
        s = observed_scores(confusion(true, true), OBSERVED)
        self.assertTrue(np.isnan(s['observed_recall']))
        self.assertTrue(np.isnan(s['observed_f1']))

    def test_batched_matrices(self):
        true = np.array(['VISal', 'VISam', 'VISp', 'VISrl'])
        m = confusion(true, true)
        s = observed_scores(np.stack([m, 2 * m]), OBSERVED)
        np.testing.assert_allclose(s['observed_recall'], [1, 1])


if __name__ == '__main__':
    unittest.main()
