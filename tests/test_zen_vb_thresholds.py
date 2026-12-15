"""CPU checks for recording-balanced threshold selection on frozen scores."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_zen_vb_thresholds import evaluate, fit_threshold


def records(labels, name='one'):
    return [dict(recording_id=name, label=y) for y in labels]


class ThresholdTest(unittest.TestCase):
    def test_recordings_get_equal_weight(self):
        # Pooled BAcc would favor .5 on the long recording.
        rows = records([0] * 8 + [1] * 8) + records([0, 1], 'two')
        p = [.1] * 7 + [.35] + [.9] * 8 + [.1, .3]
        self.assertAlmostEqual(fit_threshold(rows, p), .2)
        scores = evaluate(rows, p, .2)
        self.assertEqual([s['default_bacc'] for s in scores], [1., .5])
        self.assertEqual([s['tuned_bacc'] for s in scores], [.9375, 1.])

    def test_default_and_duplicate_scores(self):
        self.assertEqual(fit_threshold(records([0, 1]), [.7, .7]), .5)
        self.assertEqual(fit_threshold(records([0, 1]), [.5, .6]), .5)
        scores = evaluate(records([0, 1]), [.5, .6], .5)
        self.assertEqual(scores[0]['default_bacc'], 1.)
        self.assertEqual(scores[0]['tuned_bacc'], 1.)

    def test_frozen_threshold_can_hurt_test(self):
        rows = records([0, 1])
        threshold = fit_threshold(rows, [.7, .9])
        self.assertAlmostEqual(threshold, .8)
        score = evaluate(rows, [.2, .6], threshold)[0]
        self.assertEqual((score['default_bacc'], score['tuned_bacc']), (1., .5))

    def test_matches_exhaustive_search_with_ties(self):
        rng = np.random.default_rng(42)
        labels = [[0, 1] + rng.integers(0, 2, n).tolist() for n in (3, 12, 46)]
        rows = [r for i, lab in enumerate(labels) for r in records(lab, str(i))]
        for _ in range(30):
            p = rng.integers(0, 11, len(rows)) / 10.
            def objective(t):
                rates = []
                first = 0
                for lab in labels:
                    pred = p[first:first+len(lab)] > t
                    for cls in (0, 1):
                        rates.append(np.mean(pred[np.array(lab) == cls] == cls))
                    first += len(lab)
                return np.mean(rates)
            opt = fit_threshold(rows, p)
            self.assertAlmostEqual(objective(opt), max(map(objective, [0., .5, 1., *p])))

    def test_reject_invalid_data(self):
        for lab, p in [([1, 1], [.5, .2]), ([0, 1], [.5, np.nan]), ([0, 1], [1.1, 0.]),
                       ([0, 2], [.5, .2]), ([0, 1], [.2]), ([], [])]:
            with self.assertRaises(ValueError):
                fit_threshold(records(lab), p)


if __name__ == '__main__':
    unittest.main(verbosity=2)
