import itertools
import unittest

import numpy as np

from scripts.transfer_cv2 import cv2, filter_units, moments


class CV2Tests(unittest.TestCase):
    def test_stream(self):
        t = np.array([0., .1, .2, .4, .6, .7, .8, 1., 1.5, 3., 4., 5., 6.])
        u = np.array([0, 1, 0, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0])
        for chunk in (1, 2, 5, 30):
            val, pairs, counts = cv2(t, u, np.array([1, 0, -1]), 2, [(0, 1), (3, 6)],
                                     np.searchsorted, chunk=chunk)
            np.testing.assert_array_equal(counts, [2, 7])
            np.testing.assert_array_equal(pairs, [0, 3])
            self.assertTrue(np.isnan(val[0]))
            self.assertAlmostEqual(val[1], 4/9)

    def test_duplicate_spikes(self):
        val, pairs, _ = cv2(np.array([1., 1., 1., 2.]), np.zeros(4, dtype=int),
                            np.array([0]), 1, [(0, 3)], np.searchsorted)
        self.assertEqual(pairs[0], 1)
        self.assertEqual(val[0], 2)

    def test_observed_and_exact_nulls(self):
        y = np.array([.1, .3, .6, 1.2, .4])
        x = np.column_stack([y, 2*y + 1, -y])
        result = moments(y, x, np.array([0, 0, 1, 1, 1]))
        np.testing.assert_allclose(result['pearson'], [1, 1, -1])
        self.assertAlmostEqual(result['r2'][0], 1)
        self.assertLess(result['r2'][1], 0)
        ref = []
        for left in itertools.permutations(y[:2]):
            for right in itertools.permutations(y[2:]):
                t = np.array(left + right)
                ref.append([[np.corrcoef(t, p)[0, 1], 1 - np.mean((p-t)**2)/t.var()] for p in x.T])
        np.testing.assert_allclose(np.mean(ref, axis=0).T,
                                   [result['shuffled_pearson'], result['shuffled_r2']])

    def test_missing_values(self):
        rows = dict(unit_uid=np.array(['a', 'b']), subject_uid=np.array(['x', 'x']))
        r = filter_units(rows, {'a': (np.nan, 0), 'b': (.5, 1)})
        self.assertEqual(r['cv2'].tolist(), [.5])
        self.assertEqual(r['unit_uid'].tolist(), ['b'])
