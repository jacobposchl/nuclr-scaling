import unittest

import numpy as np

from scripts.extract_joint_coupling import bin_counts, coupling, spans


class CouplingTests(unittest.TestCase):
    def test_counts(self):
        windows = [dict(start=a, end=a+20, index=i) for i, a in enumerate([0, 20, 60])]
        t = np.array([-2., 0., .15, 1., 2., 20., 40., 54., 60., 79.9, 80.])
        idx = np.array([0, 0, 2, 1, 2, 0, 0, 0, 2, 0, 0])
        got = bin_counts(t, idx, np.array([1, -1, 0]), 2, windows, np.searchsorted, chunk=2)
        expected = np.zeros((2, 60))
        expected[0, [0, 2, 40]] = 1
        expected[1, [0, 20, 59]] = 1
        np.testing.assert_array_equal(got, expected)
        windows[1]['start'] -= 1
        windows[1]['end'] -= 1
        with self.assertRaises(ValueError):
            spans(windows)

    def test_excludes_self_and_other_probes(self):
        counts = np.array([[0, 1, 2, 4], [3, 1, 0, 2], [0, 3, 2, 0],
                           [1, 1, 1, 1], [0, 1, 0, 0], [999, 0, 1, 9]])
        r, peers = coupling(counts, np.array(list('aaabbc')))
        np.testing.assert_array_equal(peers, [2, 2, 2, 1, 1, 0])
        for i in range(3):
            other = np.delete(counts[:3], i, axis=0).sum(0)
            self.assertAlmostEqual(r[i], np.corrcoef(counts[i], other)[0, 1])
        self.assertTrue(np.isnan(r[3:]).all())
