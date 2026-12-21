import unittest

import numpy as np

from scripts.transfer_joint_coupling import fit_sources, matched_pairs, score, SOURCES


class TransferTests(unittest.TestCase):
    def test_frozen_training_only(self):
        x = np.arange(15, dtype=float)
        y = np.r_[x[:4], -x[4:8], .5*x[8:12], 1., np.nan, 0.]
        dataset = np.repeat(SOURCES, 4).tolist() + list(SOURCES)
        held, p, heads = fit_sources(x[:, None], y, np.array(dataset),
                                     np.array(['pretrain']*12 + ['eval']*3))
        np.testing.assert_array_equal(np.flatnonzero(held), [12, 14])
        np.testing.assert_allclose(p, [[12, -12, 6], [14, -14, 7]])
        for i, s in enumerate(SOURCES):
            self.assertAlmostEqual(heads[s + '_mean'][0], i * 4 + 1.5)

    def test_pairs(self):
        n, concordance = matched_pairs(np.array(['a', 'a', 'b', 'a']), np.array([1., 1.1, 1., 3.]),
                                        np.arange(4), np.array([[1, 2, 1], [2, 1, 1], [0, 0, 0], [0, 0, 0]]))
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(concordance, [1., 0., .5])

    def test_equal_mouse_weight_and_paired_difference(self):
        test = dict(dataset=np.repeat(SOURCES, 10), subject_uid=np.tile([0]*3 + [1]*7, 3),
                    target=np.tile(np.arange(10), 3), probe_uid=np.ones(30), firing_rate_hz=np.ones(30))
        y = test['target']
        by_mouse, result = score(test, np.column_stack([y, y * np.where(y < 3, 1, -1), -y]))
        self.assertEqual((len(by_mouse), len(result)), (18, 9))
        np.testing.assert_allclose([r['rho'] for r in result[:3]], [1., 0., -1.], atol=1e-12)
        for r in result:
            if r['target'] == r['source']:
                self.assertEqual((r['delta_low'], r['delta_high']), (0., 0.))
