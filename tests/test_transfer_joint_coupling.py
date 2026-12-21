import unittest

import numpy as np

from scripts.transfer_joint_coupling import (fit_sources, matched_pairs, score, SOURCES,
                                             regional_subset, regional_counts)


class TransferTests(unittest.TestCase):
    def test_area_filter_preserves_labels_peers_and_split(self):
        labels = ['VISp', 'VIS', 'VISli', 'VISam', 'VISpm', 'CA1', 'VISpl5', 'VISp2/3',
                  'VISrl6b', 'VISal1', 'VISl4', 'VISa6b', 'VISpor5', 'VISli6a']
        n = len(labels)
        data = dict(brain_region=np.array(labels), dataset=np.array(['VC']*3 + ['VB']*3 + ['IBL']*8),
                    split=np.array(['pretrain', 'eval'] * 7), subject_uid=np.arange(n),
                    probe_uid=np.arange(n), peers=np.arange(n) + 90, target=np.arange(n) / n)
        selected = regional_subset(data)
        ix = [0, 3, 4, 7, 8, 9, 10]
        np.testing.assert_array_equal(selected['area'], ['VISp', 'VISam', 'VISpm', 'VISp', 'VISrl', 'VISal', 'VISl'])
        for key in data:
            np.testing.assert_array_equal(selected[key], data[key][ix])
        coverage = list(regional_counts(selected))
        self.assertEqual(len(coverage), 36)
        self.assertEqual(sum(r['units'] for r in coverage), len(ix))

    def test_broad_ibl_preserves_allen_visual_selection(self):
        data = dict(brain_region=np.array(['CA1', 'VISp', 'VISam', 'CA1', 'CA1', 'VISp5', 'void', 'cc']),
                    dataset=np.repeat(['VC', 'VB', 'IBL'], [2, 2, 4]), target=np.arange(8))
        mapping = {'CA1': 'HPF', 'VISp5': 'Isocortex', 'void': None, 'cc': None}
        kept = regional_subset(data, mapping)
        np.testing.assert_array_equal(kept['target'], [1, 2, 4, 5])
        np.testing.assert_array_equal(kept['area'], ['VISp', 'VISam', 'HPF', 'Isocortex'])
        with self.assertRaisesRegex(ValueError, 'Unknown IBL'):
            regional_subset(data, {'CA1': 'HPF'})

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
