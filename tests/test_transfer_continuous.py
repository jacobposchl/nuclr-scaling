import unittest
import numpy as np

from scripts.transfer_continuous import PLAN, SOURCES, cohort, fit, summarize


class TestContinuousTransfer(unittest.TestCase):
    def setUp(self):
        def records(start, split):
            n = 21
            x = np.arange(n, dtype=float)
            return dict(x=np.stack((x, np.ones_like(x)), axis=1), target=x**2,
                        firing_rate_hz=2*x+5, dataset=np.repeat(list(PLAN), 7),
                        subject_uid=np.repeat(np.arange(3)+start, 7),
                        unit_uid=np.arange(n)+100*start, session_uid=np.repeat(np.arange(3), 7),
                        probe_uid=np.zeros(n), brain_region=np.zeros(n), split=np.repeat(split, n))
        self.train = records(1, 'pretrain')
        self.test = records(4, 'eval')

    def test_source_masks_and_one_pooled_intercept(self):
        pred, heads = fit(self.train, self.test, 'target')
        self.assertEqual(pred.shape, (21, 6))
        for i, s in enumerate(SOURCES):
            keep = np.isin(self.train['dataset'], s.split('+'))
            x, y = self.train['x'][keep, 0], self.train['target'][keep]
            slope, bias = np.polyfit(x, y, 1)
            np.testing.assert_allclose(pred[:, i], slope*self.test['x'][:, 0]+bias, atol=1e-10)
            self.assertEqual(heads[s+'_n'], len(y))
            self.assertAlmostEqual(heads[s+'_mean'][0], x.mean())
        self.assertFalse(np.allclose(pred[:, 3], pred[:, 1:3].mean(axis=1)))
        self.test['target'] *= -2.
        np.testing.assert_array_equal(fit(self.train, self.test, 'target')[0], pred)

    def test_rate_and_comparisons(self):
        pred, _ = fit(self.train, self.test, 'firing_rate_hz')
        np.testing.assert_allclose(pred, np.repeat(self.test['firing_rate_hz'][:, None], 6, axis=1))
        mice, rows = summarize(self.test, 'firing_rate_hz', pred, draws=10)
        self.assertEqual(len(rows), 12)
        for t, plan in PLAN.items():
            self.assertEqual(t, plan[0])
            self.assertEqual(set(plan[1:3]), set(PLAN)-{t})
            self.assertEqual(set(plan[3].split('+')), set(plan[1:3]))
        for r in mice+rows:
            self.assertAlmostEqual(r['rho'], 1.)
            self.assertAlmostEqual(r['shuffled'], 0.)
            self.assertAlmostEqual(r['mae'], 0.)

    def test_equal_weight_and_paired_bootstrap(self):
        pred = np.repeat(self.test['target'][:,None], 6, axis=1)
        self.test['subject_uid'][:3] = 20
        pred[:3, 1] *= -1
        _, rows = summarize(self.test, 'target', pred, draws=300)
        self.assertEqual(rows[1]['mice'], 2)
        self.assertAlmostEqual(rows[1]['rho'], 0.)
        self.assertAlmostEqual(rows[1]['delta'], -1.)
        self.assertAlmostEqual(rows[1]['delta_low'], -2.)
        self.assertAlmostEqual(rows[1]['delta_high'], 0.)

    def test_cohort_alignment_and_leakage(self):
        both = {k: np.concatenate([self.train[k],self.test[k]]) for k in self.train}
        selected = cohort(both, self.test, 'eval')
        np.testing.assert_array_equal(selected['x'], self.test['x'])
        self.test['unit_uid'] = self.test['unit_uid'][::-1]
        with self.assertRaises(AssertionError):
            cohort(both, self.test, 'eval')
        self.test['subject_uid'][0] = self.train['subject_uid'][0]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            fit(self.train, self.test, 'target')


if __name__ == '__main__':
    unittest.main()
