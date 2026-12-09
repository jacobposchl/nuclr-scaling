import unittest
import numpy as np

from scripts.decode_residual_representations import (
    partitions, fit_subtraction, representations, region_cohort, fit_decoder, saved_predict,
)


class ResidualDecodingTests(unittest.TestCase):
    def test_partition_rejects_shared_animal(self):
        rows = [dict(unit_uid='u0', subject_uid='a', split='pretrain'),
                dict(unit_uid='u1', subject_uid='a', split='eval')]
        with self.assertRaisesRegex(ValueError, 'leakage'):
            partitions(rows)

    def test_frozen_map_preserves_novel_signal_and_reconstructs_joint(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(300, 4)); w = rng.normal(size=(4, 6))
        novel = np.tile([-1., 1.], 150)
        y = x @ w + 2
        y[:, -1] += 5 * novel
        train = np.arange(300) < 240
        groups = np.repeat(np.arange(6), 40)
        weights, intercept, _, _ = fit_subtraction(x[train], y[train], groups)
        features = representations(x, y, weights, intercept)
        np.testing.assert_allclose(features['combined'][:, :6] + features['combined'][:, 6:] @ weights + intercept, y)
        model = fit_decoder(features['residual'][train], novel[train], [-1., 1.])
        predicted = model.predict(features['residual'][~train])
        self.assertGreater(np.mean(predicted == novel[~train]), .95)
        np.testing.assert_array_equal(saved_predict(model.coef_, model.intercept_, model.classes_, features['residual'][~train]), predicted)
        # Query changes cannot alter the frozen mapping or training residuals.
        modified = y.copy(); modified[~train] += 1000
        alternative = representations(x, modified, weights, intercept)
        np.testing.assert_array_equal(features['residual'][train], alternative['residual'][train])
        np.testing.assert_allclose(alternative['residual'][~train]-features['residual'][~train], 1000)

    def test_region_cohort_retains_exact_support_and_identity(self):
        rows = [dict(unit_uid='u'+str(i), split='pretrain' if i < 2 else 'eval') for i in range(5)]
        plan = dict(training={'VB':dict(indices=[0,1], classes=['A','B'])},
                    targets={'VB':dict(indices=[2,3,4])}, labels=['A','B','A','B','C'])
        result = region_cohort(rows[::-1], plan, rows, 'vb')
        self.assertEqual([rows[::-1][i]['unit_uid'] for i in result['indices']], ['u0','u1','u2','u3'])
        self.assertEqual(result['unsupported_eval_neurons'], 1)
        np.testing.assert_array_equal(result['train'], [True,True,False,False])

    def test_combination_contains_single_and_joint_linear_predictions(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(40, 3)); y = rng.normal(size=(40, 5))
        w = rng.normal(size=(3, 5)); b = rng.normal(size=5)
        values = representations(x, y, w, b)
        head = rng.normal(size=(5, 2)); bias = rng.normal(size=2)
        combined_head = np.vstack((head, w @ head))
        np.testing.assert_allclose(values['combined'] @ combined_head + b @ head + bias, y @ head + bias, atol=1e-12)


if __name__ == '__main__': unittest.main()
