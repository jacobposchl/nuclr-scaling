import unittest

import numpy as np

from src.artifacts.embedding_spectrum import dataset_moments, entropy_rank, spectrum_metrics
from src.artifacts.rd_comparison import DATASETS


class EmbeddingSpectrumTests(unittest.TestCase):
    def test_rank_one_and_isotropic_spectra(self):
        self.assertAlmostEqual(entropy_rank([3, 0, 0]), 1)
        self.assertAlmostEqual(entropy_rank([2, 2, 2]), 3)
        metrics, _ = spectrum_metrics(np.zeros(3), np.eye(3))
        self.assertAlmostEqual(metrics['rankme_centered'], 3)
        self.assertAlmostEqual(metrics['participation_ratio'], 3)
        self.assertAlmostEqual(metrics['pc1_variance_fraction'], 1 / 3)

    def test_uniform_scaling_and_mean_offset(self):
        mean, covariance = np.array([1., 2., 3.]), np.diag([9., 4., 1.])
        original, _ = spectrum_metrics(mean, covariance)
        scaled, _ = spectrum_metrics(mean * 7, covariance * 49)
        for metric in ['rankme_centered', 'rankme_raw', 'mean_energy_fraction', 'participation_ratio']:
            self.assertAlmostEqual(original[metric], scaled[metric])
        self.assertAlmostEqual(scaled['centered_rms_spread'], 7 * original['centered_rms_spread'])
        offset, _ = spectrum_metrics(mean + 100, covariance)
        self.assertAlmostEqual(offset['rankme_centered'], original['rankme_centered'])
        self.assertAlmostEqual(offset['centered_rms_spread'], original['centered_rms_spread'])
        self.assertLess(offset['rankme_raw'], original['rankme_raw'])

    def test_equal_dataset_covariance_matches_weighted_svd(self):
        rng = np.random.default_rng(5)
        arrays = [rng.normal(size=(count, 4)) + i for i, count in enumerate([4, 7, 12])]
        datasets = np.concatenate([np.repeat(ds, len(x)) for ds, x in zip(DATASETS, arrays)])
        x = np.concatenate(arrays)
        mean, covariance, count = dataset_moments(x, datasets)['Pooled']
        self.assertEqual(count, 23)
        weights = np.concatenate([np.full(len(a), 1 / (3 * len(a))) for a in arrays])
        np.testing.assert_allclose(mean, weights @ x)
        metrics, _ = spectrum_metrics(mean, covariance)
        singular = np.linalg.svd((x - mean) * np.sqrt(weights[:, None]), compute_uv=False)
        self.assertAlmostEqual(metrics['rankme_centered'], entropy_rank(singular))
        self.assertAlmostEqual(metrics['centered_rms_spread'] ** 2, weights @ np.sum((x - mean) ** 2, axis=1))
        self.assertAlmostEqual(metrics['raw_rms_norm'] ** 2, weights @ np.sum(x ** 2, axis=1))
        self.assertNotAlmostEqual(entropy_rank(singular), entropy_rank(singular ** 2))


if __name__ == '__main__':
    unittest.main()
