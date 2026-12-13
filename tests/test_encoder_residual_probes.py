import numpy as np
import unittest
from sklearn.linear_model import Ridge

from src.artifacts.encoder_residual_probes import ridge_path, select_mapping_penalty


def test_ridge_matches_sklearn_with_intercept_and_unequal_widths():
    rng = np.random.default_rng(7)
    x, y, query = rng.normal(size=(100, 6)), rng.normal(size=(100, 9)), rng.normal(size=(20, 6))
    y += 3
    penalties = [1e-6, .01, 1]
    scale = np.sum((x - x.mean(0)) ** 2) / x.shape[1]
    for penalty, actual in zip(penalties, ridge_path(x, y, query, penalties)):
        expected = Ridge(alpha=penalty * scale).fit(x, y).predict(query)
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_residual_preserves_independent_signal_and_removes_shared_signal():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(4000, 6))
    independent = rng.normal(size=4000)
    y = np.column_stack((x @ rng.normal(size=(6, 4)) + 5, independent))
    train, test = np.arange(3000), np.arange(3000, 4000)
    penalty = select_mapping_penalty(x[train], y[train], np.repeat(np.arange(30), 100), [1e-6, .01, 1])
    residual = y[test] - ridge_path(x[train], y[train], x[test], [penalty])[0]
    assert np.mean(residual[:, :4] ** 2) < 1e-6
    assert np.corrcoef(residual[:, 4], independent[test])[0, 1] > .99


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(test) for test in (
        test_ridge_matches_sklearn_with_intercept_and_unequal_widths,
        test_residual_preserves_independent_signal_and_removes_shared_signal))
