"""Small synthetic checks. No training data or artifact store required."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.score_allen_cell_auroc import binary_probabilities, metrics, outer_probabilities


def test_binary_head_restores_scaling_and_keeps_score_ranking():
    saved = dict(classes=np.array(['Sst', 'Vip']), mean=np.array([10.]), scale=np.array([2.]),
                 coef=np.array([[2.]]), intercept=np.array([1.]))
    x = np.array([[6.], [8.], [9.], [10.]])
    p = binary_probabilities(x, saved)
    np.testing.assert_allclose(p[:, 1], 1. / (1. + np.exp([3., 1., 0., -1.])))
    y = np.array([0, 1, 0, 1])
    # A zero logit stays in class zero, as in the saved binary head.
    assert metrics(y, np.array([0, 0, 0, 1]), p)['macro_auroc_pct'] == 75.
    with pytest.raises(AssertionError):
        metrics(y, np.array([0, 0, 1, 1]), p)


def test_multiclass_probabilities_use_only_outer_training_mice():
    rng = np.random.default_rng(45)
    groups = np.repeat(np.arange(16), 4)
    y = groups % 3
    x = (rng.normal(size=(len(y), 4)) + y[:, None]).astype(np.float32)
    plan = (np.add.outer(np.arange(16), np.arange(16)) % 4) + 1
    np.fill_diagonal(plan, 0)
    fits = []

    def fit(features, labels, classes, *, C):
        outer = len(fits)
        fits.append(outer)
        np.testing.assert_array_equal(features, x[groups != outer])
        np.testing.assert_array_equal(labels, y[groups != outer])
        np.testing.assert_array_equal(classes, [0, 1, 2])
        model = Pipeline([('scaler', StandardScaler()), ('classifier', LogisticRegression(
            C=C, class_weight='balanced', solver='newton-cg', max_iter=1000))])
        return model.fit(features.astype(np.float64), labels)

    p = outer_probabilities(x, y, groups, plan, fit)
    assert len(fits) == 16
    expected = roc_auc_score(y, p, average='macro', multi_class='ovr')
    assert metrics(y, p.argmax(axis=1), p)['macro_auroc_pct'] == pytest.approx(100 * expected)
    p[0] = np.nan
    with pytest.raises(ValueError):
        metrics(y, y, p)
