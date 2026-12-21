import numpy as np
import pytest

from scripts.score_joint_lolcat_ranking import probe, project, rank


def test_binary_score_is_vip_positive_and_reproduces_calls():
    h = dict(coef=np.array([[3., 4.]]), intercept=np.array([1.]),
             offsets=np.array([0., -2.]), classes=np.array(['Sst', 'Vip']),
             predictions=np.array(['Sst', 'Vip']))
    x = np.array([[0., 0.], [1., 1.]])
    np.testing.assert_allclose(project(h, x, native=True), [-.2, 1.2])
    h['predictions'][:] = 'Vip'
    with pytest.raises(AssertionError):
        project(h, x, native=True)


def test_ternary_ranking_excludes_pv_even_if_pv_wins():
    h = dict(coef=np.array([[0., 0.], [-1., 0.], [1., 0.]]), intercept=np.zeros(3),
             offsets=np.array([99., 1., 3.]), classes=np.array(['Pvalb', 'Sst', 'Vip']),
             predictions=np.array(['Pvalb', 'Pvalb', 'Pvalb']))
    x = np.array([[1., 1.], [0., 1.], [-1., 1.]])
    scores = project(h, x, native=True)
    np.testing.assert_allclose(scores, [2., 1., 0.])
    h['offsets'][0] = -100.
    np.testing.assert_allclose(project(h, x), scores)
    assert rank(np.array([1, 0, 0]), scores) == 1.


def test_auroc_is_pooled_with_half_credit_for_ties():
    y, s = np.array([0, 0, 1, 1]), np.array([1., 2., 2., 3.])
    assert rank(y, s) == rank(y, 4*s-50) == .875
    assert rank(y, -s) == .125
    with pytest.raises(ValueError):
        rank(y[:2], s[:2])
    with pytest.raises(ValueError):
        rank(y, np.full(len(y), np.nan))


def test_reject_degenerate_weight_difference():
    with pytest.raises(ValueError, match='Degenerate'):
        probe(dict(coef=np.ones((3, 2)), intercept=np.zeros(3), offsets=np.zeros(3),
                   classes=['Pvalb', 'Sst', 'Vip']))
