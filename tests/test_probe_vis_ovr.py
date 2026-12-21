import numpy as np
import pytest

from scripts.probe_vis_ovr import AREAS, SOURCES, TARGETS, auc, log_odds, summarize, train_rows


def test_rank_half_credit_and_undefined_cases():
    y = np.array([True, False, True, False])
    assert auc(y, np.array([2., 1., 1., 0.])) == .875
    assert auc(~y, np.array([2., 1., 1., 0.])) == .125
    assert auc(y, np.ones(4)) == .5
    for flag in (True, False):
        assert auc(np.full(4, flag), np.ones(4)) is None
    with pytest.raises(ValueError):
        auc(y, np.array([1., 2., 3., np.nan]))


def test_softmax_ovr_matches_direct_ranking_and_is_shift_invariant():
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1, 3, 5], 8)
    groups = np.tile(np.arange(4), 8)
    z = rng.normal(size=(len(y), len(AREAS)))
    prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(log_odds(z), np.log(prob / (1 - prob)))
    np.testing.assert_allclose(log_odds(z + rng.normal(size=(len(y), 1))), log_odds(z))
    areas, metrics = summarize(y, groups, z)
    assert metrics['observed_areas'] == 4
    expected = []
    for j, row in enumerate(areas):
        if j not in y:
            assert row['auc'] is None and not row['positive_mice']
            continue
        assert row['positive_mice'] == 4
        p = prob[y == j, j, None]
        n = prob[y != j, j]
        expected.append(np.mean(p > n) + .5 * np.mean(p == n))
        assert row['auc'] == expected[-1]
    assert metrics['mean_ovr'] == pytest.approx(np.mean(expected))


def test_saturated_probabilities_preserve_order():
    z = np.zeros((2, 6))
    z[:, 0] = [1000., 1100.]
    assert log_odds(z)[0, 0] < log_odds(z)[1, 0]


def test_six_sources_include_only_training_cells_and_disjoint_mice():
    data, features = {}, {}
    for i, d in enumerate(TARGETS):
        data[d] = dict(test=np.arange(12) >= 6, y=np.tile(np.arange(6), 2),
                       animals=2*i + np.repeat([0, 1], 6))
        features[d] = np.full((12, 3), i)
        features[d][6:] = -1
    assert len(set(SOURCES)) == 6
    for source in SOURCES:
        x, y, mice = train_rows(source, data, features)
        domains = {TARGETS.index(d) for d in source.split('+')}
        assert set(x[:, 0]) == domains
        assert set(mice) == {2*i for i in domains}
        assert len(y) == 6 * len(domains)
    data['IBL']['animals'][-1] = data['VB']['animals'][0]
    with pytest.raises(ValueError, match='leakage'):
        train_rows('VB+VC', data, features)
