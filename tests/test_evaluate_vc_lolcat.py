from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluate_vc_lolcat import evaluate, macro, nested, parse_plan, splits


def make_plan():
    table = np.tile(np.array([1, 2, 3, 4]*4), (16, 1))
    np.fill_diagonal(table, 0)
    return parse_plan(''.join(map(str, table.flatten())))


def test_inner_folds_partition_training_only():
    groups = np.repeat(np.arange(16), np.arange(1, 17))
    folds = list(splits(groups, make_plan()))
    assert len(folds) == 80
    for outer in range(16):
        val = []
        for j, k, train, test in folds[outer*5:outer*5+5]:
            assert outer == j
            assert set(groups[train]).isdisjoint(groups[test])
            assert outer not in groups[train]
            if k:
                assert outer not in groups[test]
                val.extend(test)
            else:
                np.testing.assert_array_equal(test, np.where(groups == j)[0])
        assert sorted(val) == np.flatnonzero(groups != outer).tolist()


@pytest.mark.parametrize('bad', ['1'*256, '01234', '0'*256, '01234567'*32])
def test_reject_wrong_fold_plan(bad):
    with pytest.raises(ValueError):
        parse_plan(bad)


def test_nested_selection_is_per_mouse_with_earliest_tie():
    truth = np.array([0, 1, 2, 2])
    pred = np.array([[0, 0, 2, 0], [1, 1, 1, 2]])
    cv = np.array([[.6, .4, .3, .2], [.6, .5, .1, .6]])
    best, called, score = nested(truth, np.arange(4), pred, cv)
    assert best.tolist() == [0, 1, 0, 1]
    assert called.tolist() == truth.tolist()
    assert score == 1.


def test_macro_pools_all_animals_and_rejects_missing_calls():
    y = np.array([0, 0, 1, 2])
    assert macro(y, np.array([0, 1, 1, 2])) == pytest.approx((2/3+2/3+1)/3)
    with pytest.raises(ValueError):
        macro(y, np.array([0, 1, 1, 255]))


def test_prediction_coverage_and_animal_exclusion():
    groups = np.repeat(np.arange(16), 2)
    y = groups % 3
    x = groups[:, None]
    def fit(features, labels, classes):
        def predict(query):
            assert set(features[:, 0]).isdisjoint(query[:, 0])
            return query[:, 0] % 3
        return SimpleNamespace(predict=predict)
    folds = list(splits(groups, make_plan()))
    calls, score, inner, cv = evaluate(x, y, groups, folds, SimpleNamespace(map=map), fit)
    assert score == 1. and cv == [1.]*16
    np.testing.assert_array_equal(calls, y)
    np.testing.assert_array_equal(inner == 255, groups == np.arange(16)[:, None])
