from types import SimpleNamespace

import numpy as np
import pytest

from scripts.tune_vb_lolcat_transfer import (
    DEFAULT, GRID, choose, cutoff, evaluate, macro, score_grid, vc_choices,
)


def test_binary_optimum_matches_exhaustive_cut_and_retains_ties():
    rng = np.random.default_rng(83)
    for _ in range(30):
        z = rng.integers(-5, 6, size=24).astype(float)
        y = np.arange(24) % 2
        threshold, raw, optimized = cutoff(y, z)
        assert raw == pytest.approx(macro(y, z > 0))
        assert optimized == pytest.approx(max(macro(y, z > c) for c in np.arange(-6, 7, .5)))
        assert macro(y, z > threshold) == pytest.approx(optimized)
    assert cutoff(np.array([0, 1]), np.array([0., 3.])) == (0., 1., 1.)


def test_c_only_and_cut_only_restrict_different_parameters():
    y = np.array([0, 1, 0, 1])
    scores = np.tile([1., 3., 1., 3.], (len(GRID), 1))
    scores[-1] -= 2.
    a, b, both = choose(y, scores)
    assert a == (len(GRID)-1, 0., 1.)
    assert b == (DEFAULT, 2., 1.)
    assert both == (0, 2., 1.)  # smallest C when more than one is optimal


def test_no_held_out_label_or_score_enters_selection():
    groups = np.repeat([0, 3, 5, 6, 8, 9], 4)
    y = np.repeat([0, 1, 0, 1, 0, 1], 4)
    scores = np.random.default_rng(41).normal(size=(len(GRID), len(y)))
    choices = dict(vc_choices(y, groups, scores))
    for group in choices:
        mask = groups == group
        changed = scores.copy()
        changed[:, mask] += 100.
        alternate = dict(vc_choices(y ^ mask.astype(int), groups, changed))
        assert choices[group] == alternate[group]
    fake_source = [(0, 0., 0.), (DEFAULT, -.5, 0.), (1, .5, 0.)]
    margins, settings = evaluate(fake_source, scores, y, groups)
    np.testing.assert_array_equal(margins[0], scores[DEFAULT])
    np.testing.assert_array_equal(margins[2], scores[DEFAULT]+.5)
    for j, group in enumerate(np.unique(groups)):
        np.testing.assert_array_equal(settings[j], choices[group])
        for i, (k, cut, _) in enumerate(choices[group], 4):
            np.testing.assert_array_equal(margins[i, groups == group], scores[k, groups == group]-cut)


def test_grid_fits_only_vb_and_excludes_each_vb_fold():
    x = np.arange(12).reshape(-1, 1)
    y, folds = np.arange(12) % 2, np.arange(12) // 4
    calls = []

    def fit(train, labels, classes, *, C):
        assert train.max() < 12
        ids = set(train[:, 0])
        calls.append(C)

        def margin(z):
            assert not ids.intersection(z[:, 0])
            return z[:, 0]+C

        return SimpleNamespace(decision_function=margin)

    oof, scores = score_grid(x, y, folds, np.arange(len(y)), x+100, fit)
    assert calls == list(GRID)*4
    np.testing.assert_allclose(oof, x.T+np.array(GRID)[:, None])
    np.testing.assert_allclose(scores, oof+100)
    with pytest.raises(ValueError, match='overlap'):
        score_grid(x, y, folds, y, x+100, fit)
