import numpy as np
import pytest

from scripts.probe_vis_ovr import (
    AREAS, SOURCES, TARGETS, TUNE_PLAN, auc, comparisons, final_entries, log_odds,
    source_folds, summarize, train_rows,
)


def test_fixed_grid_draws_and_matched_swaps():
    from scripts.probe_vis_ovr import FIXED_CS, SCALE_CS, samples
    assert FIXED_CS == (1e-4, 1e-3, 1e-2, 1e-1, 1.)
    assert set(SCALE_CS) == {1., .01}
    train = {}
    for i, d in enumerate(TARGETS):
        per_area = 1 if d == 'IBL' else 3
        y = np.tile(np.arange(6), 20 * per_area)
        mice = 20*i + np.repeat(np.arange(20), 6*per_area)
        train[d] = np.zeros((len(y), 2)), y, mice
    full = list(samples(train, False))
    assert len(full) == 5 and sum(len(TUNE_PLAN[s]) for _, s, *_ in full) == 8
    tasks = list(samples(train, True, seeds=[41]))
    assert len(tasks) == 5 + 2*(4*2+2) + 3
    idx = {(arm, s, p): parts for arm, s, p, _, _, parts in tasks}
    for d in ('VC', 'VB'):
        prev = set()
        for pct in (10, 25, 50, 75):
            single, = idx['mice', d, pct]
            pooled, ibl = idx['mice', d+'+IBL', pct]
            np.testing.assert_array_equal(single, pooled)
            np.testing.assert_array_equal(ibl, np.arange(len(train['IBL'][1])))
            assert prev < set(single)
            prev = set(single)
            mice = train[d][2]
            assert len(np.unique(mice[single])) == 20*pct//100
            assert not set(mice[single]) & set(np.delete(mice, single))
        keep, = idx['remainder', d, 0]
        swap, ibl = idx['swap', d+'+IBL', 0]
        np.testing.assert_array_equal(keep, swap)
        assert len(set(swap)) == len(swap)
        np.testing.assert_array_equal(np.bincount(train[d][1]),
                                      np.bincount(np.r_[train[d][1][swap], train['IBL'][1][ibl]]))


def test_scale_draws_require_all_areas_and_preserve_mice():
    from scripts.probe_vis_ovr import matched_remainder, mouse_draws
    labels = np.r_[np.tile(np.arange(5), 19), np.arange(6)]
    groups = np.r_[np.repeat(np.arange(19), 5), np.full(6, 19)]
    for p, idx, _ in mouse_draws(labels, groups, 62):
        assert set(labels[idx]) == set(range(6))
        assert len(np.unique(groups[idx])) == p//5
    with pytest.raises(ValueError, match='fractions'):
        list(mouse_draws(labels, groups, 0, [50, 10]))
    with pytest.raises(ValueError, match='Too few'):
        matched_remainder(labels, labels, 10)


def test_tuned_comparisons_match_both_held_out_panels():
    assert {t for targets in TUNE_PLAN.values() for t in targets} == {'VB', 'VC'}
    for target, other in [('VC', 'VB'), ('VB', 'VC')]:
        sources = [s for s, targets in TUNE_PLAN.items() if target in targets]
        assert sorted(sources) == sorted([target, other, 'IBL', other + '+IBL'])


def test_source_folds_preserve_dataset_splits_and_reject_animal_leakage():
    labels = np.tile(np.arange(6), 3)
    folds = np.repeat(np.arange(3), 6)
    plans = {'VB': (labels, folds, folds), 'IBL': (labels, folds+3, 2-folds)}
    y, mice = np.tile(labels, 2), np.r_[folds, folds+3]
    result = source_folds('VB+IBL', plans, y, mice)
    np.testing.assert_array_equal(result, np.r_[folds, 2-folds])
    with pytest.raises(AssertionError):
        source_folds('VB+IBL', plans, y, mice[::-1])
    bad = folds.copy()
    bad[0] = 1
    with pytest.raises(ValueError, match='leakage'):
        source_folds('VB', {'VB': (labels, bad, folds)}, labels, bad)


def test_sparse_validation_class_allowed_only_when_training_has_all_areas():
    folds = np.repeat(np.arange(3), 6)
    labels = np.tile(np.arange(6), 3)
    labels[0] = 1
    plans = {'IBL': (labels, folds, folds)}
    np.testing.assert_array_equal(source_folds('IBL', plans, labels, folds), folds)
    labels[6] = 1
    with pytest.raises(ValueError, match='Missing area'):
        source_folds('IBL', plans, labels, folds)


def test_final_baseline_uses_one_encoder_per_target():
    entries = [dict(model=d, steps=s) for d in TARGETS for s in (55000, 50000)]
    entries.append(dict(model='joint10', steps=150000))
    assert {d: e['steps'] for d, e in final_entries(entries).items()} == dict.fromkeys(TARGETS, 55000)
    assert comparisons(True) == [(d, (d,)) for d in TARGETS]
    assert comparisons(False) == [(s, TARGETS) for s in SOURCES]
    with pytest.raises(ValueError):
        final_entries([e for e in entries if e['model'] != 'IBL'])


def test_macro_f1_keeps_calls_to_absent_classes_as_misses():
    y = np.array([0, 0, 1, 3, 5])
    logits = np.eye(6)[[0, 2, 4, 3, 0]]
    areas, results = summarize(y, np.arange(len(y)), logits)
    assert results['observed_areas'] == 4
    assert results['observed_f1'] == pytest.approx((.5 + 0 + 1 + 0) / 4)
    assert [a['auc'] for a in areas if not a['positives']] == [None, None]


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
