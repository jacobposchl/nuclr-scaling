import numpy as np
import pytest

from scripts.probe_pooled_allen_ibl import (
    ALLEN, AREAS, POOLED, check_cohorts, codes, ibl_cohort, matched_samples, measures,
)


def test_observed_metrics_keep_false_calls_to_missing_classes():
    # VISl and VISpm have no true examples. Two calls to them are still errors.
    y = np.array([0, 0, 1, 3, 5])
    calls = np.array([0, 2, 4, 3, 0])
    mat, result = measures(y, calls)
    assert mat.shape == (6, 6) and mat.sum() == len(y)
    assert mat[0, 2] == mat[1, 4] == mat[5, 0] == 1
    assert result == pytest.approx(dict(observed_recall=1.5/4, observed_f1=1.5/4, accuracy=2/5))
    _, perfect = measures(y, y)
    assert set(perfect.values()) == {1.}
    with pytest.raises(ValueError):
        measures(y, calls + 6)


def test_matching_is_nested_paired_balanced_and_repeatable():
    y = np.tile(np.repeat(np.arange(6), 12), 2)
    d = np.repeat(ALLEN, len(y)//2)
    kwargs = dict(seeds=(15, 16), quotas=(2, 8))
    pairs = list(matched_samples(d, y, **kwargs))
    assert len(pairs) == 2 * 2 * 3
    saved = {}
    for (a, i), (b, j) in zip(pairs, matched_samples(d, y, **kwargs), strict=True):
        assert a == b
        np.testing.assert_array_equal(i, j)
        q, source, draw = a['quota'], a['source'], a['draw']
        assert len(np.unique(i)) == 6*q
        np.testing.assert_array_equal(np.bincount(y[i]), np.full(6, q))
        saved[draw, source, q] = set(i)
        if q == 8:
            assert saved[draw, source, 2] < set(i)
        if source == POOLED:
            for group in ALLEN:
                part = i[d[i] == group]
                np.testing.assert_array_equal(np.bincount(y[part]), np.full(6, q//2))
                assert set(part) < saved[draw, group, q]
        else:
            assert set(d[i]) == {source}
    assert saved[0, POOLED, 8] != saved[1, POOLED, 8]
    for invalid in (3, 14):
        with pytest.raises(ValueError):
            list(matched_samples(d, y, seeds=(1,), quotas=(invalid,)))


def example():
    rows = []
    archive = {}
    for group, split, labels in [('pretrain', 'pretrain', AREAS),
                                 ('heldout', 'eval', [AREAS[i] for i in (0, 1, 3, 5)])]:
        units = [f'{group}_{i}' for i in range(len(labels))]
        rows.extend(dict(unit_uid=u, split=split, subject_uid=group, firing_rate_hz=1.) for u in units)
        archive[group + '_units'] = np.array(units)
        archive[group + '_labels'] = np.array(labels)
        archive[group + '_animals'] = np.repeat(group, len(labels))
    return rows[::-1], archive


def test_id_join_does_not_assume_source_row_order():
    rows, archive = example()
    data = ibl_cohort(rows, archive)
    cohorts = {d: dict(labels=np.tile(AREAS, 2), indices=np.arange(12),
                       test=np.arange(12) >= 6, animals=np.repeat([d+'a', d+'b'], 6))
               for d in ALLEN}
    cohorts['IBL'] = data
    check_cohorts(cohorts)
    np.testing.assert_array_equal(data['indices'], np.arange(10)[::-1])
    np.testing.assert_array_equal(data['y'][data['test']], [0, 1, 3, 5])
    np.testing.assert_array_equal(codes(AREAS), np.arange(6))
    data['animals'][:] = 'same'
    with pytest.raises(ValueError, match='overlap'):
        check_cohorts(cohorts)


@pytest.mark.parametrize('change', [dict(split='pretrain'), dict(subject_uid='other'),
                                     dict(firing_rate_hz=0.)])
def test_rejects_changed_ibl_records(change):
    rows, archive = example()
    rows[0].update(change)
    with pytest.raises(ValueError, match='mismatch'):
        ibl_cohort(rows, archive)


def test_duplicate_units_fail():
    rows, archive = example()
    with pytest.raises(ValueError, match='Duplicate'):
        ibl_cohort(rows + [rows[0]], archive)
