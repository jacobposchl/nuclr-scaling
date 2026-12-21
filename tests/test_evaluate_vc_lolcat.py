from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluate_vc_lolcat import (
    checksum, evaluate, inventory, macro, nested, parse_plan, splits, vc_evaluation_sessions,
)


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


def test_joint_evaluation_only_uses_vc_test_sessions():
    records = [dict(dataset_id='allen_visual_coding', session_id=f's{i:02}',
                    split='eval' if i < 16 else 'pretrain') for i in range(58)]
    expected = [s['session_id'] for s in records[:16]]
    mixed = [dict(dataset_id='other', session_id='s00', split='eval'), *records[::-1]]
    for rows in (records, mixed):
        assert vc_evaluation_sessions(rows, expected) == records[:16]
    for rows in (mixed[:-1], mixed + [records[0]], records[1:]+[records[-1]]):
        with pytest.raises(ValueError, match='cohort'):
            vc_evaluation_sessions(rows, expected)


@pytest.mark.parametrize('encoder,epochs,first,last', [
    ('vc', [*range(5, 211, 5), 214], 1170, 50076),
    ('joint', list(range(1, 42)), 3658, 149978),
])
def test_inventory_step_schedule_and_coverage(tmp_path, encoder, epochs, first, last):
    manifests = {}
    lines = ['run_id\tepoch\tkind\tpath']
    for e in epochs:
        manifests['collections', f'c{e}'] = dict(recipe=dict(
            checkpoint_id=f'p{e}', representation='encoder', output='unit_mean', normalization='none'))
        manifests['checkpoints', f'p{e}'] = dict(recipe=dict(training=dict(completed_epochs=e)))
        lines.extend([f'r\t{e}\tcollections\tc{e}', f'r\t{e}\tcheckpoints\tp{e}'])
    path = tmp_path / 'inventory.tsv'
    path.write_text('\n'.join(lines))
    store = SimpleNamespace(read=lambda kind, key, verify: manifests[kind, key])
    expected = checksum(''.join(f'c{e}' for e in epochs))
    entries = inventory(store, path, 'r', expected, encoder)
    assert [r['epoch'] for r in entries] == epochs
    assert (entries[0]['steps'], entries[-1]['steps']) == (first, last)
    with pytest.raises(ValueError, match='collection IDs'):
        inventory(store, path, 'r', 'wrong', encoder)
    path.write_text('\n'.join(lines[:-1]))
    with pytest.raises(ValueError, match='complete checkpoint'):
        inventory(store, path, 'r', expected, encoder)
