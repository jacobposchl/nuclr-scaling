import numpy as np
import pytest

from scripts.transfer_vb_lolcat import check_source, test_cohort as select_target, transfer


def test_filter_keeps_outer_indices_and_omits_pv():
    rows = {str(i): dict(session_id=s, old_lolcat_celltype=l)
            for i, (s, l) in enumerate([('b', 'Pvalb'), ('c', 'Vip'), ('a', 'Sst'), ('c', 'Vip')])}
    plan = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
    mask, data = select_target(rows, plan)
    np.testing.assert_array_equal(mask, [False, True, True, True])
    np.testing.assert_array_equal(data['groups'], [2, 0, 2])
    np.testing.assert_array_equal(data['labels'], [1, 0, 1])
    plan[1, 2] = 0
    with pytest.raises(ValueError, match='membership'):
        select_target(rows, plan)


def test_fit_once_on_vb_train_even_with_many_test_cells():
    x = np.array([[-1.], [100.], [1.], [-100.]])
    y = np.array([0, 1, 1, 0])
    test = np.array([False, True, False, True])
    target = np.array([[0.], [-8.], [9.]])
    batches = []

    class Head:
        def decision_function(self, z):
            return z[:, 0]

        def predict(self, z):
            return (self.decision_function(z) > 0).astype(int)

    def fit(a, b, classes):
        batches.append(a)
        np.testing.assert_array_equal(a, [[-1.], [1.]])
        np.testing.assert_array_equal(b, [0, 1])
        np.testing.assert_array_equal(classes, [0, 1])
        return Head()

    calls, score, check = transfer(x, y, test, target, fit)
    assert len(batches) == 1
    np.testing.assert_array_equal(calls, [0, 0, 1])
    np.testing.assert_array_equal(score, target[:, 0])
    np.testing.assert_array_equal(check, [1, 0])


def test_reject_wrong_source_split_and_overlap():
    data = dict(indices=np.arange(2), labels=np.array(['Sst', 'Vip']), test=np.array([False, True]),
                animals=np.array(['a', 'b']), units=np.array(['x', 'y']))
    rows = [dict(unit_uid=u, subject_uid=a, cell_type=l, optotagged_cell_type=l,
                 brain_region='VISp', firing_rate_hz=1., optotagging_cre_positive='True', split=s)
            for u, a, l, s in zip(data['units'], data['animals'], data['labels'], ('pretrain', 'eval'))]
    check_source(rows, data, ['VISp'])
    rows[0]['split'] = 'eval'
    with pytest.raises(ValueError, match='mismatch'):
        check_source(rows, data, ['VISp'])
    data['animals'][0] = 'b'
    with pytest.raises(ValueError, match='overlap'):
        check_source(rows, data, ['VISp'])
