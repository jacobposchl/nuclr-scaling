import numpy as np
import pytest

from scripts.calibrate_allen_vis_offsets import REGIONS, calibrate, check_ranks, split


def fake_data():
    return dict(test=np.repeat([True, False], 6), animals=np.repeat(['test', 'train'], 6),
                labels=np.tile(sorted(REGIONS), 2), units=np.arange(12), indices=np.arange(12))


def test_split_keeps_source_vocabulary():
    (train, y), (test, t) = split(fake_data(), (6, 1, 6, 1))
    np.testing.assert_array_equal(train, np.arange(6, 12))
    np.testing.assert_array_equal(test, np.arange(6))
    np.testing.assert_array_equal(t, y)
    np.testing.assert_array_equal(y, np.arange(6))


@pytest.mark.parametrize('field', ['units', 'animals', 'indices', 'labels'])
def test_invalid_split(field):
    data = fake_data()
    data[field][0] = data[field][-1]
    with pytest.raises(ValueError):
        split(data, (6, 1, 6, 1))


def test_offset_can_change_all_calls_except_one_without_changing_ranking():
    y = np.arange(6)
    delta = np.array([-2., 0., 0., 0., 0., 0.])
    values = np.eye(6) - delta
    before = values.copy()
    def search(logits, labels):
        np.testing.assert_array_equal(labels, y)
        np.testing.assert_array_equal(logits, before)
        return delta, 2/42, 1.
    learned, raw, fit = calibrate(values, y, search)
    np.testing.assert_array_equal(before, values)
    np.testing.assert_array_equal((values + learned).argmax(1), y)
    check_ranks(y, values, values + learned)
    assert fit > raw
    with pytest.raises(AssertionError):
        check_ranks(y, values, -values)
