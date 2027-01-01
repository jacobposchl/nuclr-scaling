"""The two evaluation grids must remain independent in a paired pass."""
import h5py
import numpy as np
import pytest

from scripts.run_joint_ot_eval import ExtraMeans


def test_paired_reduction(tmp_path):
    bounds = [(0, 20), (10, 30), (20, 40), (30, 50), (35, 55)]
    masks = dict(full=np.ones(5, dtype=bool), gabors=np.array([0, 1, 0, 0, 1], bool))
    groups = ExtraMeans(bounds, bounds[:4:2], masks)
    assert groups.keep.tolist() == [True, False, True, False, False]
    base = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
    encoders = dict(joint=base, ot=base * 3 - 7)
    primary = {k: np.zeros(base.shape[1:]) for k in encoders}
    for start in (0, 3):
        for k, values in encoders.items():
            groups.add(k, start, values[start:start+3], primary[k])
    for k, values in encoders.items():
        np.testing.assert_equal(primary[k], values[0] + values[2])
        with h5py.File(tmp_path / (k + ".h5"), "w") as out:
            groups.save(k, out)
            for name, mask in masks.items():
                item = out["mixing"][name]
                assert item.attrs["windows"] == mask.sum()
                np.testing.assert_equal(item[:], values[mask].mean(axis=0))


def test_incomplete_and_off_grid():
    masks = dict(full=np.ones(1, bool))
    with pytest.raises(ValueError, match="nested"):
        ExtraMeans([(1, 21)], [(0, 20)], masks)
    groups = ExtraMeans([(0, 20)], [(0, 20)], masks)
    with pytest.raises(ValueError, match="order"):
        groups.add("joint", 1, None, None)
    with pytest.raises(ValueError, match="Incomplete"):
        groups.save("ot", None)
