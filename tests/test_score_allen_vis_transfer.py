import numpy as np
import pytest

from scripts.score_allen_vis_transfer import evaluate


def test_equal_area_weight_with_missing_calls():
    truth = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    pred = np.array([0, 0, 1, 1, 2, 3, 4, 0])
    ba, f1 = evaluate(truth, pred)
    assert ba == pytest.approx((2/3 + 4) / 6)
    assert f1 == pytest.approx((2/3 + 2/3 + 3) / 6)


@pytest.mark.parametrize('truth,pred', [
    (np.arange(5), np.arange(5)),
    (np.arange(6), np.arange(5)),
    (np.arange(6), np.arange(6) + 1),
    (np.arange(6), np.arange(6) - 1),
])
def test_invalid_labels_or_missing_support(truth, pred):
    with pytest.raises(ValueError):
        evaluate(truth, pred)
