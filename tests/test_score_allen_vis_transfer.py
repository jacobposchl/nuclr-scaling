import numpy as np
import pytest

from scripts.score_allen_vis_transfer import evaluate, pair_metrics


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


def test_pairwise_ranking_and_decisions_use_only_the_pair():
    y = np.array([0, 0, 1, 1, 2])
    scores = np.array([[0, -1, 9], [0, 0, 8], [0, 0, 7], [0, 1, 6], [9, -9, 0]])
    pairs = list(pair_metrics(y, scores, ['a', 'b', 'c']))
    assert len(pairs) == 3
    assert pairs[0] == dict(area_a='a', area_b='b', auc=0.875, recall_a=1., recall_b=.5)
    # A constant score shift can eliminate recall while preserving all rankings.
    shifted = list(pair_metrics(y, scores + [0, 4, 0], ['a', 'b', 'c']))
    assert [p['auc'] for p in shifted] == [p['auc'] for p in pairs]
    assert (shifted[0]['recall_a'], shifted[0]['recall_b']) == (0., 1.)


def test_order_and_sign_of_pairwise_margins():
    rng = np.random.default_rng(42)
    y = np.arange(50) % 6
    s = rng.normal(size=(50, 6))
    pairs = list(pair_metrics(y, s, range(6)))
    assert len(pairs) == 15
    for pair in pairs:
        i, j = pair['area_a'], pair['area_b']
        margin = s[:, j] - s[:, i]
        brute = np.mean(margin[y == j, None] > margin[y == i])
        assert pair['auc'] == pytest.approx(brute)
        assert pair['recall_a'] == np.mean(margin[y == i] <= 0)
        assert pair['recall_b'] == np.mean(margin[y == j] > 0)
