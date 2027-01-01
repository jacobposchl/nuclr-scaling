"""Small CPU references for leave-one-stimulus-out unbalanced transport."""

import json

import numpy as np
import pytest
import torch

from scripts import allen_stimulus_transport as ot


def data(n, seed):
    x = np.random.default_rng(seed).normal(size=(n, 3, 9))
    return ot.normalize(torch.from_numpy(x.astype("float32")))


@pytest.mark.parametrize("held", range(3))
def test_tiling_and_duals_match_independent_unbalanced_reference(held):
    x, y = data(7, 1), data(11, 2)
    p, lu, lv, diag = ot.solve(x, y, held, tile=3)
    sim = np.mean([x[:, i].double().numpy() @ y[:, i].double().numpy().T
                   for i in range(3) if i != held], axis=0)
    a, b = np.ones(len(x))/len(x), np.ones(len(y))/len(y)
    k = np.outer(a, b) * np.exp((sim - 1) / .02)
    v = np.ones(len(y))
    for _ in range(500):
        u = (a / (k @ v)) ** (.3 / .32)
        v = (b / (k.T @ u)) ** (.3 / .32)
    raw = np.outer(u, v) * k
    np.testing.assert_allclose(diag["raw_mass"], raw.sum(), rtol=1e-5)
    np.testing.assert_allclose(p.numpy(), raw / raw.sum(), rtol=3e-5, atol=1e-7)
    np.testing.assert_allclose(k * np.exp(lu[:, None] + lv), raw, rtol=5e-5, atol=1e-7)
    assert diag["max_log_change"] < ot.TOL
    assert diag["effective_vb"] < len(x)
    assert 1 <= diag["median_effective_vc_per_vb"] <= len(y)
    assert 0 < diag["median_top_vc_share"] <= 1

    # Flipping only the held-out vectors must change evaluation but never the plan.
    replacement = x.clone()
    replacement[:, held] *= -1
    again = ot.solve(replacement, y, held, tile=3)[0]
    torch.testing.assert_close(p, again, atol=0, rtol=0)
    indices = np.stack([np.arange(len(y)), np.arange(len(y))[::-1]])
    scores = ot.cosine_scores(p, x[:, held], y[:, held], indices)
    direct = [(p * (x[:, held] @ y[idx.copy(), held].T)).sum().item() for idx in indices]
    np.testing.assert_allclose(scores, direct, atol=1e-6)
    np.testing.assert_allclose(ot.cosine_scores(p, replacement[:, held], y[:, held], indices), -scores)


def metadata():
    return dict(area=np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, -1]),
                cell=np.array([0, 0, 1, 1, 1, 1, 0, 0, -1, -1]),
                protocol=np.repeat(["BO", "FC"], [4, 6]),
                mouse=np.repeat(["a", "b", "c", "d", "e"], 2),
                session=np.repeat(["1", "2", "3", "4", "5"], 2))


def test_control_strata_and_mouse_labels():
    b = metadata()
    draws = ot.controls(b, 30)
    for name in draws:
        np.testing.assert_array_equal(draws[name], ot.controls(b, 30)[name])
        assert (draws[name][1:] != draws[name][0]).any()
    assert draws["area"].shape == (31, 9)
    assert draws["cell"].shape == (31, 8)
    for row in draws["cosine"]:
        np.testing.assert_array_equal(b["session"][row], b["session"])
    for row in draws["area"]:
        np.testing.assert_array_equal(np.sort(row[:8].reshape(4, 2), axis=1), [[0, 1]] * 4)
        assert row[8] == 0
    for row in draws["cell"]:
        np.testing.assert_array_equal(np.sort(row.reshape(2, 2, 2), axis=1), [[[0, 0], [1, 1]]] * 2)
    for row in draws["cell_mouse"]:
        np.testing.assert_array_equal(row[::2], row[1::2])
        np.testing.assert_array_equal(row.reshape(2, 4).sum(1), [2, 2])
    b["cell"][1] = 1
    assert "cell_mouse" not in ot.controls(b, 30)


def test_agreement_conditions_on_labeled_mass():
    p = torch.tensor([[.30, .01, .07], [.04, .01, .11], [.20, .10, .16]], dtype=torch.float64)
    scores, info = ot.agreement(p, np.array([0, -1, 1]), np.array([True, False, True]),
                               {"cell": np.array([[0, 1], [1, 0]])}, ot.TYPES)
    observed = info["cell"]
    assert observed["labeled_mass"] == pytest.approx(.73)
    np.testing.assert_allclose(observed["matrix"], np.array([[.30, .07], [.20, .16]]) / .73)
    np.testing.assert_allclose(scores["cell"], np.array([.46, .27]) / .73)
    np.testing.assert_allclose(observed["given_vb"], [.30/.37, .16/.36])
    np.testing.assert_allclose(observed["given_vc"], [.30/.50, .16/.23])
    assert observed["independent"] == pytest.approx((.37*.50 + .36*.23)/.73**2)


def test_labels_require_eligible_positive_tag_only():
    row = dict(subject_uid="m", session_uid="s", firing_rate_hz=1., brain_region="VISp",
               cell_type="Vip", optotagged_cell_type="Vip", optotagging_cre_positive="True")
    rows = [row, dict(row, firing_rate_hz=0), dict(row, brain_region="CA1"), dict(row, cell_type="Pvalb"),
            dict(row, cell_type="Sst", optotagged_cell_type="Unlabeled", optotagging_cre_positive="False")]
    meta = ot.annotations(rows, ["VB"] * 3 + ["BO", "FC"])
    np.testing.assert_array_equal(meta["area"], [3, -1, -1, 3, 3])
    np.testing.assert_array_equal(meta["cell"], [1, -1, -1, -1, 0])
    with pytest.raises(ValueError, match="Unverified"):
        ot.annotations(rows[-1:], ["VB"])
    with pytest.raises(ValueError, match="zero-length"):
        ot.normalize(torch.zeros(2, 3, 9))


def test_paired_null_means_and_label_blind_plans():
    x, y = data(10, 8), data(10, 9)
    a, b = metadata(), metadata()
    summary, saved = ot.evaluate(x, y, a, b, repeats=19)
    json.dumps(summary, allow_nan=False)
    assert summary["vc"]["cell"] == dict(neurons=8, mice=4, sessions=4, classes={
        "Sst": dict(neurons=4, mice=2, sessions=2), "Vip": dict(neurons=4, mice=2, sessions=2)})
    for k in ("cosine", "area", "cell", "cell_mouse"):
        draws = saved[f"scores_{k}"]
        assert draws.shape == (3, 20)
        np.testing.assert_allclose(draws[:, 0], [f[k]["observed"] for f in summary["folds"].values()])
        assert summary["mean"][k] == ot.summarize(draws.mean(0))
    a["cell"][:8] = 1 - a["cell"][:8]
    _, swapped = ot.evaluate(x, y, a, b, repeats=19)
    np.testing.assert_allclose(swapped["scores_cell"], 1 - saved["scores_cell"])
    for key in saved:
        if "cell" not in key:
            np.testing.assert_array_equal(saved[key], swapped[key])
    assert ot.summarize(np.array([1., .2, .3, 1.]))["p_ge"] == .5
