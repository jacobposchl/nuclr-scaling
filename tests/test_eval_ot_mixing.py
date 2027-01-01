"""Toy-data checks for the paired E41 all-unit and held-out mixing reports."""
import json

import numpy as np
import pytest

from scripts import eval_ot_mixing as mix


@pytest.mark.parametrize("protocol", ["VB", "BO", "FC"])
def test_full_grid_and_distinct_presentations(monkeypatch, protocol):
    vb = protocol == "VB"
    raw = [(0, 35, "gabor" if vb else "gabors"),
           (0 if vb else 35, 320, "spontaneous"),
           (320, 345, "flash" if vb else "flashes")]
    if vb:
        raw.extend([(345, 375, "active"), (375, 410, "passive")])
    else:
        raw.extend([(345, 375, "natural_movie_one_shuffled"), (375, 410, "natural_movie_three")])
        if protocol == "BO":
            raw.append((410, 433, "natural_scenes"))
    monkeypatch.setattr(mix, "annotations", lambda *args: raw)
    dataset = "VB" if vb else mix.VC
    end = raw[-1][1]
    grid = [(s, s + 20) for s in range(0, end - 19, 10)]
    if grid[-1][1] != end:
        grid.append((end - 20, end))
    masks = mix.window_groups(None, dataset, 5, {"intervals": [(0, end)]}, grid)
    assert set(masks) == {"full", *mix.SHARED, *mix.SPECIFIC[protocol]}
    assert all(mask.dtype == bool and mask.any() for mask in masks.values())
    assert masks["full"].all()
    assert np.flatnonzero(masks["gabors"]).tolist() == [0, 1]
    assert np.flatnonzero(masks["matched_spontaneous"]).tolist() == list(range(4, 31))
    assert np.flatnonzero(masks["flashes"]).tolist() == [32]
    if vb:
        assert np.flatnonzero(masks["active"]).tolist() == [35]
        assert np.flatnonzero(masks["passive"]).tolist() == [38, 39]
    else:
        assert np.flatnonzero(masks["movies"]).tolist() == [35, 38, 39]
        if protocol == "BO":
            assert np.flatnonzero(masks["scenes"]).tolist() == [41, 42]


def test_equal_weight_raw_means_then_cosine_and_constant_triplets():
    values = dict(full=1, gabors=2, matched_spontaneous=5, flashes=9, movies=7, scenes=3)
    means = {k: np.full((2, 256), v, dtype=np.float64) for k, v in values.items()}
    for i, key in enumerate(mix.SHARED):
        means[key][1] = 1.0 + i * 1e-6
    pooled, keep = mix._conditions(means, "BO", 2)
    assert pooled.dtype == np.float32
    np.testing.assert_allclose(pooled[:, 0, 0], [1, 16 / 3, 5])
    assert keep.tolist() == [True, False]  # equal only after historical FP16 rounding
    del means["scenes"]
    assert mix._conditions(means, "FC", 2)[0][2, 0, 0] == 7


def test_exact_knn_ties_and_same_animal_exclusion_across_sessions():
    x = np.ones((19, 4))
    mice = np.arange(len(x)) % 5
    expected = [np.flatnonzero(mice != m)[:10] for m in mice]
    np.testing.assert_array_equal(mix._neighbors(x, mice, "cpu", batch=4), expected)
    with pytest.raises(ValueError, match="other-mouse"):
        mix._neighbors(x, np.zeros(len(x), int), "cpu")


def _session(protocol, subject, sid, held, n, rng):
    d = mix.VB if protocol == "VB" else mix.VC
    rows = [dict(unit_uid=f"{d}/{sid}/{i}", dataset_id=d, session_id=str(sid),
                 subject_uid=f"allen/{subject}") for i in range(n)]
    keys = ("full",) + mix.SHARED + mix.SPECIFIC[protocol]
    means = {m: {k: rng.standard_normal((n, 256)) for k in keys} for m in ("joint", "ot")}
    return dict(dataset=d, sid=sid, rows=rows, held_out=held, means=means)


def test_frozen_mask_weighting_and_held_out_gallery():
    rng = np.random.default_rng(821)
    sessions = [_session("VB", 1, 11, True, 8, rng), _session("VB", 1, 12, True, 3, rng),
                _session("VB", 2, 13, True, 4, rng), _session("BO", 3, 14, True, 7, rng),
                _session("BO", 4, 15, True, 2, rng), _session("FC", 5, 16, False, 5, rng)]
    for model, index in (("joint", 2), ("ot", 1)):
        for k in mix.SHARED:
            sessions[0]["means"][model][k][index] = 1
    result = mix.evaluate_mixing(sessions, device="cpu")
    json.dumps(result, allow_nan=False)
    assert result["full"]["counts"]["VB"]["eligibility_disagreements"] == 2
    assert result["held_out"]["counts"]["VB"]["units_retained"] == 14
    assert result["held_out"]["counts"]["FC"]["units_retained"] == 0
    assert result["mice_in_both_splits"] == 0
    for scope, selected in (("full", sessions), ("held_out", sessions[:-1])):
        # Independent NumPy reference, excluding the same row in both encoders.
        rows = [r for s in selected for r in s["rows"]]
        use = np.arange(len(rows)) != 2
        vc = np.array([row["dataset_id"] == mix.VC for row in rows])[use]
        mouse = np.array([row["subject_uid"] for row in rows])[use]
        expected = {}
        for m in ("joint", "ot"):
            x = np.concatenate([s["means"][m]["full"] for s in selected])[use]
            x = x.astype(np.float16).astype(np.float64)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            d = 1 - x @ x.T
            d[mouse[:, None] == mouse] = np.inf
            ids = np.argsort(d, axis=1)[:, :10]
            cross = vc[:, None] != vc[ids]
            expected[m] = 50 * (cross[vc].mean() + cross[~vc].mean())
            stats = result[scope]["metrics"][m]["full"]
            assert stats["balanced_cross_pct"] == pytest.approx(expected[m])
            assert stats["vb_to_vc_pct"] == pytest.approx(100 * cross[~vc].mean())
        assert result[scope]["delta_pp"]["full"] == pytest.approx(expected["ot"] - expected["joint"])
    with pytest.raises(ValueError, match="duplicate"):
        mix.evaluate_mixing(sessions + sessions[:1], device="cpu")
