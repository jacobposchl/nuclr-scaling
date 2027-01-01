"""Synthetic checks for the frozen teacher, independent of the Allen files."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import prepare_joint_ot as prep
from src.datasets.joint_ot_teacher import (
    VB, VC, EPSILON, RHO, assemble, plans, session_rows, shared_grid, training_sessions,
)


def test_sources():
    for source, pin in ((prep.SPLIT, prep.SPLIT_SHA), (prep.REGISTRY, prep.REGISTRY_SHA)):
        assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == pin
    assert "816200189" in json.loads(prep.REGISTRY.read_text())["datasets"][VC]["session_paths"]
    manifest = json.loads(prep.SPLIT.read_text())
    selected = training_sessions(manifest)
    assert len(selected[VB]) == 88 and len(selected[VC]) == 42
    manifest["partitions"]["eval"].append({"dataset_id": VC, "sessions": ["816200189"]})
    with pytest.raises(ValueError, match="Overlapping"):
        training_sessions(manifest)


def test_full_grid():
    annotations = [(0, 390, "spontaneous"), (10, 100, "gabor"), (390, 445, "flash")]
    grid = [(i, i + 20) for i in range(0, 430, 10)]
    bounds, blocks = shared_grid([(0, 445)], annotations, grid)
    assert bounds[0] == (10, 30) and (90, 110) not in bounds and (380, 400) not in bounds
    assert np.bincount(blocks).tolist() == [8, 28, 4]
    with pytest.raises(ValueError, match="missing"):
        shared_grid([(0, 445)], annotations, grid[:30])


def cohort(seed):
    def shard(names):
        rows = [dict(probe_uid=p, unit_uid=f"{p}-{j}") for j, p in enumerate(names)]
        means = np.random.default_rng(seed).normal(size=(3, len(names), 8)).astype(np.float16)
        means[:, 0] = 1
        return session_rows(rows, [(1, 21), (11, 31), (41, 61), (71, 91)],
                            np.array([0, 0, 1, 2]), means)
    return assemble([shard("cbabcc"), shard("dded")])


def test_probe_order_and_masks():
    side, keep = cohort(1)
    assert side["probes"].tolist() == ["b", "c", "d"]
    assert side["offsets"].tolist() == [0, 2, 5, 8]
    assert side["units"].tolist() == ["b-1", "b-3", "c-0", "c-4", "c-5", "d-0", "d-1", "d-3"]
    assert keep.tolist() == [True, True, False, True, True, False, True, True]
    assert np.isnan(side["windows"][2, :, 1]).all()
    assert np.all(side["windows"][0, :, 1] == 11)


def test_extraction_averages_across_batches_without_probe_reordering(monkeypatch):
    rows = [dict(unit_uid=f"u{i}", probe_uid=p) for i, p in enumerate("baab")]
    bounds = [(i, i+20) for i in range(6)]
    labels = np.array([0, 0, 1, 1, 1, 2])
    values = np.random.default_rng(14).normal(size=(6, 4, 256)).astype(np.float32)

    def batches(pool, tasks, prefetch):
        assert tasks == [(VB, "session", 0, bounds)]
        for start in (0, 3):
            yield start, {}, np.ones((3, 4))

    results = iter((values[:3], values[3:]))
    monkeypatch.setitem(sys.modules, "src.artifacts.multi_extract", SimpleNamespace(bounded_batches=batches))
    monkeypatch.setitem(sys.modules, "src.artifacts.inference",
                        SimpleNamespace(forward_windows=lambda *args: next(results)))
    shard = prep.extract(None, None, 2, VB, "session", rows, bounds, labels)
    expected = np.stack([values[labels == i].mean(0, dtype=np.float64) for i in range(3)])
    np.testing.assert_array_equal(shard["means"], expected.astype(np.float16))
    assert shard["unit"].tolist() == ["u0", "u1", "u2", "u3"]


def reference(left, right):
    # Dense, direct FP64 solution, including the uniform reference measures.
    n, m = len(left), len(right)
    kernel = np.exp((left @ right.T / 2 - 1) / EPSILON)
    v = np.ones(m)
    for _ in range(500):
        u = (m / (kernel @ v)) ** (RHO / (RHO + EPSILON))
        v = (n / (kernel.T @ u)) ** (RHO / (RHO + EPSILON))
    return kernel * u[:, None] * v / (n * m)


def test_three_couplings_and_conditional_recovery():
    vb, a = cohort(1)
    vc, b = cohort(2)
    b[0:2] = False  # An empty probe must have zero probability, preserving indices.
    with torch.inference_mode():
        result, diag = plans(vb, vc, a, b, "cpu", tile=3)
    assert list(diag) == list(prep.BLOCKS)
    assert result["pair_mass"].shape == (3, 3, 3)
    assert np.all(result["pair_mass"][:, :, 0] == 0.)
    assert np.isneginf(result["vb_log_scale"][:, ~a]).all()
    assert np.isneginf(result["vc_log_scale"][:, ~b]).all()
    for i, name in enumerate(prep.BLOCKS):
        def inputs(s):
            return np.concatenate([x for j, x in enumerate(s["z"]) if i != j], axis=1).astype("d")
        x, y = inputs(vb), inputs(vc)
        raw = reference(x[a], y[b])
        np.testing.assert_allclose(raw.sum(), diag[name]["raw_mass"], rtol=5e-6)
        target = np.zeros((len(x), len(y)))
        target[np.ix_(a, b)] = raw / raw.sum()
        logits = ((x @ y.T / 2 - 1) / EPSILON + result["vb_log_scale"][i, :, None]
                  + result["vc_log_scale"][i, None, :])
        recovered = np.zeros_like(target)
        for (j, k), mass in np.ndenumerate(result["pair_mass"][i]):
            if mass == 0:
                continue
            sl = np.s_[slice(*vb["offsets"][j:j+2]), slice(*vc["offsets"][k:k+2])]
            weights = np.exp(logits[sl] - logits[sl].max())
            recovered[sl] = mass * weights / weights.sum()
        np.testing.assert_allclose(recovered, target, atol=1e-8, rtol=2e-5)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "teacher.npz"
        prep.save_npz(path, dict(**result, vb_units=vb["units"], blocks=np.asarray(prep.BLOCKS)))
        with pytest.raises(FileExistsError):
            prep.save_npz(path, result)

