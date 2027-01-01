"""Exercise the frozen teacher's NPZ contract through the student sampler."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import prepare_joint_ot as teacher
from src.datasets.joint_ot_pairs import OTWindowPairs, conditional


class Dataset:
    """Synthetic probe rows in raw recording order, including a singleton."""
    def __init__(self):
        self._recordings = {}
        self.probe_sources = {}
        self.corrupt = None

    def add(self, source, probes, rng):
        rid = source + "/1"
        rows = [dict(unit_uid=f"{rid}/unit{i}", probe_uid=f"{rid}/{p}")
                for i, p in enumerate(probes)]
        self._recordings[rid] = source, "1", {"rows": rows}
        self.probe_sources.update({r["probe_uid"]: rid for r in rows[:-1]})
        means = rng.normal(size=(3, len(rows), 256)).astype(np.float16)
        means[:, 0] = 1  # Retained in raw window, zero transport weight.
        means[:, -3:-1] = 1  # No mass on this entire probe.
        bounds = [(start, start + 20) for start in (10, 20, 140, 450, 460)]
        labels = np.array([0, 0, 1, 2, 2])
        return teacher.assemble([teacher.session_rows(rows, bounds, labels, means)])

    def get_raw_window(self, index):
        probe = index.recording_id
        rows = self._recordings[self.probe_sources[probe]][2]["rows"]
        ids = np.asarray([r["unit_uid"] for r in rows if r["probe_uid"] == probe])
        units = SimpleNamespace(id=ids, probe_id=np.asarray([probe] * len(ids)))
        if self.corrupt == "id":
            units.id = ids[::-1]
        if self.corrupt == "probe":
            units.probe_id[0] = "wrong"
        return SimpleNamespace(units=units, index=index)


@pytest.fixture(scope="module")
def bundle():
    dataset = Dataset()
    rng = np.random.default_rng(131)
    vb, keep_vb = dataset.add(teacher.VB, "bbbbaaccx", rng)
    vc, keep_vc = dataset.add(teacher.VC, "bbbaaaaddccx", rng)
    coupled, _ = teacher.plans(vb, vc, keep_vb, keep_vc, "cpu", tile=2)
    arrays = dict(blocks=np.asarray(teacher.BLOCKS), checkpoint_id=teacher.CHECKPOINT,
                  registry_sha256=teacher.REGISTRY_SHA, split_sha256=teacher.SPLIT_SHA,
                  epsilon=teacher.EPSILON, rho=teacher.RHO, **coupled)
    for name, side in (("vb", vb), ("vc", vc)):
        arrays.update({name + "_" + k: v for k, v in side.items()})
    return dataset, arrays


def sampler(bundle, **replace):
    dataset, data = bundle
    stream = BytesIO()
    np.savez(stream, **{**data, **replace})
    stream.seek(0)
    return OTWindowPairs(dataset, stream, seed=42)


def test_conditionals_reconstruct_global_teacher_mass(bundle):
    pairs = sampler(bundle)
    x, y = pairs.vb, pairs.vc
    for held, masses in enumerate(bundle[1]["pair_mass"]):
        # Compare every conditional, weighted by its probe-pair probability,
        # with an independently normalized dense FP64 score over all units.
        similarity = sum(x.z[k].astype(float) @ y.z[k].astype(float).T
                         for k in range(3) if k != held) / 2
        score = ((similarity - 1) / teacher.EPSILON
                 + x.scale[held, :, None] + y.scale[held, None, :])
        expected = np.exp(score - score.max())
        expected /= expected.sum()
        actual = np.zeros_like(expected)
        for (i, j), p in np.ndenumerate(masses):
            if p == 0:
                with pytest.raises(ValueError, match="no eligible"):
                    conditional(x, y, held, i, j, pairs.epsilon)
                continue
            target = conditional(x, y, held, i, j, pairs.epsilon)
            np.testing.assert_allclose(target.sum(), 1., atol=1e-6)
            actual[x.span(i), y.span(j)] = p * target
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)
        np.testing.assert_allclose(np.diff(np.r_[0., pairs.cdf[held]]), masses.ravel(), atol=1e-14)


def test_rotation_probe_draw_and_restart(bundle):
    pairs = sampler(bundle)
    restarted = sampler(bundle)
    allowed = ({10., 20.}, {140.}, {450., 460.})
    for pair_index in (0, 1, 2, 3, 14, 77, 914, 15002):
        held = pair_index % 3
        left, right, target = pairs.sample(pair_index)
        again = restarted.sample(pair_index)
        np.testing.assert_array_equal(again[2], target)
        for side, raw, replay in ((pairs.vb, left, again[0]), (pairs.vc, right, again[1])):
            assert raw.index == replay.index
            assert raw.index.start in allowed[held]
            assert raw.index.end == raw.index.start + 20
            assert raw.index.recording_id in side.probes
        i, j = [np.flatnonzero(side.probes == win.index.recording_id).item()
                for side, win in ((pairs.vb, left), (pairs.vc, right))]
        assert bundle[1]["pair_mass"][held, i, j] > 0
        assert target.shape == (len(left.units.id), len(right.units.id))
        np.testing.assert_array_equal(target, conditional(pairs.vb, pairs.vc, held, i, j, pairs.epsilon))


@pytest.mark.parametrize("key,reason", [
    ("vb_units", "unit order"), ("vc_probes", "probe set"), ("vc_offsets", "offsets"),
    ("checkpoint_id", "teacher identity"), ("blocks", "block order"),
    ("registry_sha256", "registry_sha256"), ("split_sha256", "split_sha256"),
    ("pair_mass", "probe pair mass"), ("vb_windows", "stimulus windows"),
])
def test_reject_wrong_teacher(bundle, key, reason):
    value = np.array(bundle[1][key], copy=True)
    if key in ("vb_units", "blocks"):
        value[[0, 1]] = value[[1, 0]]
    elif key == "vc_probes":
        value[0] = "unknown"
    elif key == "vc_offsets":
        value[1] = 1
    elif key == "pair_mass":
        value[0] = 0.
    elif key == "vb_windows":
        value[1, 0, :] = np.nan
    else:
        value = "incorrect"
    with pytest.raises(ValueError, match=reason):
        sampler(bundle, **{key: value})


@pytest.mark.parametrize("what", ["id", "probe"])
def test_raw_alignment_is_checked_after_sampling(bundle, monkeypatch, what):
    pairs = sampler(bundle)
    monkeypatch.setattr(pairs.dataset, "corrupt", what)
    with pytest.raises(ValueError, match="raw window alignment"):
        pairs.sample(7)
