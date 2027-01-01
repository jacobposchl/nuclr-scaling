"""Sample the frozen training-only transport without materializing a dense plan."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np


BLOCKS = ("gabors", "matched_spontaneous", "flashes")
TEACHER_ID = "88e7a9c82a48fdb929016689fae233722e454a43c964e7d0ae683b017ee73625"
META = {"registry_sha256": "registries/parcc_allen_ibl_probe_qc.json",
        "split_sha256": "splits/allen_ibl_inductive_pretrain_probe_qc.json"}


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid frozen OT input: {label}")


class _Side:
    def __init__(self, data, key, dataset, source):
        self.probes = data[key + "_probes"].astype(str)
        self.units = data[key + "_units"].astype(str)
        self.offsets = data[key + "_offsets"]
        self.starts = data[key + "_windows"]
        self.z = data[key + "_z"]
        self.scale = data[key + "_log_scale"]
        n, p = len(self.units), len(self.probes)
        _check(n > 0 and self.units.shape == (n,) and len(set(self.units)) == n, key + " units")
        _check(self.offsets.shape == (p+1,) and self.offsets.dtype.kind in "iu"
               and self.offsets[0] == 0 and self.offsets[-1] == n
               and np.all(np.diff(self.offsets.astype(np.int64)) >= 2), key + " offsets")
        _check(self.z.shape == (3, n, 256) and np.isfinite(self.z).all()
               and self.scale.shape == (3, n)
               and (np.isfinite(self.scale) | np.isneginf(self.scale)).all(), key + " factors")
        _check(self.starts.ndim == 3 and self.starts.shape[:2] == (3, p)
               and not np.isinf(self.starts).any() and np.isfinite(self.starts).any(axis=2).all(),
               key + " stimulus windows")
        expected = defaultdict(list)
        for ds, _, desc in dataset._recordings.values():
            if ds == source:
                for row in desc["rows"]:
                    if row["probe_uid"] in dataset.probe_sources:
                        expected[row["probe_uid"]].append(row["unit_uid"])
        _check(p > 0 and len(expected) == p and set(expected) == set(self.probes), key + " probe set")
        for i, probe in enumerate(self.probes):
            _check(expected[probe] == self.units[self.span(i)].tolist(), key + " unit order")

    def span(self, i):
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    def draw(self, dataset, block, i, rng):
        options = self.starts[block, i]
        start = float(rng.choice(options[np.isfinite(options)]))
        probe = str(self.probes[i])
        window = dataset.get_raw_window(SimpleNamespace(recording_id=probe, start=start, end=start+20.))
        _check(np.array_equal(window.units.id, self.units[self.span(i)])
               and np.all(window.units.probe_id == probe), "raw window alignment")
        return window


def conditional(left, right, block, i, j, epsilon):
    """P(unit pair | probe pair) using only the two other blocks. Uniform terms cancel."""
    a, b = left.span(i), right.span(j)
    k, l = (block+1) % 3, (block+2) % 3
    score = left.z[k, a] @ right.z[k, b].T + left.z[l, a] @ right.z[l, b].T
    log_mass = (score.astype(np.float64) - 2) / (2 * epsilon)
    log_mass += left.scale[block, a, None]
    log_mass += right.scale[block, None, b]
    peak = log_mass.max()
    _check(np.isfinite(peak), "no eligible matches for sampled probes")
    mass = np.exp(log_mass - peak)
    return (mass / mass.sum()).astype(np.float32)


class OTWindowPairs:
    """Every fourth optimizer update, rotate stimulus and draw one pair of insertions."""
    blocks = BLOCKS

    def __init__(self, dataset, teacher_path, seed):
        self.dataset, self.seed = dataset, int(seed)
        with np.load(teacher_path, allow_pickle=False) as data:
            _check(tuple(data["blocks"]) == BLOCKS and data["checkpoint_id"].item() == TEACHER_ID,
                   "teacher identity or block order")
            for k, relative in META.items():
                path = Path(__file__).resolve().parents[2] / "configs" / relative
                digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                _check(data[k].item() == digest, k)
            self.epsilon = float(data["epsilon"].item())
            _check(np.isclose(self.epsilon, .02) and np.isclose(data["rho"].item(), .3),
                   "transport regularization")
            self.vb = _Side(data, "vb", dataset, "allen_visual_behavior")
            self.vc = _Side(data, "vc", dataset, "allen_visual_coding")
            mass = data["pair_mass"].astype(np.float64)
        shape = (3, len(self.vb.probes), len(self.vc.probes))
        _check(mass.shape == shape and np.isfinite(mass).all() and (mass >= 0).all()
               and np.allclose(mass.sum(axis=(1, 2)), 1, atol=1e-5), "probe pair mass")
        self.cdf = mass.reshape(3, -1).cumsum(axis=1)
        self.cdf /= self.cdf[:, -1:]

    def sample(self, pair_index):
        # Index-based draws survive epoch boundaries and never perturb the base sampler.
        rng = np.random.default_rng([self.seed, 0x4F54, int(pair_index)])
        block = int(pair_index) % 3
        k = int(self.cdf[block].searchsorted(rng.random(), side="right"))
        i, j = divmod(k, len(self.vc.probes))
        targets = conditional(self.vb, self.vc, block, i, j, self.epsilon)
        return (self.vb.draw(self.dataset, block, i, rng),
                self.vc.draw(self.dataset, block, j, rng), targets)
