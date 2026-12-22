"""Valid starts for stimulus-matched Allen positives on a single insertion."""

from bisect import bisect_right
from collections import defaultdict
import math

import numpy as np


VB = "allen_visual_behavior"
VC = "allen_visual_coding"
GAP = "unlabeled"
POST = "post_gabor_spontaneous"


def annotations(registry, dataset, session):
    """Read VB blocks or VC epochs using the same verified sidecars as the registry."""
    import h5py

    with h5py.File(registry.path(dataset, session), "r") as f:
        if dataset == VB:
            return [(float(a), float(b), name)
                    for name, group in f["intervals/blocks"].items()
                    if name not in ("domain", "optotagging") and "start" in group and "end" in group
                    for a, b in zip(group["start"][:], group["end"][:], strict=True)]
        if dataset != VC:
            raise ValueError(f"Unsupported stimulus dataset: {dataset}")
        epochs = registry.stimulus_epochs(f, registry.spec(dataset), session)
        names = [name.decode() if isinstance(name, bytes) else str(name) for name in epochs["type"][:]]
        return [(float(a), float(b), k) for a, b, k in
                zip(epochs["start"][:], epochs["end"][:], names, strict=True)
                if k not in ("optotagging", "domain")]


def timeline(valid, raw):
    """Clip annotations to valid time, preserving gaps and separate presentations."""
    labels = {"gabor": "gabors", "flash": "flashes"}
    raw = [(a, b, labels.get(k, k)) for a, b, k in raw]
    if any(not (math.isfinite(a) and math.isfinite(b) and a < b and k.strip())
           for a, b, k in raw):
        raise ValueError("Invalid stimulus epoch")
    # The two Allen protocols have a distinct post-Gabor gray-screen period.
    gabor_end, = [b for a, b, k in raw if k == "gabors"]
    flash_start, = [a for a, b, k in raw if k == "flashes"]
    if not 280 < flash_start - gabor_end < 300:
        raise ValueError("Unexpected post-Gabor interval in Allen recording")
    result = []
    for lo, hi in valid:
        cuts = sorted({lo, hi} | {t for a, b, _ in raw for t in (a, b) if lo < t < hi})
        for a, b in zip(cuts, cuts[1:]):
            active = [(k, j) for j, (l, h, k) in enumerate(raw) if l < b and h > a]
            # VB's nominal spontaneous interval also covers Gabors.
            named = [(k, j) for k, j in active if k != "spontaneous"]
            if len(named) > 1:
                raise ValueError(f"Overlapping named stimuli: {named}")
            k, j = (named or active or [(GAP, -1)])[0]
            if k == "spontaneous" and a >= gabor_end and b <= flash_start:
                k = POST
            if result and result[-1][1:] == (a, k, j) and a != lo:
                result[-1] = (result[-1][0], b, k, j)
            else:
                result.append((a, b, k, j))
    return [(a, b, k) for a, b, k, _ in result]


class StimulusDomain:
    """Draw uniformly over legal start times, including repeats of the same label."""

    def __init__(self, epochs, duration):
        self.duration = duration
        spans = [(a, b, k) for a, b, k in epochs if k != GAP and b - a >= duration]
        if not spans:
            raise ValueError("No complete labeled stimulus window")
        self.starts, self.ends, self.labels = zip(*spans)
        self.bounds = (np.asarray(self.starts, dtype=float), np.asarray(self.ends) - duration)
        groups = defaultdict(list)
        for a, b, k in spans:
            groups[k].append((a, b - duration))
        self.partners = {}
        for k, intervals in groups.items():
            lower, upper = np.asarray(intervals, dtype=float).T
            self.partners[k] = (lower, upper, np.cumsum(upper - lower))

    def label(self, start, end):
        i = bisect_right(self.starts, start) - 1
        if (i < 0 or end > self.ends[i] + 1e-9
                or not math.isclose(end - start, self.duration, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("Anchor is not a full window within a single labeled stimulus")
        return self.labels[i]

    def partner(self, start, end, rng):
        lower, upper, cumulative = self.partners[self.label(start, end)]
        if not cumulative[-1]:
            return float(lower[rng.integers(len(lower))])
        draw = rng.uniform(0., cumulative[-1])
        i = min(bisect_right(cumulative, draw), len(lower) - 1)
        offset = draw - (cumulative[i - 1] if i else 0.)
        return float(min(lower[i] + offset, upper[i]))


def stimulus_domains(dataset, selected, duration):
    """Cache one timeline per session. Never fall back to time-only Allen draws."""
    selected = set(selected)
    if not selected or selected - {VB, VC}:
        raise ValueError(f"Invalid stimulus dataset selection: {selected}")
    domains = {}
    for rid, (source, session, desc) in dataset._recordings.items():
        if source in selected:
            try:
                raw = annotations(dataset.registry, source, session)
                domains[rid] = StimulusDomain(timeline(desc["intervals"], raw), duration)
            except (KeyError, ValueError, OSError) as error:
                raise ValueError(f"Invalid stimulus metadata for {rid}: {error}") from error
    result = {p: domains[rid] for p, rid in dataset.probe_sources.items() if rid in domains}
    if {p.split("/")[0] for p in result} != selected:
        raise ValueError("Missing eligible probes for a requested stimulus dataset")
    return result
