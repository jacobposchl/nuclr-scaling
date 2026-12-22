"""Capacity-proportional probe sampling, stratified per optimizer batch."""

from collections import Counter
import math

import numpy as np
import torch
from torch_brain.datasets import DatasetIndex


class ProbeWindowSampler(torch.utils.data.Sampler):
    """One epoch draws floor(duration / window) pairs per eligible probe interval.

    Capacity defines exposure, not a fixed grid of training examples: temporal
    starts are drawn afresh from the valid continuous domain. Dataset quotas are
    apportioned across effective batches using their cumulative deficits.
    """

    def __init__(self, *, sampling_intervals, window_length, batch_size, seed, stimulus_domains=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not math.isfinite(window_length) or window_length <= 0:
            raise ValueError("window_length must be positive and finite")
        if not sampling_intervals:
            raise ValueError("No eligible probes")
        self.window_length, self.batch_size = window_length, batch_size
        self.seed, self.epoch = seed, 0
        self.domains, self.probe_capacities = {}, {}
        for probe, intervals in sorted(sampling_intervals.items()):
            start, end = np.asarray(intervals.start), np.asarray(intervals.end)
            if (start.ndim != 1 or end.ndim != 1 or len(start) != len(end)
                    or not np.isfinite(start).all() or not np.isfinite(end).all()
                    or np.any(end <= start) or np.any(start[1:] < end[:-1])):
                raise ValueError(f"Invalid intervals for {probe}")
            fits = end - start >= window_length
            if not fits.any():
                raise ValueError(f"Probe {probe} has no complete window")
            # Restrict starts only. Keep the baseline exposure and batch quotas
            # even when some time is unlabeled or straddles a stimulus change.
            if stimulus_domains and probe in stimulus_domains:
                domain = stimulus_domains[probe]
                if domain.duration != window_length:
                    raise ValueError(f"Stimulus duration mismatch for {probe}")
                self.domains[probe] = domain.bounds
            else:
                self.domains[probe] = (start[fits], end[fits] - window_length)
            self.probe_capacities[probe] = int(np.floor((end - start) / window_length).sum())
        capacities = Counter()
        for probe, capacity in self.probe_capacities.items():
            capacities[probe.split("/")[0]] += capacity
        self.dataset_capacities = dict(sorted(capacities.items()))
        self.samples_per_epoch = sum(capacities.values())
        self.dataset_shares = {d: n / self.samples_per_epoch for d, n in self.dataset_capacities.items()}

    def __len__(self):
        return self.samples_per_epoch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        datasets = list(self.dataset_capacities)
        counts = np.array(list(self.dataset_capacities.values()), dtype=np.int64)
        shares = counts / len(self)
        used = np.zeros(len(datasets), dtype=np.int64)
        pools = []
        for dataset in datasets:
            probes = [p for p in self.domains if p.split("/")[0] == dataset]
            pool = np.repeat(np.arange(len(probes)), [self.probe_capacities[p] for p in probes])
            rng.shuffle(pool)
            pools.append((probes, pool))
        for offset in range(0, len(self), self.batch_size):
            size = min(self.batch_size, len(self) - offset)
            quota = np.minimum(np.floor(size * shares).astype(np.int64), counts - used)
            upper = np.ceil(size * shares).astype(np.int64)
            # Rotate rounding remainders by cumulative underrepresentation;
            # tie order changes with the epoch seed. A dataset can receive only
            # one rounding remainder in a batch, even when its cumulative
            # deficit is largest twice. Never exceed batch or epoch quotas.
            tie_order = rng.permutation(len(datasets))
            target = (offset + size) * shares
            for _ in range(size - int(quota.sum())):
                eligible = (used + quota < counts) & (quota < upper)
                if not eligible.any():
                    raise RuntimeError("Dataset quotas cannot satisfy the requested batch proportions")
                deficit = np.where(eligible, target - used - quota, -np.inf)
                chosen = tie_order[np.argmax(deficit[tie_order])]
                quota[chosen] += 1
            batch = []
            for i, n in enumerate(quota):
                probes, pool = pools[i]
                batch.extend(probes[j] for j in pool[used[i]:used[i] + n])
            used += quota
            rng.shuffle(batch)
            for probe in batch:
                lower, upper = self.domains[probe]
                widths = upper - lower
                if widths.sum() == 0:
                    start = lower[rng.integers(len(lower))]
                else:
                    draw = rng.uniform(0., widths.sum())
                    cumulative = widths.cumsum()
                    interval = min(np.searchsorted(cumulative, draw, side="right"), len(lower) - 1)
                    previous = cumulative[interval - 1] if interval else 0.
                    start = min(lower[interval] + draw - previous, upper[interval])
                yield DatasetIndex(str(probe), float(start), float(start + self.window_length))
