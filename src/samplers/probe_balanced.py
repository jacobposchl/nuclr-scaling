"""Nearly equal probe quotas with fresh continuous temporal draws each epoch."""

import math

import numpy as np
import torch
from torch_brain.datasets import DatasetIndex


class ProbeBalancedWindowSampler(torch.utils.data.Sampler):
    def __init__(self, *, sampling_intervals, window_length, samples_per_epoch, seed):
        if type(samples_per_epoch) is not int or samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be a positive integer")
        if not math.isfinite(window_length) or window_length <= 0:
            raise ValueError("window_length must be positive and finite")
        if not sampling_intervals:
            raise ValueError("No eligible probes")
        self.window_length = window_length
        self.samples_per_epoch = samples_per_epoch
        self.seed, self.epoch = seed, 0
        self.domains = {}
        for probe, intervals in sorted(sampling_intervals.items()):
            start, end = np.asarray(intervals.start), np.asarray(intervals.end)
            if (len(start) != len(end) or not np.isfinite(start).all()
                    or not np.isfinite(end).all() or np.any(end <= start)
                    or np.any(start[1:] < end[:-1])):
                raise ValueError(f"Invalid intervals for {probe}")
            fits = end - start >= window_length
            if not fits.any():
                raise ValueError(f"Probe {probe} has no complete window")
            self.domains[probe] = (start[fits], end[fits] - window_length)

    def __len__(self):
        return self.samples_per_epoch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        probes = list(self.domains)
        quota, remainder = divmod(self.samples_per_epoch, len(probes))
        # Each probe gets floor(N/P) or ceil(N/P) samples. Randomly rotate the
        # remainder, then shuffle globally; duration never affects probe quotas.
        choices = np.concatenate((np.tile(np.arange(len(probes)), quota),
                                  rng.permutation(len(probes))[:remainder]))
        rng.shuffle(choices)
        for choice in choices:
            probe = probes[choice]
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
            yield DatasetIndex(probe, float(start), float(start + self.window_length))
