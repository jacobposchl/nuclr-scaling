# Ported from the lab ZEN implementation; see docs/ZEN_DECODING.md.
import torch
from torch_brain.data import Interval
from torch_brain.datasets import DatasetIndex


class TrialSampler(torch.utils.data.Sampler):
    r"""Randomly samples a single trial interval from the given intervals.

    Must use :meth:`set_epoch` when starting a new epoch. Otherwise you would keep getting
    the same samples.h

    Args:
        sampling_intervals: Sampling intervals for each session in the dataset.
        shuffle: Whether to shuffle the indices. (default ``False``).
        seed: Integer seed to use when shuffle is ``True``.
    """

    def __init__(
        self,
        sampling_intervals: dict[str, Interval],
        shuffle: bool = False,
        seed: int = 0,
    ):
        if shuffle:
            assert seed is not None

        self.sampling_intervals = sampling_intervals
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return sum(len(intervals) for intervals in self.sampling_intervals.values())

    def __iter__(self):
        indices = [
            DatasetIndex(rid, start, end)
            for rid, ivl in self.sampling_intervals.items()
            for start, end in zip(ivl.start, ivl.end)  # ty:ignore[unresolved-attribute]
        ]

        if not self.shuffle:
            return iter(indices)
        else:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(indices), generator=generator)
            indices = [indices[idx] for idx in perm]
            return iter(indices)
