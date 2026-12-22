"""Prefetch one ZEN training iterator and cache only fixed evaluation batches."""
import hashlib
import math

import numpy as np
import torch
from torch.utils.data import DataLoader


def fingerprint(batch):
    """Digest every input, target, shape, dtype and ordered trial identifier."""
    sha = hashlib.sha256()
    size = 0

    def visit(x):
        nonlocal size
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous().numpy()
        if isinstance(x, np.ndarray) and not x.dtype.hasobject:
            sha.update(str((x.shape, x.dtype.str)).encode())
            sha.update(memoryview(np.ascontiguousarray(x)).cast("B"))
            size += x.nbytes
        elif isinstance(x, dict):
            sha.update(b"{")
            for k in sorted(x):
                visit(k)
                visit(x[k])
            sha.update(b"}")
        elif isinstance(x, (tuple, list, np.ndarray)):
            sha.update(b"[")
            for v in x:
                visit(v)
            sha.update(b"]")
        else:
            sha.update(repr(x).encode() + b"\0")

    visit(batch)
    return sha.hexdigest(), size


def private_copy(x):
    # Release worker-owned shared memory and file descriptors as we go.
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: private_copy(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(private_copy(v) for v in x)
    if isinstance(x, list):
        return [private_copy(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.copy()
    return x


def evaluation_loader(original, workers):
    if (original.sampler.sampler.shuffle or original.drop_last or original.pin_memory
            or original.batch_size != 128):
        raise ValueError("Unexpected VB evaluation sampler")
    # Queue the entire fixed split once. There are 36 and 13 batches.
    return DataLoader(original.dataset, batch_size=original.batch_size, sampler=original.sampler,
                      collate_fn=original.collate_fn, num_workers=workers,
                      multiprocessing_context=original.multiprocessing_context,
                      persistent_workers=True, prefetch_factor=math.ceil(len(original)/workers))


class CachedEvaluation:
    """Keep a private CPU copy per batch. Predictions and EMA dropout run afresh."""
    def __init__(self, original, workers):
        self.loader = evaluation_loader(original, workers)
        self.dataset = original.dataset
        self.pending = None
        self.cache = []
        self.digests = []

    def __len__(self):
        return len(self.loader)

    def start(self):
        self.pending = iter(self.loader)

    def __iter__(self):
        if self.pending is None:
            if len(self.cache) != len(self):
                raise RuntimeError("Incomplete ZEN evaluation cache")
            yield from self.cache
            return
        stream, self.pending = self.pending, None
        for data in stream:
            batch = private_copy(data)
            self.digests.append(fingerprint(batch)[0])
            self.cache.append(batch)
            yield batch

    def verify_cache(self):
        if len(self.cache) != len(self) or [fingerprint(x)[0] for x in self.cache] != self.digests:
            raise RuntimeError("Incomplete or mutated ZEN evaluation cache")


class PrefetchedTraining:
    """Do not call iter(loader) twice. That resets persistent workers and skips data."""
    def __init__(self, loader, val, test):
        self.loader = loader
        self.sampler = loader.sampler
        self.evaluation = (val, test)
        self.pending = None

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        if self.pending is None:
            # Create training workers first to preserve their base seed.
            stream = iter(self.loader)
            for split in self.evaluation:
                split.start()
            return stream
        stream, self.pending = self.pending, None
        return stream

    def prefetch(self, epoch):
        if self.pending is not None:
            raise RuntimeError("Unconsumed ZEN training iterator")
        self.sampler.set_epoch(epoch)
        try:
            self.pending = iter(self.loader)
        finally:
            self.sampler.set_epoch(epoch - 1)
