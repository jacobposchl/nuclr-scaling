"""Balance complete, already-augmented pairs within a rank's optimizer update."""

from functools import partial
from itertools import chain
import os
import tempfile

import numpy as np
from torch.utils.data import BatchSampler, DataLoader, get_worker_info


def _initialize_worker(worker_id):
    # Tensor sharing uses AF_UNIX sockets with a 108-byte path limit on Linux.
    if len(os.fsencode(tempfile.gettempdir())) > 68:
        tempfile.tempdir = "/tmp"
    # A fork copies the wrapper's independent second-view generator verbatim.
    worker = get_worker_info()
    worker.dataset._rng = np.random.default_rng(worker.seed)


def balanced_groups(sizes, micro):
    """Place the heaviest remaining pair in the lightest non-full group."""
    capacities = [min(micro, len(sizes) - i) for i in range(0, len(sizes), micro)]
    groups = [[] for _ in capacities]
    loads = [0] * len(groups)
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        available = (j for j, group in enumerate(groups) if len(group) < capacities[j])
        j = min(available, key=loads.__getitem__)
        groups[j].append(i)
        loads[j] += sizes[i]
    return [sorted(group) for group in groups]


def collate_update(pairs, *, micro, collate):
    # Preserve empty slots too. Every DDP rank must enter the same number of passes.
    sizes = [sum(view["unit_seqlen"] for view in pair) if pair is not None else 0
             for pair in pairs]
    return [collate([pairs[i] for i in group], two_view=True)
            for group in balanced_groups(sizes, micro)]


class _UpdateSampler(BatchSampler):
    def __iter__(self):
        for batches in super().__iter__():
            yield list(chain.from_iterable(batches))


class NuCLRTrainLoader:
    """Fetch one update on CPU, then stream one balanced micro-batch at a time."""

    def __init__(self, dataset, sampler, micro, accumulation_steps, cfg, *, drop_last):
        self.sampler = sampler
        self.drop_last = drop_last
        # Apply drop_last at micro-batch granularity. Never drop a short update.
        self.batch_sampler = BatchSampler(sampler, micro, drop_last)
        updates = _UpdateSampler(self.batch_sampler, accumulation_steps, drop_last=False)
        workers = cfg.num_workers
        self._loader = DataLoader(
            dataset,
            batch_sampler=updates,
            collate_fn=partial(collate_update, micro=micro, collate=dataset.collate),
            num_workers=workers,
            worker_init_fn=_initialize_worker,
            pin_memory=cfg.pin_memory,
            prefetch_factor=1 if workers else None,
            persistent_workers=bool(workers and cfg.persistent_workers),
            multiprocessing_context="fork" if workers else None,
        )

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        return chain.from_iterable(iter(self._loader))

    def worker_pids(self):
        """Expose active persistent workers for CPU profiling."""
        iterator = self._loader._iterator
        return [worker.pid for worker in iterator._workers] if iterator is not None else []

    def shutdown_workers(self):
        iterator = self._loader._iterator
        if iterator is not None:
            iterator._shutdown_workers()
