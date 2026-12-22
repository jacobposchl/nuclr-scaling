"""Three-epoch or full-fit loader study for the frozen ZEN VB reward benchmark.

Use the original trainer and schedule. Audit the collated CPU inputs in
workers and time iterator creation separately from the first and later reads.
The optional evaluation cache is RAM-only. Never reuse training examples.
"""
import hashlib
import json
import math
import os
import statistics
from itertools import islice
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

SPLITS = ("train", "val", "test")
COUNTS = dict(train=156, val=36, test=13)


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


def _private(x):
    # Release worker-owned shared memory and file descriptors as we go.
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _private(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_private(v) for v in x)
    if isinstance(x, list):
        return [_private(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.copy()
    return x


class _AuditCollate:
    def __init__(self, collate):
        self.collate = collate

    def __call__(self, data):
        start = perf_counter()
        batch = self.collate(data)
        audit = perf_counter()
        digest, size = fingerprint(batch)
        end = perf_counter()
        return batch, dict(pid=os.getpid(), digest=digest, size=size,
                           collate=audit-start, audit=end-audit, ready=end)


def _eval_loader(original, workers):
    if (original.sampler.sampler.shuffle or original.drop_last or original.pin_memory
            or original.batch_size != 128):
        raise ValueError("Unexpected VB evaluation sampler")
    # Queue the entire fixed split once. There are 36 and 13 batches.
    return DataLoader(original.dataset, batch_size=original.batch_size, sampler=original.sampler,
                      collate_fn=original.collate_fn, num_workers=workers,
                      multiprocessing_context=original.multiprocessing_context,
                      persistent_workers=True, prefetch_factor=math.ceil(len(original)/workers))


def _rng():
    return [hashlib.sha256(state.numpy()).hexdigest()
            for state in (torch.get_rng_state(), torch.cuda.get_rng_state())]


def measure_loaders(trainer, out, mode):
    reuse = mode == "prefetch"
    full = trainer.cfg.stop_after_epochs is None
    limit = trainer.cfg.num_epochs if full else trainer.cfg.stop_after_epochs
    if not (trainer.cfg.zen_reference_behavior and trainer.cfg.task == "reward"
            and (limit == 3 or (full and reuse and limit == 30)) and trainer.cfg.disable_pbar):
        raise RuntimeError("Unexpected loader benchmark configuration")
    loaders = {s: getattr(trainer, s + "_loader") for s in SPLITS}
    for s, loader in loaders.items():
        if not (loader.num_workers == 25 and loader.persistent_workers and len(loader) == COUNTS[s]):
            raise ValueError(f"Unexpected {s} loader")
        loader.collate_fn = _AuditCollate(loader.collate_fn)
    if reuse:
        # Training keeps its exact worker count and NumPy unit-dropout streams.
        for s, n in (("val", 3), ("test", 2)):
            loaders[s] = _eval_loader(loaders[s], n)
            setattr(trainer, s + "_loader", loaders[s])

    events = []
    pending, cache = {}, {"val": [], "test": []}
    report = dict(mode=mode, workers={s: t.num_workers for s, t in loaders.items()},
                  prefetch_factor={s: t.prefetch_factor for s, t in loaders.items()},
                  epochs=[], phases=[], starts=[])
    get_pbar = trainer.logger.get_pbar

    def save():
        (out / "loader.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        (out / "loader_batches.json").write_text(json.dumps(events, allow_nan=False))

    def open_stream(s, next_epoch=False):
        t0 = perf_counter()
        stream = iter(loaders[s])
        elapsed = perf_counter() - t0
        workers = [w.pid for w in stream._workers]
        report["starts"].append(dict(split=s, epoch=trainer.epoch+1+int(next_epoch), seconds=elapsed,
                                     workers=workers, base_seed=stream._base_seed))
        return stream, elapsed, t0

    def batches(loader, prefix="", *a, **kw):
        s = prefix.lower()
        if s not in loaders or loader is not loaders[s]:
            yield from get_pbar(loader, prefix, *a, **kw)
            return
        epoch = trainer.epoch + 1
        cached = reuse and s != "train" and epoch > 1
        prefetch = s in pending
        begin = perf_counter()
        if cached:
            stream, startup, start = iter(cache[s]), 0., begin
        elif prefetch:
            stream, startup, start = pending.pop(s)
        else:
            stream, startup, start = open_stream(s)
        if reuse and epoch == 1 and s == "train":
            # Only after the training iterator gets its original RNG seed.
            # The time to start these two pools is charged to epoch 1.
            for phase in ("val", "test"):
                pending[phase] = open_stream(phase)
        waits, copies, finished = [], [], []
        for i in range(1, COUNTS[s]+1):
            tick = perf_counter()
            batch, meta = next(stream)
            received = perf_counter()
            waits.append(received - tick)
            if prefetch and s != "train":
                batch = _private(batch)
                cache[s].append((batch, meta))
            copies.append(perf_counter() - received if prefetch and s != "train" else 0.)
            if i == 1:
                first = perf_counter() - begin
            finished.append(meta["ready"])
            events.append(dict(epoch=epoch, split=s, i=i, wait=waits[-1], cached=cached,
                               copy=copies[-1], **meta))
            yield batch
        # Finish the evaluation iterator as in the original inference loop.
        if s != "train" and next(stream, None) is not None:
            raise ValueError("Extra evaluation batch")
        info = dict(epoch=epoch, split=s, cached=cached, prefetch=prefetch,
                    batches=len(waits), iterator=startup, first_read=waits[0], first_batch=first,
                    later_reads=sum(waits[1:]), max_later=max(waits[1:]), copies=sum(copies),
                    exposed=first + sum(waits[1:]) + sum(copies[1:]),
                    last_ready_from_start=None if cached else max(finished)-start,
                    ready_before_access=sum(v < begin for v in finished) if prefetch else 0,
                    elapsed=perf_counter()-begin, rng=_rng())
        report["phases"].append(info)
        print("Loader", json.dumps(info), flush=True)

    # Preserve the logger's usual progress-bar and per-step logging behavior.
    # Training uses islice, so explicitly finish the measurement after step 156.
    active = {}

    def stream_with_boundary(loader, prefix="", *a, **kw):
        class Timed:
            def __len__(self):
                return len(loader)

            def __iter__(self):
                iterator = batches(loader, prefix, *a, **kw)
                if prefix.lower() == "train":
                    active["train"] = iterator
                    # tqdm can close its delegated iterable when the trainer
                    # reaches its exact islice limit. Keep our generator live
                    # until train_epoch returns and the phase has been recorded.
                    return islice(iterator, COUNTS["train"])
                return iterator

        return get_pbar(Timed(), prefix, *a, **kw)

    train_epoch = trainer.train_epoch

    def train():
        result = train_epoch()
        if next(active.pop("train"), None) is not None:
            raise ValueError("Extra training batch")
        if reuse and trainer.epoch + 1 < limit:
            # Reset once for the next training epoch. If validation stops
            # the fit, the prefetched batches are discarded without updates.
            t0 = perf_counter()
            loader = loaders["train"]
            loader.sampler.set_epoch(trainer.epoch+1)
            pending["train"] = open_stream("train", next_epoch=True)
            loader.sampler.set_epoch(trainer.epoch)
            charged = perf_counter() - t0
            report["phases"][-1]["next_start"] = charged
            report["phases"][-1]["exposed"] += charged
        return result

    original_save = trainer._save_last_checkpoint

    def checkpoint(*args, **kwargs):
        result = original_save(*args, **kwargs)
        report["epochs"].append(dict(epoch=trainer.epoch+1, train_step=trainer.train_step,
                                     rng=_rng(), peak_gib=torch.cuda.max_memory_allocated()/2**30))
        return result

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with patch.object(trainer.logger, "get_pbar", stream_with_boundary), \
            patch.object(trainer, "train_epoch", train), \
            patch.object(trainer, "_publish_results", lambda: None), \
            patch.object(trainer, "_save_last_checkpoint", checkpoint):
        selection = trainer.train()
    torch.cuda.synchronize()
    for row in report["epochs"]:
        path = trainer.result_dir / f"timing_epoch_{row['epoch']:03d}.json"
        row.update(json.loads(path.read_text()))
    report["cache_bytes"] = sum(meta["size"] for entries in cache.values() for _, meta in entries)
    report["cache_intact"] = all(fingerprint(batch)[0] == meta["digest"]
                                 for entries in cache.values() for batch, meta in entries)
    report["result_dir"] = str(trainer.result_dir)
    report["epoch_limit"] = limit
    report["selected_epoch"] = int(selection["best_epoch"]) + 1
    report["selected_val"] = float(selection["best_val_metric"])
    report["selected_test"] = float(selection["best_test_metric"])
    report["elapsed_epochs_s"] = sum(row["total_seconds"] for row in report["epochs"])
    report["batch_audit_ms"] = statistics.mean(e["audit"] for e in events if not e["cached"])*1000
    save()
    epochs = len(report["epochs"])
    stopped = full and epochs == report["selected_epoch"] + trainer.cfg.early_stopping.patience
    if (not (epochs == limit or (stopped and epochs < limit))
            or len(events) != epochs*sum(COUNTS.values()) or trainer.train_step != epochs*COUNTS["train"]
            or len(report["phases"]) != epochs*len(SPLITS) or not report["cache_intact"]):
        raise RuntimeError("Incomplete or mutated loader benchmark")
    print("Loader summary", json.dumps({k: v for k, v in report.items()
                                       if k not in ("starts", "epochs", "phases")}), flush=True)
