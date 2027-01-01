"""CPU-only input workers for the paired extraction's short recordings."""
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from src.artifacts import multi_extract


# Bound the retained timestamp and uint16 index arrays in each CPU worker.
MAX_BYTES = 1 << 30


def prepare_recording(item):
    """Load once per worker and keep the original inference batch boundaries."""
    dataset, session, duration, step, batch_windows, unit_limit, check = item
    registry = multi_extract._INPUT_REGISTRY
    registry._ram_windows.clear()
    multi_extract._DESCRIPTIONS.clear()
    desc = registry.describe(dataset, session)
    units = len(desc["rows"])
    bounds = list(multi_extract.windows(desc["intervals"], duration, step))
    if not bounds or units < 2:
        raise ValueError("Missing recording windows or population")
    size = min(batch_windows, max(1, unit_limit // units))
    tokenizer = multi_extract._TOKENIZER
    n_bins = tokenizer.num_latents * tokenizer.bins_per_latent
    # For unusually large populations, stream ordinary capped batches.
    if 2 * n_bins * units * len(bounds) > 512 * 2**20:
        if check:
            check_ram_batch((dataset, session, 0, bounds[:2]))
        return desc, bounds, None
    batches = []
    for i in range(0, len(bounds), size):
        fn = check_ram_batch if check and i == 0 else prepare_ram_batch
        batches.append(fn((dataset, session, i, bounds[i:i+size])))
    return desc, bounds, batches


def prefetch(pool, selection, start, workers, duration, step, batch, cap):
    """Bound queued NumPy buffers while preparing multiple recordings in parallel."""
    from collections import deque

    pending, checked = deque(), set()
    for number in range(start, len(selection)):
        record = selection[number]
        dataset, session = record["dataset_id"], record["session_id"]
        verify = dataset not in checked
        checked.add(dataset)
        task = dataset, session, duration, step, batch, cap, verify
        pending.append((number, pool.submit(prepare_recording, task), verify))
        if len(pending) >= min(workers, 5):
            i, future, check = pending.popleft()
            yield i, future.result(), check
    while pending:
        i, future, check = pending.popleft()
        yield i, future.result(), check


def prepare_ram_batch(task):
    """Reuse one recording per initialized worker, preserving prepare_batch semantics."""
    dataset, session, _, _ = task
    registry = multi_extract._INPUT_REGISTRY
    descriptions = multi_extract._DESCRIPTIONS
    key = dataset, str(session)
    if key not in registry._ram_windows:
        # Release this worker's previous spikes before allocating new arrays.
        registry._ram_windows.clear()
        descriptions.clear()
        desc = registry.describe(dataset, session)
        descriptions[dataset, session] = desc
        try:
            # Avoid thousands of per-recording progress lines across workers.
            with redirect_stdout(StringIO()):
                registry.preload_windows({key: (dataset, session, desc)}, max_bytes=MAX_BYTES, workers=1)
        except MemoryError:
            # Larger recordings retain the original disk implementation.
            registry._ram_windows.clear()
    return multi_extract.prepare_batch(task)


def check_ram_batch(task):
    """Verify the actual batch against the disk path on its first one or two windows."""
    dataset, session, offset, bounds = task
    n = min(2, len(bounds))
    if not n:
        raise ValueError("Cannot check an empty batch")
    registry = multi_extract._INPUT_REGISTRY
    cache = registry._ram_windows
    registry._ram_windows = {}
    try:
        disk = multi_extract.prepare_batch((dataset, session, offset, bounds[:n]))
    finally:
        registry._ram_windows = cache
    result = prepare_ram_batch(task)
    if (dataset, str(session)) not in registry._ram_windows:
        raise RuntimeError(f"Cannot verify RAM input for {dataset}/{session} within worker budget")
    start, tokens, counts = result
    expected_start, expected_tokens, expected_counts = disk
    if start != expected_start or tokens.keys() != expected_tokens.keys() or len(counts) != len(bounds):
        raise ValueError("RAM batch metadata differs from disk")
    np.testing.assert_array_equal(counts[:n], expected_counts, strict=True)
    for name, expected in expected_tokens.items():
        actual = tokens[name]
        if len(actual) * n != len(expected) * len(bounds):
            raise ValueError(f"RAM token length changed for {name}")
        np.testing.assert_array_equal(actual[:len(expected)], expected, strict=True)
    return result
