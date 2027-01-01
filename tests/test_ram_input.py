"""Small HDF5 parity checks for the paired extraction input workers."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from src.artifacts import multi_extract as inputs
from src.artifacts import ram_input as worker


class RamInputTest(unittest.TestCase):
    def setUp(self):
        source = h5py.File("tiny.h5", "w", driver="core", backing_store=False)
        self.addCleanup(source.close)
        self.source = source
        times = np.repeat(np.arange(0, 80, .125, dtype=np.float32), 3)
        source["spikes/timestamps"] = times
        source["spikes/unit_index"] = np.arange(len(times)) % 3
        source["spikes/timestamp_indices_1s"] = np.searchsorted(times, np.arange(81))
        for name in ("spikes/domain", "domain"):
            source[name + "/start"] = [0.]
            source[name + "/end"] = [80.]
        source.create_group("subject").attrs["id"] = "mouse"
        source["units/id"] = [1, 2, 3]
        source["units/probe_id"] = [4, 3, 4]
        source["units/area"] = [1, 1, 1]
        cfg = {"schema_version": 1, "root": ".", "datasets": {
            "data": dict(directory=".", domain="domain", region_key="area", probe_key="probe_id")}}
        for p in (patch.object(h5py, "File", return_value=nullcontext(source)),
                  patch.dict(os.environ, NUCLR_INDEXED_WINDOWS="1", NUCLR_VERIFY_INDEXED_WINDOWS="0"),
                  patch.object(inputs, "_INPUT_REGISTRY", None), patch.object(inputs, "_TOKENIZER", None),
                  patch.object(inputs, "_DESCRIPTIONS", {})):
            p.start()
            self.addCleanup(p.stop)
        with patch.object(Path, "read_text", return_value=json.dumps(cfg)):
            inputs.initialize_inputs("tiny.json", dict(ctx_duration=20, bin_size=.125, num_latents=10,
                                                       bins_per_latent=16))
        self.task = ("data", "1", 4, [(0., 20.), (20., 40.), (40., 60.)])

    def test_checked_batch_returns_all_windows_and_reuses_cache(self):
        expected = inputs.prepare_batch(self.task)
        result = worker.check_ram_batch(self.task)
        self.assertEqual(result[0], 4)
        np.testing.assert_array_equal(result[2], expected[2], strict=True)
        for k in expected[1]:
            np.testing.assert_array_equal(result[1][k], expected[1][k], strict=True)
        with patch.object(h5py, "File", side_effect=AssertionError("unexpected disk access")):
            worker.prepare_ram_batch(("data", "1", 7, [(60., 80.)]))
        worker.check_ram_batch(("data", "2", 0, [(60., 80.)]))
        self.assertEqual(list(inputs._INPUT_REGISTRY._ram_windows), [("data", "2")])

    def test_check_detects_divergent_cached_spikes(self):
        worker.prepare_ram_batch(self.task)
        self.source["spikes/unit_index"][0] = 2
        with self.assertRaises(AssertionError):
            worker.check_ram_batch(self.task)

    def test_over_budget_uses_disk_and_never_claims_verified_ram(self):
        with patch.object(worker, "MAX_BYTES", 1):
            result = worker.prepare_ram_batch(self.task)
            self.assertEqual(len(result[2]), 3)
            self.assertFalse(inputs._INPUT_REGISTRY._ram_windows)
            with self.assertRaisesRegex(RuntimeError, "Cannot verify RAM"):
                worker.check_ram_batch(self.task)

    def test_recording_matches_original_disk_batches_and_tail(self):
        grid = [(0., 20.), (20., 40.), (40., 60.), (60., 80.)]
        registry = inputs._INPUT_REGISTRY
        for batch, cap, sizes in ((3, 64, [3, 1]), (64, 7, [2, 2]), (64, 2, [1] * 4)):
            with self.subTest(batch=batch, cap=cap):
                registry._ram_windows.clear()
                disk = [inputs.prepare_batch(("data", "1", i, grid[i:i+size]))
                        for i, size in zip([0, *np.cumsum(sizes)[:-1]], sizes)]
                with patch.object(registry, "preload_windows", wraps=registry.preload_windows) as load:
                    desc, bounds, actual = worker.prepare_recording(("data", "1", 20., 20., batch, cap, True))
                self.assertEqual(load.call_count, 1)
                self.assertEqual(len(desc["rows"]), 3)
                self.assertEqual(bounds, grid)
                self.assertEqual([len(counts) for _, _, counts in actual], sizes)
                for reference, got in zip(disk, actual, strict=True):
                    self.assertEqual(got[0], reference[0])
                    self.assertEqual(got[1].keys(), reference[1].keys())
                    for key in reference[1]:
                        np.testing.assert_array_equal(got[1][key], reference[1][key], strict=True)
                    np.testing.assert_array_equal(got[2], reference[2], strict=True)

    def test_oversized_recording_requests_streaming_without_token_allocation(self):
        with patch.object(inputs._TOKENIZER, "num_latents", 30_000_000), \
                patch.object(worker, "prepare_ram_batch", side_effect=AssertionError("unbounded batch")), \
                patch.object(worker, "check_ram_batch") as check:
            desc, bounds, batches = worker.prepare_recording(("data", "1", 20., 20., 64, 16000, False))
            check.assert_not_called()
            verified = worker.prepare_recording(("data", "1", 20., 20., 64, 16000, True))
            check.assert_called_once_with(("data", "1", 0, bounds[:2]))
            self.assertIsNone(verified[2])
        self.assertEqual((len(desc["rows"]), len(bounds)), (3, 4))
        self.assertIsNone(batches)

    def test_prefetch_uses_resume_offset_and_yields_in_submission_order(self):
        # Complete each pending group in reverse, without multiple threads sharing worker state.
        selection = [dict(dataset_id=d, session_id=str(i)) for i, d in
                     enumerate(["skip", "skip", "data", "data", "data", "other", "other",
                                "other", "other", "other", "other"])]
        registry = inputs._INPUT_REGISTRY
        registry.config["datasets"]["other"] = dict(registry.config["datasets"]["data"])
        completed, pending, depths = [], [], []

        class Deferred:
            def __init__(self, fn, args):
                self.fn, self.args = fn, args
                pending.append(self)
                depths.append(len(pending))

            def result(self):
                while pending:
                    future = pending.pop()
                    future.value = future.fn(future.args)
                    completed.append(int(future.args[1]))
                return self.value

        class Pool:
            submit = Deferred

        with patch.object(worker, "check_ram_batch", wraps=worker.check_ram_batch) as check:
            output = list(worker.prefetch(Pool(), selection, 2, 12, 20., 20., 3, 16000))
        self.assertEqual([call.args[0][:2] for call in check.call_args_list], [("other", "5"), ("data", "2")])
        self.assertEqual(max(depths), 5)
        self.assertNotEqual(completed, list(range(2, 11)))
        self.assertEqual([i for i, _, _ in output], list(range(2, 11)))
        self.assertEqual([i for i, _, checked in output if checked], [2, 5])
        for i, (desc, bounds, batches), _ in output:
            row = desc["rows"][0]
            self.assertEqual((row["dataset_id"], row["session_id"]), (selection[i]["dataset_id"], str(i)))
            self.assertEqual((len(bounds), [x[0] for x in batches]), (4, [0, 3]))
