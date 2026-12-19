"""NuCLR update boundaries, worker collation and allocator defaults."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from src.nuclr_runtime import configure_nuclr_allocator
from src.trainers.nuclr_batching import NuCLRTrainLoader, balanced_groups


class Pairs:
    def __getitem__(self, i):
        if i == 5:
            return None
        return (dict(index=i, unit_seqlen=[9, 8, 2, 1][i % 4]),
                dict(index=i, unit_seqlen=1))

    @staticmethod
    def collate(pairs, two_view):
        assert two_view
        indices = [v["index"] for pair in pairs if pair is not None for v in pair]
        return torch.tensor(indices) if indices else None


class BatchingTests(unittest.TestCase):
    def loader(self, count, drop_last, workers=0):
        cfg = SimpleNamespace(num_workers=workers, pin_memory=False, persistent_workers=True)
        return NuCLRTrainLoader(Pairs(), range(count), 2, 2, cfg, drop_last=drop_last)

    def test_retained_loads_and_ties(self):
        self.assertEqual(balanced_groups([10, 9, 3, 2], 2), [[0, 3], [1, 2]])
        self.assertEqual(balanced_groups([1] * 4, 2), [[0, 2], [1, 3]])
        self.assertEqual(balanced_groups([3, 8, 1], 3), [[0, 1, 2]])

    def test_every_tail_size_and_empty_slots(self):
        for micro in [1, 4, 6, 7, 12, 14, 21, 84]:
            for n in range(85):
                sizes = [0 if i % 3 == 0 else (i * 71) % 23 for i in range(n)]
                plan = balanced_groups(sizes, micro)
                self.assertEqual(sorted(i for g in plan for i in g), list(range(n)))
                self.assertEqual([len(g) for g in plan],
                                 [min(micro, n-i) for i in range(0, n, micro)])

    def test_update_membership_and_worker_tensor_transfer(self):
        for workers in [0, 2]:
            loader = self.loader(9, False, workers)
            try:
                self.assertEqual(len(loader), 5)
                for _ in range(2):
                    batches = [x.tolist() for x in loader]
                    self.assertEqual(len(loader.worker_pids()), workers)
                    self.assertEqual(batches[:2], [[0, 0, 3, 3], [1, 1, 2, 2]])
                    self.assertEqual(sorted(batches[2] + batches[3]), [4, 4, 6, 6, 7, 7])
                    self.assertEqual(batches[4], [8, 8])
            finally:
                loader.shutdown_workers()

    def test_drop_last_only_discards_incomplete_micro_batch(self):
        loader = self.loader(7, True)
        self.assertEqual(len(loader), 3)
        self.assertEqual([x.tolist() for x in loader][-1], [4, 4])

    def test_empty_group_keeps_ddp_pass_count(self):
        cfg = SimpleNamespace(num_workers=0, pin_memory=False)
        loader = NuCLRTrainLoader(Pairs(), [5] * 5, 2, 2, cfg, drop_last=False)
        self.assertEqual(list(loader), [None, None, None])

    def test_capacity_search_brackets_the_largest_divisor(self):
        from scripts import benchmark_workstation_microbatches as bench

        def fake_trial(name, kind, micro, args):
            return dict(micro=micro, status="passed" if micro <= args.limit else "oom")

        with patch.object(bench, "trial", side_effect=fake_trial), patch.object(bench, "atomic_json"), \
                patch.object(bench, "gc"), patch.object(bench.torch.cuda, "empty_cache"), patch("builtins.print"):
            for name, mode in [("vc", "sampled"), ("ibl", "sampled"), ("vb", "stress"), ("ibl", "stress")]:
                for limit in [0, *bench.SIZES]:
                    report = {"trials": []}
                    args = SimpleNamespace(limit=limit, output=Path("."))
                    self.assertEqual(bench.search(name, mode, args, report), limit or None)
                    tested = {row["micro"] for row in report["trials"]}
                    if mode == "sampled":
                        self.assertIn(21, tested)
                    if limit < 84:
                        self.assertIn(next(m for m in bench.SIZES if m > limit), tested)

    def test_expansion_preserves_other_options_and_is_idempotent(self):
        for key in ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"]:
            options = "roundup_power2_divisions:[256:1,512:2,>:8]"
            with patch.dict(os.environ, {key: options + ",expandable_segments:False"}, clear=True):
                configure_nuclr_allocator()
                configure_nuclr_allocator()
                expected = options + ",expandable_segments:True"
                self.assertEqual(os.environ[key], expected)
                self.assertEqual(os.environ["PYTORCH_ALLOC_CONF"], expected)


if __name__ == "__main__":
    unittest.main(module=None, defaultTest="__main__")
