"""CPU checks for VB calibration. No allocation or GPU needed."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import benchmark_vb_b200 as bench


class TestVBBenchmark(unittest.TestCase):
    def test_epoch_accounting(self):
        for m, accum, pairs, tail in [(21, 4, 37590, 42), (28, 3, 37576, 28), (42, 2, 37590, 42)]:
            row = bench.plan(m)
            self.assertEqual(row["accumulation"], accum)
            self.assertEqual(row["pairs_per_epoch"], pairs)
            self.assertEqual(row["final_update"], tail)
            self.assertEqual(row["steps_per_epoch"] * 112, 50176)
            self.assertEqual(row["same_exposure_as_21"], m != 28)
        with self.assertRaises(ValueError):
            bench.plan(21, 19610)

    def test_betty_config(self):
        for micro in bench.MICROS:
            cfg = bench.configuration(SimpleNamespace(output="unused", workers=28,
                                                       candidate=micro, check_inputs=False))
            self.assertEqual(cfg.dataset.registry, "configs/registries/parcc_vb_pretrain.json")
            self.assertEqual(cfg.micro_batch_size, micro)
            self.assertFalse(cfg.ckpt.enable or cfg.save_embs.enable)
            self.assertEqual(cfg.wandb.mode, "disabled")

    def test_keep_throughput_when_stress_fails(self):
        rows = [dict(bench.plan(m), sampled=dict(status="passed"), retained_per_update=[91, 99],
                     pairs_per_second=float(m), stress=dict(status="passed")) for m in bench.MICROS]
        rows[2]["stress"]["status"] = "oom"
        self.assertEqual(bench.rank(rows), dict(fastest_sampled=42, fastest_stress_pass=28,
                                              fastest_same_exposure_stress_pass=21))
        rows[2] = dict(bench.plan(42), sampled=dict(status="oom"))
        self.assertEqual(bench.rank(rows)["fastest_sampled"], 28)
        rows[0]["retained_per_update"][0] += 1
        with self.assertRaises(ValueError):
            bench.rank(rows)
        self.assertIsNone(bench.rank([rows[2]])["fastest_sampled"])

    def test_oom_is_recoverable_but_other_errors_are_fatal(self):
        def fail():
            raise torch.OutOfMemoryError()
        with patch.object(bench.torch, "cuda") as cuda:
            cuda.memory_stats.return_value = {"num_alloc_retries": 0}
            self.assertEqual(bench.profile(fail)["status"], "oom")
            with self.assertRaises(ZeroDivisionError):
                bench.profile(lambda: 1/0)

    def test_timing_excludes_warmup_and_uses_optimizer_steps(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

        class Loader:
            sampler = None
            closed = False

            def __iter__(self):
                return iter(range(500))

            def shutdown_workers(self):
                self.closed = True

        class Loss(torch.nn.Module):
            def forward(self, unit_ids, seqlen):
                return model(torch.ones(1, 1)).mean()

        for micro in bench.MICROS:
            loader = Loader()
            trainer = SimpleNamespace(train_loader=loader, ssl_loss=Loss(), train_step=0,
                                      accumulation_steps=84//micro, optimizer=optimizer)
            def epoch():
                for i in trainer.train_loader:
                    trainer.ssl_loss(unit_ids=range(3*micro), seqlen=range(2*micro)).backward()
                    if (i+1) % trainer.accumulation_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad()
                        trainer.train_step += 1
            trainer.train_epoch = epoch
            row = {}
            with patch.object(bench.torch.cuda, "synchronize"), patch.object(bench, "time") as clock:
                clock.monotonic.side_effect = [10., 20., 25., 45.]
                bench.measure(trainer, row)
            self.assertEqual(row["blocks"], [84., 168., 42.])
            self.assertEqual(row["completed"], 34)
            self.assertEqual(row["pairs_per_second"], 84.)
            self.assertEqual(row["retained_per_update"], [252]*34)
            self.assertTrue(loader.closed)


if __name__ == "__main__":
    unittest.main()
