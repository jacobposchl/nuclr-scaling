"""CPU-only accounting checks, no Slurm or GPU required."""

import unittest
from types import SimpleNamespace

from scripts import profile_vb_b200 as profile


class Stamp:
    def __init__(self, ms):
        self.ms = ms

    def elapsed_time(self, end):
        return end.ms - self.ms


def update():
    labels = []
    for _ in range(4):
        labels += ["loader", "transfer", "other"]
        labels += ["temporal_fwd"] * 6 + ["spatial_fwd"] * 4 + ["ffn_fwd"] * 10
        labels += ["loss_fwd", "loss_bwd"]
        labels += ["ffn_bwd"] * 10 + ["spatial_bwd"] * 4 + ["temporal_bwd"] * 6
    return labels + ["optimizer"]


def timing(names, count):
    marks = [(name, Stamp(i)) for i, name in enumerate(names + ["end"])]
    return profile.reduce_marks(marks, count, len(names))


class TestProfile(unittest.TestCase):
    def test_exclusive(self):
        result = timing(update() * 2, 2)
        self.assertEqual(result["stream_to_wall"], 1)
        self.assertEqual(result["ms_per_update"]["loss_fwd"], 4)
        self.assertEqual(result["ms_per_update"]["ffn_bwd"], 40)
        self.assertEqual(result["ms_per_update"]["temporal_fwd"], 24)
        self.assertEqual(result["ms_per_update"]["spatial_bwd"], 16)
        self.assertEqual(result["updates_ms"][0], result["updates_ms"][1])
        self.assertEqual(sum(result["ms_per_update"].values()), len(update()))

    def test_missing_hook(self):
        names = update()
        names.remove("ffn_bwd")
        with self.assertRaises(RuntimeError):
            timing(names, 1)

    def test_excludes_warmup_and_trace(self):
        ms = len(update())
        blocks = []
        for kind, n in profile.BLOCKS:
            measured = kind == "profile"
            block = {
                "kind": kind,
                "updates": n,
                "wall_ms": n * (ms if measured else ms * 2),
                "units": 400 * n,
                "allocated_gib": 60,
                "reserved_gib": 65,
                "host_next_ms": 0,
            }
            if measured:
                block.update(timing(update() * n, n))
            elif kind != "control":
                block["wall_ms"] += 5000
            blocks.append(block)
        s = profile.summary(blocks)
        self.assertEqual(s["profile"]["updates"], 16)
        self.assertEqual(s["control"]["updates"], 16)
        self.assertEqual(s["control"]["ms"], 2 * ms)
        self.assertEqual(s["profile"]["ms"], ms)
        self.assertEqual(s["coverage"], 1)
        self.assertEqual(s["ms_per_update"]["optimizer"], 1)

    def test_trace_device_and_sync_are_separate(self):
        def event(device, name):
            return SimpleNamespace(
                name=name,
                device_type=SimpleNamespace(name=device),
                time_range=SimpleNamespace(elapsed_us=lambda: 1100),
            )

        trace = SimpleNamespace(
            events=lambda: [
                event("CPU", "cudaStreamSynchronize"),
                event("CUDA", "gemm"),
                event("CUDA", "gemm"),
            ]
        )
        s = profile.trace_summary(trace)
        self.assertEqual(s["cuda_sum_ms"], 2.2)
        self.assertEqual(s["cpu_sync_calls"]["cudaStreamSynchronize"], 1)
