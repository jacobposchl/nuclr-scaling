"""Workstation defaults, opt-out, restart safety and iterator ownership."""
from pathlib import Path
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from src.decoding import zen_runtime


def config(name="train_zen_vb", *overrides):
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.2", config_dir=str(root / "configs")):
        return compose(config_name=name, overrides=["zen_runtime=auto", *overrides])


class RuntimeTests(unittest.TestCase):
    def test_default(self):
        with patch.dict("os.environ", {"ZEN_RUNTIME": "auto"}), \
                initialize_config_dir(version_base="1.2", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
            for name in ("train_zen_vb", "train_zen_vb_ccf"):
                cfg = compose(config_name=name)
                self.assertEqual(cfg.zen_runtime, "auto")
                for active, mode in [(True, "optimized"), (False, "reference")]:
                    with patch.object(zen_runtime, "_workstation", return_value=active):
                        self.assertEqual(zen_runtime.resolve_runtime(cfg, None), mode)
            self.assertNotIn("zen_runtime", compose(config_name="train_zen_ibl"))

    def test_workstation_gate(self):
        with patch("socket.gethostname", return_value="nerdslab-ws02.lab"), \
                patch.dict("os.environ", {"SLURM_JOB_ID": ""}), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5090"):
            self.assertTrue(zen_runtime._workstation())
            with patch.dict("os.environ", {"SLURM_JOB_ID": "111"}):
                self.assertFalse(zen_runtime._workstation())
            with patch("socket.gethostname", return_value="somewhere-else"):
                self.assertFalse(zen_runtime._workstation())
            with patch("torch.cuda.get_device_name", return_value="NVIDIA H100"):
                self.assertFalse(zen_runtime._workstation())

    @patch.object(zen_runtime, "_workstation", return_value=True)
    def test_unsupported_and_explicit_reference(self, _):
        for change in ("task=running_speed", "num_workers=0", "precision=fp32", "decoder.num_heads=8",
                       "eval_only=true", "model_ema.enable=false", "eval_transform.transforms=[]",
                       "zen_reference_behavior=false", "zen_runtime=reference"):
            with self.subTest(change=change):
                cfg = config("train_zen_vb", change)
                self.assertEqual(zen_runtime.resolve_runtime(cfg, None), "reference")

    def test_resume(self):
        cfg = config()
        with patch.object(zen_runtime, "_workstation", return_value=True):
            self.assertEqual(zen_runtime.resolve_runtime(cfg, {"cfg": {}}), "reference")
            ckpt = {"cfg": {"zen_runtime": "optimized"}}
            self.assertEqual(zen_runtime.resolve_runtime(cfg, ckpt), "optimized")
            cfg.zen_runtime = "reference"
            with self.assertRaisesRegex(ValueError, "on resume"):
                zen_runtime.resolve_runtime(cfg, ckpt)
        cfg.zen_runtime = "auto"
        with patch.object(zen_runtime, "_workstation", return_value=False):
            with self.assertRaisesRegex(ValueError, "workstation"):
                zen_runtime.resolve_runtime(cfg, ckpt)

    def test_iterator_order_and_cache(self):
        from src.decoding.zen_loaders import CachedEvaluation, PrefetchedTraining
        import torch
        calls = []

        class Loader:
            def __init__(self, name):
                self.name = self.dataset = name
                self.sampler = self
                self.epoch = 0

            def set_epoch(self, epoch):
                self.epoch = epoch

            def __len__(self):
                return 2

            def __iter__(self):
                calls.append((self.name, self.epoch))
                return iter([torch.tensor(self.epoch), None])

        with patch("src.decoding.zen_loaders.evaluation_loader", side_effect=lambda loader, n: loader):
            val, test = CachedEvaluation(Loader("val"), 3), CachedEvaluation(Loader("test"), 2)
        train = PrefetchedTraining(Loader("train"), val, test)
        for epoch in range(3):
            train.sampler.set_epoch(epoch)
            self.assertEqual(list(train), [epoch, None])
            if epoch < 2:
                train.prefetch(epoch + 1)
            self.assertEqual(list(val), [0, None])
            self.assertEqual(list(test), [0, None])
        self.assertEqual(calls, [("train", 0), ("val", 0), ("test", 0), ("train", 1), ("train", 2)])
        val.verify_cache()
        test.verify_cache()
        val.cache[0].add_(1)
        with self.assertRaisesRegex(RuntimeError, "mutated"):
            val.verify_cache()
