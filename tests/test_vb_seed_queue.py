"""CPU-only sequencing tests with real local artifact checks and a simulated scheduler."""

import json
import os
import pwd
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import run_vb_seed_queue as queue


class TestVBSeeds(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = "a" * 32
        self.owner = pwd.getpwuid(os.getuid()).pw_name
        self.listing = (
            f"123.1|{self.owner}|eden-{self.job}\n123.batch|{self.owner}|batch\n"
        )
        self.enterContext(
            patch.dict(
                os.environ, SLURM_JOB_ID="123", SLURM_STEP_ID="1", EDEN_JOB_ID=self.job
            )
        )
        self.enterContext(
            patch.object(queue.shutil, "which", return_value="/simulated/scancel")
        )
        self.enterContext(patch("builtins.print"))
        self.proc = self.enterContext(patch.object(queue, "subprocess"))
        self.proc.check_output.return_value = self.listing
        self.proc.run.side_effect = self.simulate
        self.events = []
        self.corrupt = None

    def state(self):
        return json.loads((self.root / "queue-status.json").read_text())

    def simulate(self, args, **kwargs):
        self.assertTrue(kwargs["check"])
        if args[0] == "scancel":
            self.assertEqual(args, ["scancel", "--user=" + self.owner, "123"])
            self.assertEqual(self.state()["state"], "complete")
            self.events.append("release")
            return
        self.assertIn("--retain-final", args)
        self.assertIn("+temporal_attention=vb_fused_recompute", args)
        self.assertIn("wandb.mode=offline", args)
        self.assertEqual(kwargs["env"]["WANDB_MODE"], "offline")
        self.assertIn("train_nuclr_vb_pretrain_parcc_50k", args)
        self.assertIn(
            f"dataset.registry={queue.CONFIGS}/registries/parcc_vb_pretrain.json", args
        )
        split = queue.CONFIGS / "splits/vb_pretrain_only.json"
        self.assertIn(f"dataset.split_manifest={split}", args)
        parts = json.loads(split.read_text())["partitions"]
        train, held_out = (
            set(parts[key][0]["sessions"]) for key in ("pretrain", "eval")
        )
        self.assertEqual((len(train), len(held_out)), (88, 15))
        self.assertFalse(train & held_out)
        seed = int(args[args.index("--override") + 1].split("=")[1])
        self.assertEqual(self.state()["running"], seed)
        self.assertEqual([r["seed"] for r in self.state()["completed"]], self.events)
        self.events.append(seed)
        output = Path(args[args.index("--output") + 1])
        output.mkdir()
        store = queue.ArtifactStore(self.root)
        source = output / "last.pt"
        source.write_bytes(str(seed).encode())
        run_id = f"test-{seed}"
        meta = {
            "config": {"seed": seed, "temporal_attention": queue.KERNEL},
            "train_step": 50176,
            "completed_epochs": 112,
            "run_id": run_id,
            "model": "nuclr",
            "checkpoint_role": "epoch",
        }
        identifier = store.publish_checkpoint(source, meta)
        path = store.checkpoint_path(identifier)
        if seed == self.corrupt:
            path.write_bytes(b"bad")
        queue.atomic_json(
            output / "status.json",
            {
                "state": "complete",
                "job_id": "123",
                "run_id": run_id,
                "batch_size": 84,
                "micro_batch_size": 21,
                "accumulation_steps": 4,
                "temporal_attention": queue.KERNEL,
                "fused_verified": True,
                "first_update_fused_calls": [4] * 6,
                "completed_epochs": 112,
                "sessions": {"allen_visual_behavior": 88},
                "steps_per_epoch": 448,
                "last_epoch": {"train_step": 50176},
                "retained_checkpoint": {
                    "epoch": 112,
                    "train_step": 50176,
                    "artifact_id": identifier,
                    "path": str(path),
                },
            },
        )

    def execute(self, release=True):
        queue.run_queue("123", [43, 44], self.root, self.root, release)

    def test_order_and_release(self):
        with patch.dict(os.environ, WANDB_MODE="online"):
            self.execute()
        self.assertEqual(self.state()["wandb_mode"], "offline")
        result = json.loads((self.root / "eden-result.json").read_text())
        self.assertEqual(result["wandbSync"], "offline")
        self.assertEqual(self.events, [43, 44, "release"])
        self.assertEqual(self.state()["release"], "requested")
        self.assertEqual(len(self.state()["completed"]), 2)

    def test_requires_release_flag(self):
        self.execute(False)
        self.assertEqual(self.events, [43, 44])

    def test_one_seed_cannot_release(self):
        with self.assertRaises(ValueError):
            queue.run_queue("123", [43], self.root, self.root, True)
        self.assertEqual(self.events, [])

    def test_missing_fused_calls_stop_the_queue(self):
        def missing(args, **kwargs):
            self.simulate(args, **kwargs)
            path = Path(args[args.index("--output") + 1]) / "status.json"
            data = json.loads(path.read_text())
            data["first_update_fused_calls"] = [0] * 6
            queue.atomic_json(path, data)

        self.proc.run.side_effect = missing
        with self.assertRaisesRegex(RuntimeError, "VB schedule"):
            self.execute()
        self.assertEqual(self.events, [43])

    def test_other_eden_step_never_touched(self):
        self.proc.check_output.return_value = self.listing.replace(self.job, "b" * 32)
        with self.assertRaises(RuntimeError):
            self.execute()
        self.proc.run.assert_not_called()

    def test_corrupt_first_checkpoint_stops_queue(self):
        self.corrupt = 43
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(self.events, [43])
        self.assertEqual(self.state()["state"], "failed")

    def test_corrupt_second_checkpoint_prevents_release(self):
        self.corrupt = 44
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(self.events, [43, 44])

    def test_failed_child(self):
        self.proc.run.side_effect = RuntimeError("failed train")
        with self.assertRaisesRegex(RuntimeError, "failed train"):
            self.execute()
        self.assertEqual(self.proc.run.call_count, 1)
        self.assertEqual(self.state()["queued"], [44])

    def test_other_step_blocks_release(self):
        self.proc.check_output.side_effect = [
            self.listing,
            self.listing + f"123.2|{self.owner}|new-work\n",
        ]
        with self.assertRaisesRegex(RuntimeError, "Unexpected active"):
            self.execute()
        self.assertEqual(self.events, [43, 44])
        self.assertEqual(self.state()["release"], "blocked")

    def test_other_allocation_never_touched(self):
        with (
            patch.dict(os.environ, SLURM_JOB_ID="987"),
            self.assertRaises(RuntimeError),
        ):
            self.execute()
        self.proc.run.assert_not_called()
        self.proc.check_output.assert_not_called()
