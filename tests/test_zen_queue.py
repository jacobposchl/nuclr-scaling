"""Check local queue isolation and validation inputs without launching a model."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_zen_ibl_queue as queue


class ZenQueueTests(unittest.TestCase):
    def test_cache_is_used_by_all_three_preflights_and_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = (root / "neurons.pt").resolve()
            cache.touch()
            calls = []

            def start(command, **kwargs):
                calls.append(command)
                if "train.py" in command:
                    raise RuntimeError("stop before training")
                if "scripts/validate_zen_decoder.py" in command:
                    output = Path(command[command.index("--output") + 1])
                    output.mkdir(parents=True)
                    report = {"status": "passed", "zen_reference_behavior": True,
                              "embedding_source": {"path": str(cache), "dimension": 256,
                                                   "missing_policy": "zero"}}
                    (output / "validation.json").write_text(json.dumps(report))
                return SimpleNamespace(pid=1234, wait=lambda timeout: 0)

            args = ["queue", "--root", str(root / "run"), "--artifact-root", str(root / "store"),
                    "--local", "--tasks", *queue.TASKS, "--embedding-cache", str(cache)]
            with (patch("sys.argv", args), patch("src.utils.run_resources.require_idle_gpu"),
                  patch("src.utils.run_resources.check_free_storage"),
                  patch.object(queue.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
                  patch.object(queue.subprocess, "Popen", side_effect=start)):
                with self.assertRaisesRegex(RuntimeError, "stop before training"):
                    queue.main()

            preflights = [cmd for cmd in calls if "scripts/validate_zen_decoder.py" in cmd]
            self.assertEqual([cmd[cmd.index("--task") + 1] for cmd in preflights], list(queue.TASKS))
            plan = json.loads((root / "run/plan.json").read_text())
            self.assertIsNone(plan["embedding_collection"])
            self.assertEqual(plan["embedding_cache"], str(cache))
            for task, cmd in zip(queue.TASKS, preflights):
                self.assertEqual(cmd[cmd.index("--embedding-cache") + 1], str(cache))
                self.assertEqual(cmd[cmd.index("--embeddings") + 1], "zen_ibl_cache")
                self.assertEqual(cmd[cmd.index("--schema") + 1], "bwb_v0.1.0")
                fit = plan["commands"][task]
                self.assertIn("unit_encoder=zen_ibl_cache", fit)
                self.assertIn(f"unit_encoder.embs_path={json.dumps(cache.as_posix(), ensure_ascii=False)}", fit)
                self.assertIn("zen_reference_behavior=true", fit)

    def test_local_collection_and_roots_reach_preflight_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []

            def start(command, **kwargs):
                calls.append(command)
                if "train.py" in command:
                    raise RuntimeError("stop before training")
                if "scripts/validate_zen_decoder.py" in command:
                    output = Path(command[command.index("--output") + 1])
                    output.mkdir(parents=True)
                    (output / "validation.json").write_text(json.dumps({
                        "status": "passed", "embedding_source": {"dimension": 256, "coverage": {}}}))
                return SimpleNamespace(pid=1234, wait=lambda timeout: 0)

            arguments = ["queue", "--root", str(root / "run"), "--artifact-root", str(root / "store"),
                         "--local", "--tasks", "reward", "--collection-id", "a" * 64,
                         "--data-root", str(root / "data"), "--num-workers", "16"]
            with (patch("sys.argv", arguments), patch.dict(os.environ, {}, clear=True),
                  patch("src.utils.run_resources.require_idle_gpu"),
                  patch("src.utils.run_resources.check_free_storage"),
                  patch.object(queue.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
                  patch.object(queue.subprocess, "Popen", side_effect=start)):
                with self.assertRaisesRegex(RuntimeError, "stop before training"):
                    queue.main()

            validation = next(command for command in calls if "scripts/validate_zen_decoder.py" in command)
            self.assertIn("--local", validation)
            for flag, value in (("--collection-id", "a" * 64), ("--artifact-root", str(root / "store")),
                                ("--data-root", str(root / "data")), ("--batch-size", "512")):
                self.assertEqual(validation[validation.index(flag) + 1], value)
            plan = json.loads((root / "run/plan.json").read_text())
            self.assertEqual(plan["preflight_tasks"], ["reward"])
            self.assertIn("num_workers=16", plan["commands"]["reward"])
            self.assertIn("zen_reference_behavior=false", plan["commands"]["reward"])
            state = json.loads((root / "run/queue-status.json").read_text())
            self.assertEqual(state["execution"], "local")
            self.assertIsNone(state["step_id"])
            self.assertEqual(state["state"], "failed")


if __name__ == "__main__":
    unittest.main()
