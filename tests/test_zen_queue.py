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
            state = json.loads((root / "run/queue-status.json").read_text())
            self.assertEqual(state["execution"], "local")
            self.assertIsNone(state["step_id"])
            self.assertEqual(state["state"], "failed")


if __name__ == "__main__":
    unittest.main()
