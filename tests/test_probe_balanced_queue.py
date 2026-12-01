"""Exercise the queue with fake Slurm; never submit or open an allocation."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class ProbeQueueTests(unittest.TestCase):
    def run_queue(self, *, state="RUNNING", complete=True, wait=True, srun_code=0):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commands = root / "bin"
            commands.mkdir()
            (root / "source").mkdir()
            predecessor = root / "predecessor.log"
            predecessor.write_text("PIPELINE_COMPLETE today\n" if complete else "PIPELINE_FAILED\n")
            (root / "plan.json").write_text(json.dumps(dict(job_id="123", after_step="123.15",
                after_log=str(predecessor), python="/usr/bin/true")))
            scripts = {
                "squeue": '#!/bin/bash\nif [[ " $* " == *" --steps "* ]]; then\n'
                    '  if [[ "$TEST_WAIT" == 1 && ! -e "$TEST_ROOT/slept" ]]; then echo 123.15; fi\n'
                    'else echo "$TEST_STATE dgx-b200"; fi\n',
                "sleep": '#!/bin/bash\ntouch "$TEST_ROOT/slept"\n',
                "srun": '#!/bin/bash\nprintf "%s\\n" "$@" > "$TEST_ROOT/srun-args"\n'
                    'exit "$TEST_SRUN_CODE"\n',
            }
            for name, content in scripts.items():
                path = commands / name
                path.write_text(content)
                path.chmod(0o755)
            env = {**os.environ, "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                   "TEST_ROOT": str(root), "TEST_WAIT": str(int(wait)), "TEST_STATE": state,
                   "TEST_SRUN_CODE": str(srun_code)}
            result = subprocess.run(["bash", "scripts/queue_probe_balanced_pretraining.sh", str(root)],
                                    text=True, capture_output=True, env=env, timeout=10)
            args = (root / "srun-args").read_text().splitlines() if (root / "srun-args").exists() else []
            status = json.loads((root / "queue-status.json").read_text())
            return result, args, status, (root / "slept").exists()

    def test_waits_then_uses_only_an_exclusive_step_in_existing_job(self):
        result, args, status, waited = self.run_queue()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(waited)
        for value in ("--jobid=123", "--exact", "--cpus-per-task=28", "--gres=gpu:1"):
            self.assertIn(value, args)
        self.assertNotIn("--overlap", args)
        self.assertNotIn("--exclusive", args)  # Site filter treats it as a whole-node allocation.
        self.assertEqual(status["state"], "waiting_for_resources")

    def test_failed_predecessor_or_expired_allocation_never_launches(self):
        for options in ({"complete": False, "wait": False}, {"state": "COMPLETED"}):
            result, args, status, _ = self.run_queue(**options)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(args, [])
            self.assertEqual(status["state"], "failed")

    def test_launch_failure_is_recorded(self):
        result, args, status, _ = self.run_queue(wait=False, srun_code=7)
        self.assertEqual(result.returncode, 7)
        self.assertTrue(args)
        self.assertEqual(status["state"], "failed")


if __name__ == "__main__":
    unittest.main()
