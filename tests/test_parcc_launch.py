"""Exercise launcher routing with fake Slurm commands; never allocate resources."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class ParccLaunchTests(unittest.TestCase):
    def run_launcher(self, state="RUNNING", partition="dgx-b200"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commands = {
                "squeue": f"#!/bin/sh\necho '{state} {partition}'\n",
                "srun": '#!/bin/sh\nprintf "%s\\n" "$@"\n',
            }
            for name, content in commands.items():
                path = root / name
                path.write_text(content)
                path.chmod(0o755)
            env = {**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"],
                   "NUCLR_PYTHON": "/usr/bin/true"}
            return subprocess.run(["bash", "scripts/launch_existing_allen_gpu.sh", "123", "runs/test",
                                   "--config", "train_nuclr_allen_ibl_parcc", "--override", "seed=99"],
                                  env=env, text=True, capture_output=True)

    def test_supported_partitions_and_runner_arguments(self):
        for partition, cpus in (("dgx-b200", 28), ("b200-mig90", 14), ("b200-mig45", 6)):
            with self.subTest(partition=partition):
                result = self.run_launcher(partition=partition)
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = result.stdout.splitlines()
                for value in ("--jobid=123", f"--partition={partition}", f"--cpus-per-task={cpus}",
                              "--config", "train_nuclr_allen_ibl_parcc", "--override", "seed=99"):
                    self.assertIn(value, arguments)

    def test_pending_and_unsupported_jobs_fail_before_srun(self):
        for state, partition in (("PENDING", "dgx-b200"), ("RUNNING", "genoa-std-mem")):
            result = self.run_launcher(state, partition)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
