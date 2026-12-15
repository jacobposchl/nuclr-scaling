"""Exercise the CCF queue and the Linux worker path without a dataset or GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_zen_vb_ccf as ccf


class CCFQueueTests(unittest.TestCase):
    def test_worker_socket_under_long_job_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Same 77-byte base path as the workstation's Eden job output.
            deep = Path(tmp) / ("a" * (76 - len(os.fsencode(tmp))))
            deep.mkdir()
            with patch.dict(os.environ, TMPDIR=str(deep)):
                with ccf.stage_environment() as env:
                    subprocess.run([sys.executable, "-c",
                        "from multiprocessing.connection import Listener\n"
                        "with Listener(family='AF_UNIX') as listener:\n"
                        "    print(listener.address)"], check=True, env=env, capture_output=True)
                self.assertEqual(os.environ["TMPDIR"], str(deep))
                self.assertFalse(Path(env["TMPDIR"]).exists())

    def test_short_scratch_path_is_unchanged(self):
        with patch.dict(os.environ, TMPDIR="/tmp"), ccf.stage_environment() as env:
            self.assertEqual(env["TMPDIR"], "/tmp")

    def test_sequential_baselines_and_preserve_finished_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for epoch in (5, 10, 30):
                folder = root / f"e{epoch}"
                folder.mkdir()
                (folder / "exit_code").write_text("0")
                (folder / "published_results.json").write_text(json.dumps({"id": f"baseline{epoch}"}))
            output = root / "out"
            argv = ["queue", "--local", "--root", str(output), "--ccf-artifact", "coords",
                    "--baseline", str(root), "--epochs", "5", "10", "30"]
            first = dict(encoder_epoch=5, collection_id="collection", run_id="decoder",
                         results="result", selected_checkpoint="best", selected_decoder_epoch=20,
                         validation_balanced_accuracy=.86, test_balanced_accuracy=.85)
            with (patch("sys.argv", argv),
                  patch.object(ccf, "run_pair", side_effect=[first, ValueError("invalid pair")]) as run):
                with self.assertRaisesRegex(ValueError, "invalid pair"):
                    ccf.main()
                self.assertEqual([c.args[2] for c in run.call_args_list], [root / "e5", root / "e10"])
                self.assertEqual([c.args[4:] for c in run.call_args_list],
                                 [(5, "baseline5"), (10, "baseline10")])
                self.assertEqual(json.loads((output / "completed.json").read_text()), [first])
                with self.assertRaises(FileExistsError):
                    ccf.main()
                self.assertEqual(run.call_count, 2)

    def test_eden_rejects_source_changes(self):
        with patch.object(ccf.subprocess, "check_output", side_effect=["revision", b" M train.py"]):
            with self.assertRaisesRegex(RuntimeError, "checkout changed"):
                ccf.verify_source("revision")

    def test_single_run_still_accepts_original_arguments(self):
        argv = ["ccf", "--local", "--baseline", "e20", "--root", "out", "--ccf-artifact", "coords"]
        with patch("sys.argv", argv), patch.object(ccf, "run_pair") as run:
            ccf.main()
            self.assertEqual(run.call_args.args[1:3], (Path("out").resolve(), Path("e20").resolve()))
            self.assertTrue(run.call_args.args[0].local)


if __name__ == "__main__":
    unittest.main()
