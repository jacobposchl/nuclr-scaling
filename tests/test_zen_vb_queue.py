"""Reference jobs must wait for the control and pass extraction/decoder audits."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_zen_vb_epoch_queue as queue


class VBReferenceQueueTests(unittest.TestCase):
    def run_queue(self, dependency_state="training", valid=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dependency = root / "paper.json"
            dependency.write_text(json.dumps(dict(state=dependency_state, pid=123)))
            extraction = root / "extraction"
            config = dict(queue_directory=str(root / "queue"), runtime=str(root),
                artifact_root=str(root), data_root=str(root / "data"),
                comparison_output=str(root / "figures"), after_run=str(dependency),
                runs=[dict(epoch=5, output=str(root / "queue/e5"),
                           extraction=dict(work_directory=str(extraction)))])
            path = root / "config.json"
            path.write_text(json.dumps(config))
            calls = []

            def start(command, **kwargs):
                calls.append(command)
                if "scripts/extract_zen_vb_reward.py" in command:
                    extraction.mkdir()
                    (extraction / "collections.json").write_text(json.dumps([dict(epoch=5, collection_id="new")]))
                    (extraction / "verification.json").write_text(json.dumps(dict(
                        collection_id="new", missing_units=0, minimum_test_gap_seconds=20.)))
                elif "scripts/validate_zen_decoder.py" in command:
                    output = Path(command[command.index("--output") + 1])
                    output.mkdir()
                    report = dict(status="passed", zen_reference_behavior=valid,
                        reward_protocol="change_aligned", context_window=.8, batch_size=128,
                        num_workers=25, persistent_workers=True,
                        embedding_source=dict(collection_id="new", coverage={"test": {"missing_units": 0}}))
                    (output / "validation.json").write_text(json.dumps(report))
                return SimpleNamespace(pid=456, wait=lambda: 0)

            def release(_):
                self.assertEqual(calls, [])
                dependency.write_text(json.dumps(dict(state="complete", pid=123)))

            with (patch("sys.argv", ["queue", "--config", str(path)]),
                  patch.object(queue.os, "kill"), patch.object(queue.time, "sleep", side_effect=release),
                  patch.object(queue.subprocess, "run"), patch.object(queue.subprocess, "Popen", side_effect=start),
                  patch.object(queue, "publish_selected_checkpoint", return_value={"test_balanced_accuracy": .8})):
                if dependency_state == "failed" or not valid:
                    with self.assertRaises((RuntimeError, ValueError)):
                        queue.main()
                else:
                    queue.main()
            state = json.loads((root / "queue/queue-status.json").read_text())
            return calls, state

    def test_wait_extract_validate_then_train_reference_settings(self):
        calls, state = self.run_queue()
        self.assertEqual(len(calls), 3)
        command = calls[-1]
        for value in ("unit_encoder.collection_id=new", "batch_size=128", "micro_batch_size=null",
                      "num_workers=25", "zen_reference_behavior=true", "dataset.context_window=0.8"):
            self.assertIn(value, command)
        self.assertEqual(state["state"], "complete")

    def test_failed_dependency_never_starts_gpu_work(self):
        calls, state = self.run_queue(dependency_state="failed")
        self.assertEqual(calls, [])
        self.assertEqual(state["state"], "failed")

    def test_mismatched_validation_blocks_decoder_training(self):
        calls, state = self.run_queue(valid=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(state["state"], "failed")


if __name__ == "__main__":
    unittest.main()
