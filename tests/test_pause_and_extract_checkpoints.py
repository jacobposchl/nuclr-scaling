import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.pause_and_extract_checkpoints import completed_checkpoint, extract_without_resume, validate_plan


class PauseAndExtractTests(unittest.TestCase):
    def example(self, root):
        run = Path(root) / "run"
        directory = run / "checkpoints" / "original"
        directory.mkdir(parents=True)
        config = Path(root) / "config.json"
        config.write_text(json.dumps(dict(checkpoints=[dict(epoch=e, path=str(directory / f"epoch_{e}.pt"))
                                                       for e in (5, 10, 20)])))
        plan = dict(job_id="123", training_step="123.7", training_run=str(run),
                    allow_new_allocations=False, resume_after_extraction=False,
                    pause_after_epoch=20, extract_epochs=[5, 10, 20], extraction_config=str(config))
        status = dict(job_id="123", target_epochs=30, completed_epochs=19,
                      checkpoint_dir=str(directory), last_completed_checkpoint=str(directory / "last.pt"))
        return plan, status, directory

    def test_cannot_stop_allocation_or_other_training(self):
        with tempfile.TemporaryDirectory() as root:
            plan, status, _ = self.example(root)
            validate_plan(plan, status)
            for step in ("123", "123.batch", "124.7"):
                with self.subTest(step=step), self.assertRaises(ValueError):
                    validate_plan(dict(plan, training_step=step), status)
            with self.assertRaises(ValueError):
                validate_plan(dict(plan, resume_after_extraction=True), status)

    def test_waits_for_completed_epoch_not_just_periodic_file(self):
        with tempfile.TemporaryDirectory() as root:
            plan, status, folder = self.example(root)
            (folder / "epoch_20.pt").write_bytes(b"periodic checkpoint")
            self.assertIsNone(completed_checkpoint(plan, status))
            with self.assertRaises(RuntimeError):
                completed_checkpoint(plan, dict(status, completed_epochs=20))
            (folder / "last.pt").write_bytes(b"rolling checkpoint")
            self.assertEqual(completed_checkpoint(plan, dict(status, completed_epochs=20)), folder / "epoch_20.pt")

    def test_rejects_checkpoint_from_another_run(self):
        with tempfile.TemporaryDirectory() as root:
            plan, status, _ = self.example(root)
            config = Path(plan["extraction_config"])
            data = json.loads(config.read_text())
            data["checkpoints"][0]["path"] = str(Path(root) / "another-run/epoch_5.pt")
            config.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                validate_plan(plan, status)

    def test_rolling_checkpoint_requires_exact_completed_epoch(self):
        with tempfile.TemporaryDirectory() as root:
            plan, status, folder = self.example(root)
            plan.update(pause_after_epoch=7, resume_checkpoint_kind='rolling')
            (folder / 'last.pt').write_bytes(b'completed epoch seven')
            self.assertIsNone(completed_checkpoint(plan, dict(status, completed_epochs=6)))
            self.assertEqual(completed_checkpoint(plan, dict(status, completed_epochs=7)), folder / 'last.pt')
            with self.assertRaisesRegex(RuntimeError, 'advanced beyond'):
                completed_checkpoint(plan, dict(status, completed_epochs=8))

    def test_extraction_never_resumes_training_even_on_failure(self):
        with tempfile.TemporaryDirectory() as root:
            for error in (None, subprocess.CalledProcessError(1, ["extract"])):
                with self.subTest(error=error), patch(
                        "scripts.pause_and_extract_checkpoints.subprocess.run", side_effect=error) as run:
                    if error:
                        with self.assertRaises(subprocess.CalledProcessError):
                            extract_without_resume(["extract"], Path(root) / "log")
                    else:
                        extract_without_resume(["extract"], Path(root) / "log")
                    self.assertEqual([c.args[0] for c in run.call_args_list], [["extract"]])


if __name__ == "__main__":
    unittest.main()
