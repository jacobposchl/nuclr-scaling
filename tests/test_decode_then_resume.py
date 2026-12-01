import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from scripts.queue_decode_then_resume import run_stages, validate_plan


class DecodeThenResumeTests(unittest.TestCase):
    def test_success_requires_decoding_and_verification_before_resume(self):
        calls = []
        run_stages(lambda: calls.append('decode'), lambda: calls.append('verify'), lambda: calls.append('resume'))
        self.assertEqual(calls, ['decode', 'verify', 'resume'])

    def test_decode_failure_or_incomplete_publication_keeps_training_paused(self):
        for failing_stage in ('decode', 'verify'):
            with self.subTest(stage=failing_stage):
                decode, verify, resume = Mock(), Mock(), Mock()
                (decode if failing_stage == 'decode' else verify).side_effect = subprocess.CalledProcessError(1, ['stage'])
                with self.assertRaises(subprocess.CalledProcessError):
                    run_stages(decode, verify, resume)
                resume.assert_not_called()

    def test_only_authorized_paused_run_can_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / 'run'
            checkpoint = run / 'checkpoints/original/epoch_20.pt'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'test checkpoint')
            status = dict(state='paused', completed_epochs=20, target_epochs=30, job_id='123', resume_checkpoint=str(checkpoint))
            (run / 'status.json').write_text(json.dumps(status))
            plan = dict(job_id='123', allow_new_allocations=False, resume_after_decoding=True,
                        epochs=[5, 10, 20], resume_epoch=20, target_epochs=30,
                        training_run=str(run), checkpoint=str(checkpoint))
            validate_plan(plan)
            for change in (dict(job_id='124'), dict(allow_new_allocations=True), dict(target_epochs=20),
                           dict(resume_after_decoding=False)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    validate_plan(dict(plan, **change))
            (run / 'status.json').write_text(json.dumps(dict(status, state='running')))
            with self.assertRaises(ValueError):
                validate_plan(plan)


if __name__ == '__main__':
    unittest.main()
