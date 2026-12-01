from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.interleave_checkpoint_extraction import (
    completed_checkpoint, extract_and_resume, read_json, validate_allocation,
)


class InterleaveCheckpointExtractionTests(unittest.TestCase):
    def test_recovery_checkpoint_between_periodic_epochs(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            folder = run / 'checkpoints' / 'old'
            folder.mkdir(parents=True)
            checkpoint = folder / 'last.pt'
            checkpoint.write_bytes(b'completed epoch 17')
            status = dict(completed_epochs=16, checkpoint_dir=str(folder),
                          last_completed_checkpoint=str(checkpoint))
            self.assertIsNone(completed_checkpoint(status, 17, run))
            status['completed_epochs'] = 17
            self.assertEqual(completed_checkpoint(status, 17, run), checkpoint)
            self.assertFalse((folder / 'epoch_17.pt').exists())

    def test_rejects_self_and_other_allocation(self):
        status = dict(job_id='123')
        validate_allocation('123.5', '123', '6', status)
        for step in ('123.6', '124.5', '123', '123.batch'):
            with self.assertRaises(RuntimeError):
                validate_allocation(step, '123', '6', status)
        with self.assertRaises(RuntimeError):
            validate_allocation('123.5', '123', '6', dict(job_id='124'))

    def test_extraction_failure_still_resumes_training(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            error = subprocess.CalledProcessError(1, ['extract'])
            with patch('scripts.interleave_checkpoint_extraction.subprocess.run',
                       side_effect=[error, None]) as process:
                with self.assertRaises(subprocess.CalledProcessError):
                    extract_and_resume(['extract'], ['resume'], work)
            self.assertEqual([c.args[0] for c in process.call_args_list], [['extract'], ['resume']])
            self.assertEqual(read_json(work / 'controller-status.json')['state'],
                             'extraction_failed_training_completed')

    def test_successful_extraction_resumes_training(self):
        with tempfile.TemporaryDirectory() as root:
            work = Path(root)
            with patch('scripts.interleave_checkpoint_extraction.subprocess.run') as process:
                extract_and_resume(['extract'], ['resume'], work)
            self.assertEqual([c.args[0] for c in process.call_args_list], [['extract'], ['resume']])
            self.assertTrue(read_json(work / 'controller-status.json')['extraction_complete'])


if __name__ == '__main__':
    unittest.main()
