from pathlib import Path
import tempfile
import unittest

from scripts.run_allen_pretraining import preserve_completed_checkpoints


class ResumeCheckpointLinksTests(unittest.TestCase):
    def test_preserves_completed_history_only_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / 'old', root / 'new'
            source.mkdir()
            for epoch in range(1, 4):
                (source / f'epoch_{epoch}.pt').write_bytes(str(epoch).encode())
            checkpoint = source / 'last.pt'
            paths = preserve_completed_checkpoints(checkpoint, destination, 2)
            self.assertEqual(len(paths), 2)
            self.assertTrue((source / 'epoch_1.pt').samefile(destination / 'epoch_1.pt'))
            self.assertFalse((destination / 'epoch_3.pt').exists())
            self.assertEqual(paths, preserve_completed_checkpoints(checkpoint, destination, 2))

    def test_conflicting_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'old').mkdir()
            (root / 'new').mkdir()
            (root / 'old/epoch_1.pt').write_bytes(b'original')
            target = root / 'new/epoch_1.pt'
            target.write_bytes(b'different')
            with self.assertRaises(ValueError):
                preserve_completed_checkpoints(root / 'old/last.pt', root / 'new', 1)
            self.assertEqual(target.read_bytes(), b'different')


if __name__ == '__main__':
    unittest.main()
