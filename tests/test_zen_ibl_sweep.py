"""CPU-only checks for the serial ZEN IBL sweep."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import run_zen_ibl_sweep as sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cli = ['--output-dir', temp.name, '--data-root', temp.name,
                    '--artifact-root', temp.name, '--ccf-artifact', 'a' * 64]
        self.status = self.root / 'sweep/queue-status.json'

    def test_order_and_settings(self):
        args = self.cli.copy()
        for i in range(3):
            args += ['--cache', f'old{i}', __file__, 'cache', 'sha']
        for i in range(6):
            args += ['--checkpoint', f'new{i}', 'id', __file__, 'sha']
        with (patch.object(sweep.ArtifactStore, 'read'), patch.object(sweep, 'checkpoint_path', return_value=__file__),
              patch.object(sweep, 'verify_cache', return_value={'path': 'cache.pt'}),
              patch.object(sweep, 'verify_result', return_value={'run_id': 'stub'}),
              patch.object(sweep, 'check_free_storage') as free,
              patch.object(sweep.subprocess, 'run') as launch, redirect_stdout(io.StringIO())):
            sweep.run(sweep.parse_args(args))
            with self.assertRaises(FileExistsError):
                sweep.run(sweep.parse_args(args))
        commands = [call.args[0][2:] for call in launch.call_args_list]
        self.assertEqual([cmd[0] for cmd in commands],
                         ['train.py'] * 9 + ['scripts/extract_zen_ibl.py'] * 6 + ['train.py'] * 36)
        self.assertEqual(free.call_count, 51)
        status = sweep.read(self.status)
        self.assertEqual(status['state'], 'completed')
        records = status['completed']
        self.assertEqual([r['ccf'] for r in records], [True] * 9 + ([False] * 3 + [True] * 3) * 6)
        self.assertEqual([r['task'] for r in records], list(sweep.TASKS) * 15)
        for cmd, entry in zip(commands[:9] + commands[15:], records, strict=True):
            self.assertIn('train_zen_ibl_ccf' if entry['ccf'] else 'train_zen_ibl', cmd)
            self.assertEqual(('ccf.artifact_id=' + 'a' * 64) in cmd, entry['ccf'])
            self.assertTrue({'ckpt.save_last=false', '+ckpt.publish_best=false', 'ckpt.every_n_epochs=null',
                             'wandb.mode=offline', 'num_epochs=30', 'early_stopping.patience=10',
                             'batch_size=512', 'num_workers=25', 'seed=42', 'zen_reference_behavior=true',
                             'task=' + entry['task']}.issubset(cmd))

    def test_no_old_fits_and_stop_on_first_error(self):
        args = sweep.parse_args(self.cli + ['--checkpoint', 'new', 'id', __file__, 'sha'])
        with (patch.object(sweep.ArtifactStore, 'read'), patch.object(sweep, 'checkpoint_path', return_value=__file__),
              patch.object(sweep, 'check_free_storage', side_effect=RuntimeError('low disk')),
              patch.object(sweep.subprocess, 'run') as launch):
            with self.assertRaisesRegex(RuntimeError, 'low disk'):
                sweep.run(args)
        launch.assert_not_called()
        self.assertEqual(sweep.read(self.status)['state'], 'failed')
        self.assertEqual(sweep.read(self.status)['current'], 'extract-new')

    def test_checkpoint_and_cache_integrity(self):
        cid = 'b' * 64
        root = self.root / 'checkpoints'
        folder = root / cid
        folder.mkdir(parents=True)
        path = folder / 'checkpoint.pt'
        path.write_bytes(b'weights')
        sha = sweep.file_digest(path)
        sweep.atomic_json(folder / 'manifest.json', dict(id=cid, recipe=dict(checkpoint_sha256=sha)))
        for loc in (path, root / 'payloads' / sha / 'checkpoint.pt'):
            loc.parent.mkdir(parents=True, exist_ok=True)
            loc.write_bytes(b'weights')
            self.assertEqual(sweep.checkpoint_path(cid, loc, sha), loc.resolve())
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            sweep.checkpoint_path(cid, path, sha)
        cache = self.root / 'test.pt'
        cache.write_bytes(b'cache')
        digest = sweep.file_digest(cache)
        sweep.atomic_json(cache.with_suffix('.pt.json'), dict(
            cache_sha256=digest, checkpoint_sha256=sha, schema='bwb_v0.1.0', precision='bf16',
            meta=dict(domains='train+val', window_length=20, step=10),
            regimes=dict(pretrain=dict(sessions=list(range(391))), eval=dict(sessions=list(range(29)), missing_units=0))))
        self.assertEqual(sweep.verify_cache(cache, sha, digest)['sha256'], digest)
        with self.assertRaises(ValueError):
            sweep.verify_cache(cache, 'wrong')
        cache.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            sweep.verify_cache(cache, sha)

    def test_verify_selected_epoch(self):
        root = self.root
        sweep.atomic_json(root / 'published_results.json', dict(run_id='run', id='analysis'))
        store = Mock()
        store.path.return_value = root
        store.read.return_value = dict(recipe=dict(task='reward', run_id='run', completed_epochs=16,
                                                  embedding=dict(sha256='cache')))
        sweep.atomic_json(root / 'best.json', dict(best_epoch_1based=6, best_val_metric=.75, best_test_metric=.75))
        weights = root / 'checkpoints/run/best.pt'
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b'best')
        for split, n in [('val', 40), ('test', 29)]:
            sweep.atomic_json(root / f'{split}_epoch_006.json',
                              dict(per_recording=dict(binary_bacc={str(i): .75 for i in range(n)})))
        args = (store, root, dict(sha256='cache'), 'reward', None)
        self.assertEqual(sweep.verify_result(*args)['analysis_id'], 'analysis')
        sweep.atomic_json(root / 'test_epoch_006.json', dict(per_recording=dict(binary_bacc={})))
        with self.assertRaisesRegex(ValueError, 'test scores'):
            sweep.verify_result(*args)
