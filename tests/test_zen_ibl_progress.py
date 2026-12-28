"""Check the low-storage IBL sweep with synthetic inputs and CPU-only results."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import run_zen_ibl_sweep as sweep


class ProgressSweepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.queue = self.root / 'sweep'
        self.cli = ['--output-dir', tmp.name, '--data-root', tmp.name, '--artifact-root', tmp.name,
                    '--ccf-artifact', 'a' * 64, '--metrics-only']
        self.weights = []
        for epoch, cid in [(0, 'b' * 64), (10, 'c' * 64)]:
            path = self.root / 'checkpoints' / cid / 'checkpoint.pt'
            path.parent.mkdir(parents=True)
            path.write_bytes(f'epoch {epoch}'.encode())
            sha = sweep.file_digest(path)
            sweep.atomic_json(path.parent / 'manifest.json', dict(id=cid, recipe=dict(
                checkpoint_sha256=sha, training=dict(completed_epochs=epoch))))
            self.weights.append(path)
            self.cli.extend(['--checkpoint', f'e{epoch}', cid, str(path), sha])

    def cache(self, path, checkpoint):
        path.write_bytes(b'embeddings')
        sweep.atomic_json(path.with_suffix('.pt.json'), dict(
            cache_sha256=sweep.file_digest(path), checkpoint_sha256=sweep.file_digest(checkpoint),
            schema='bwb_v0.1.0', precision='bf16', meta=dict(domains='train+val', window_length=20, step=10),
            regimes=dict(pretrain=dict(sessions=list(range(391))),
                         eval=dict(sessions=list(range(29)), missing_units=0))))

    def launch(self, command, **kwargs):
        if command[2] == 'scripts/extract_zen_ibl.py':
            self.assertFalse(list((self.queue / 'caches').rglob('*.pt')))
            self.cache(Path(command[command.index('--out') + 1]), Path(command[3]))
        else:
            self.assertEqual(command[2], 'train.py')
            self.assertTrue({'+ckpt.metrics_only=true', 'ckpt.save_last=false', '+ckpt.publish_best=false',
                             'ckpt.every_n_epochs=null', 'wandb.mode=offline', 'seed=42'}.issubset(command))
            source = next(s for s in command if s.startswith('unit_encoder.embs_path='))
            path = Path(json.loads(source.split('=', 1)[1]))
            self.assertTrue(path.is_file())
            self.assertTrue(path.with_suffix('.pt.json').is_file())

    def simulate(self, verify):
        with (patch.object(sweep.ArtifactStore, 'read'), patch.object(sweep, 'check_free_storage'),
              patch.object(sweep.subprocess, 'run', side_effect=self.launch),
              patch.object(sweep, 'verify_result', side_effect=verify), redirect_stdout(io.StringIO())):
            sweep.run(sweep.parse_args(self.cli))

    def test_only_one_temporary_cache_and_preserve_supplied_cache(self):
        given = self.root / 'existing.pt'
        self.cache(given, self.weights[0])
        self.cli += ['--cache', 'old', str(given), sweep.file_digest(given), sweep.file_digest(self.weights[0])]

        def verify(*args, metrics_only):
            self.assertTrue(metrics_only)
            return dict(best_checkpoint=None)

        self.simulate(verify)
        status = sweep.read(self.queue / 'queue-status.json')
        self.assertEqual(status['state'], 'completed')
        self.assertNotIn('finish_by_unix', status)
        self.assertTrue(status['metrics_only'])
        self.assertEqual(status['total'], 15)
        self.assertEqual([(r['label'], r['ccf']) for r in status['completed']],
                         [('old', True)] * 3 + [(s, c) for s in ('e0', 'e10') for c in (False, True)
                                                for _ in sweep.TASKS])
        self.assertTrue(all(p.is_file() for p in self.weights))
        self.assertEqual(given.read_bytes(), b'embeddings')
        self.assertTrue(given.with_suffix('.pt.json').exists())
        for label in ('e0', 'e10'):
            record = status['caches'][label]
            self.assertTrue(record['temporary'])
            self.assertFalse(Path(record['path']).exists())
            audit = self.queue / 'caches' / f'{label}.pt.json'
            self.assertEqual(Path(record['audit_path']), audit)
            self.assertEqual(record['audit_sha256'], sweep.file_digest(audit))
            self.assertEqual(record['sha256'], sweep.read(audit)['cache_sha256'])

    def test_budget_stops_before_extraction(self):
        self.cli += ['--finish-by-unix', '10000']
        with patch.object(sweep, 'time', return_value=4601):
            self.simulate(AssertionError('no fit expected'))
        status = sweep.read(self.queue / 'queue-status.json')
        self.assertEqual(status['state'], 'time_budget_reached')
        self.assertEqual(status['finish_by_unix'], 10000)
        self.assertEqual(status['next_operation'], 'extract-e0')
        self.assertEqual((status['remaining_seconds'], status['required_seconds']), (5399, 5400))
        self.assertEqual(status['completed'], [])
        self.assertFalse(list(self.queue.glob('*.log')))
        self.assertFalse(list((self.queue / 'caches').iterdir()))

    def test_budget_stop_between_fits_keeps_verified_result_and_audit(self):
        self.cli += ['--finish-by-unix', '10000']
        # Exactly 90 minutes for extraction, then 75 for the first fit only.
        with patch.object(sweep, 'time', side_effect=[4600, 5500, 5500.1]):
            self.simulate(lambda *a, **kw: dict(analysis_id='verified'))
        status = sweep.read(self.queue / 'queue-status.json')
        self.assertEqual(status['state'], 'time_budget_reached')
        self.assertIsNone(status['current'])
        self.assertIsNone(status['command'])
        self.assertEqual(status['next_operation'], 'e0-plain-wheel_speed')
        self.assertIn(status['next_operation'], status['reason'])
        self.assertEqual((status['remaining_seconds'], status['required_seconds']), (4499, 4500))
        self.assertEqual(status['completed'], [dict(label='e0', task='whisker', ccf=False,
                                                    analysis_id='verified')])
        self.assertFalse((self.queue / 'fits' / status['next_operation']).exists())
        self.assertTrue(Path(status['caches']['e0']['audit_path']).is_file())
        self.assertFalse(Path(status['caches']['e0']['path']).parent.exists())
        self.assertTrue(all(p.is_file() for p in self.weights))

    def test_failed_fit_preserves_audit_and_stops(self):
        with self.assertRaisesRegex(ValueError, 'invalid result'):
            self.simulate(ValueError('invalid result'))
        status = sweep.read(self.queue / 'queue-status.json')
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['current'], 'e0-plain-whisker')
        self.assertEqual(list(status['caches']), ['e0'])
        self.assertTrue((self.queue / 'caches/e0.pt.json').is_file())
        self.assertFalse(Path(status['caches']['e0']['path']).exists())

    def test_no_weights_still_requires_valid_selected_scores(self):
        store = Mock()
        store.path.return_value = self.root
        store.read.return_value = dict(recipe=dict(task='whisker', run_id='r', completed_epochs=17,
                                                  embedding=dict(sha256='cache')))
        sweep.atomic_json(self.root / 'published_results.json', dict(run_id='r', id='analysis'))
        sweep.atomic_json(self.root / 'best.json', dict(best_epoch_1based=7, best_val_metric=.25, best_test_metric=.25))
        for split, count in [('val', 40), ('test', 29)]:
            sweep.atomic_json(self.root / f'{split}_epoch_007.json',
                              dict(per_recording=dict(r2={str(i): .25 for i in range(count)})))
        args = store, self.root, dict(sha256='cache'), 'whisker', None
        self.assertIsNone(sweep.verify_result(*args, metrics_only=True)['best_checkpoint'])
        with self.assertRaises(FileNotFoundError):
            sweep.verify_result(*args)
        sweep.atomic_json(self.root / 'test_epoch_007.json',
                          dict(per_recording=dict(r2={str(i): .5 for i in range(29)})))
        with self.assertRaisesRegex(ValueError, 'test scores'):
            sweep.verify_result(*args, metrics_only=True)
        folder = self.root / 'checkpoints/r'
        folder.mkdir()
        (folder / 'last.pt').touch()
        with self.assertRaisesRegex(ValueError, 'Unexpected decoder weights'):
            sweep.verify_result(*args, metrics_only=True)
