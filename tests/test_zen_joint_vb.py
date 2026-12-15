"""Joint VB extraction and queue invariants, using only local CPU fixtures."""

import json
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_zen_joint_vb as sweep


class JointRewardTests(unittest.TestCase):
    def setUp(self):
        self.splits, _ = sweep.recording_splits()
        self.parts = sweep.read(sweep.PROJECT / 'configs/splits/allen_ibl_inductive_pretrain_probe_qc.json')['partitions']

    def test_joint_requires_explicit_cohort_and_matches_vb(self):
        sweep.check_encoder_split(self.parts, self.splits, 'joint_inductive')
        with self.assertRaises(ValueError):
            sweep.check_encoder_split(self.parts, self.splits)
        vb = {'pretrain': self.parts['pretrain'][:1]}
        sweep.check_encoder_split(vb, self.splits)
        vb['pretrain'][0]['sessions'].append(self.splits['test'][0])
        with self.assertRaises(ValueError):
            sweep.check_encoder_split(vb, self.splits)
        with self.assertRaises(ValueError):
            sweep.check_encoder_split(self.parts, self.splits, 'joint_inductive')

    def test_held_out_recordings_and_other_datasets_are_pinned(self):
        with self.assertRaisesRegex(ValueError, 'holdouts'):
            sweep.check_encoder_split(self.parts, dict(self.splits, test=[]), 'joint_inductive')
        self.parts['pretrain'][2]['sessions'].pop()
        with self.assertRaisesRegex(ValueError, 'pinned'):
            sweep.check_encoder_split(self.parts, self.splits, 'joint_inductive')

    def test_import_only_verified_weights_with_correct_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src, dst = sweep.ArtifactStore(tmp / 'in'), sweep.ArtifactStore(tmp / 'out')
            weights = tmp / 'fixture.pt'
            weights.write_bytes(b'fixture')
            provenance = dict(run_id='run', completed_epochs=1, train_step=3658,
                              config=dict(data_provenance=dict(split_manifest=dict(partitions=self.parts))))
            cid = src.publish_checkpoint(weights, provenance)
            sweep.check_inputs(src, 'run', {1: cid})
            for run, epoch in [('other', 1), ('run', 2)]:
                with self.assertRaisesRegex(ValueError, 'Unexpected joint checkpoint'):
                    sweep.check_inputs(src, run, {epoch: cid})
            sweep.import_checkpoint(src, dst, cid)
            sweep.import_checkpoint(src, dst, cid)
            self.assertEqual(dst.checkpoint_path(cid).read_bytes(), weights.read_bytes())
            self.assertEqual(dst.read('checkpoints', cid)['files'], src.read('checkpoints', cid)['files'])
            self.assertFalse(src.checkpoint_path(cid).samefile(dst.checkpoint_path(cid)))

    def test_existing_headers_only_affect_extraction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sweep.subprocess, 'run') as run:
            folder = Path(tmp)
            (folder / 'Python.h').touch()
            version = folder / 'patchlevel.h'
            version.write_text(f'#define PY_MAJOR_VERSION {sys.version_info.major}\n'
                               f'#define PY_MINOR_VERSION {sys.version_info.minor}\n')
            run.return_value.returncode = 0
            original = sweep.os.environ.get('CPATH')
            with patch.object(sweep, 'stage_environment', side_effect=lambda: nullcontext({'CPATH': 'existing'})):
                sweep.run_stage(folder, 'extract', 'fixture', python_include=folder)
                self.assertTrue(run.call_args.kwargs['env']['CPATH'].startswith(tmp))
                self.assertEqual(sweep.os.environ.get('CPATH'), original)
                sweep.run_stage(folder, 'train', 'fixture')
                self.assertEqual(run.call_args.kwargs['env']['CPATH'], 'existing')
                version.write_text('#define PY_MAJOR_VERSION 1\n')
                other = folder / 'other'
                other.mkdir()
                with self.assertRaisesRegex(ValueError, 'do not match'):
                    sweep.run_stage(other, 'extract', 'fixture', python_include=folder)
                self.assertEqual(run.call_count, 2)

    def test_extraction_guard_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            store = sweep.ArtifactStore(folder / 'artifacts')
            with store.build('collections', {'checkpoint_id': 'parent'}) as (_, cid):
                pass
            work = folder / 'extraction'
            sweep.atomic_json(work / 'collections.json', [dict(epoch=1, collection_id=cid)])
            audit = dict(collection_id=cid, missing_units=0, verified_payload_hashes=True, all_finite=True,
                         sessions=103, held_out_sessions=15, minimum_test_gap_seconds=20)
            with patch.object(sweep, 'run_stage'):
                sweep.atomic_json(work / 'verification.json', audit)
                self.assertEqual(sweep.extract(folder, store, 1, 'parent'), cid)
                with self.assertRaises(ValueError):
                    sweep.extract(folder, store, 1, 'other')
                sweep.atomic_json(work / 'verification.json', dict(audit, minimum_test_gap_seconds=19))
                with self.assertRaises(ValueError):
                    sweep.extract(folder, store, 1, 'parent')

    def test_no_ccf_queues_only_regular_fits_and_skips_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = ['queue', '--root', tmp, '--artifact-root', str(root / 'store'), '--package', tmp,
                    '--run-id', 'run', '--checkpoint', '33', 'one', '--checkpoint', '38', 'two',
                    '--no-ccf', '--local']
            with (patch.object(sys, 'argv', argv), patch.object(sweep, 'verify_source'),
                  patch.object(sweep, 'check_inputs'), patch.object(sweep, 'import_checkpoint'),
                  patch.object(sweep.ArtifactStore, 'read') as read,
                  patch.object(sweep.shutil, 'disk_usage') as disk,
                  patch.object(sweep, 'extract', side_effect=['first', 'second']) as extract,
                  patch.object(sweep, 'baseline', side_effect=[dict(run_id='a'), dict(run_id='b')]) as fit,
                  patch.object(sweep, 'run_pair') as pair):
                disk.return_value.free = 10 * 2**30
                sweep.main()
                read.assert_not_called()
                pair.assert_not_called()
                self.assertEqual([c.args[2:4] for c in extract.call_args_list], [(33, 'one'), (38, 'two')])
                self.assertEqual([c.args[2:] for c in fit.call_args_list], [(33, 'first'), (38, 'second')])
            config = sweep.read(root / 'queue.json')
            self.assertTrue(config['no_ccf'])
            self.assertIsNone(config['ccf_artifact'])
            state = sweep.read(root / 'queue-status.json')
            self.assertEqual(state['stage'], 'complete')
            self.assertEqual(set(state['runs']), {'33', '38'})
            for epoch, run in [('33', 'a'), ('38', 'b')]:
                self.assertEqual(state['runs'][epoch]['baseline']['run_id'], run)
                self.assertNotIn('ccf', state['runs'][epoch])

    def test_requires_exactly_one_ccf_mode(self):
        argv = ['queue', '--local', '--root', 'out', '--artifact-root', 'store', '--package', 'pkg',
                '--run-id', 'run', '--checkpoint', '1', 'one']
        for flags in ([], ['--no-ccf', '--ccf-artifact', 'coords']):
            with self.subTest(flags=flags), patch.object(sys, 'argv', argv + flags), patch('sys.stderr'):
                with self.assertRaises(SystemExit) as caught:
                    sweep.main()
                self.assertEqual(caught.exception.code, 2)

    def test_queue_retains_first_pair_if_next_extraction_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = ['queue', '--root', tmp, '--artifact-root', str(root / 'store'), '--package', tmp,
                    '--run-id', 'run', '--checkpoint', '1', 'one', '--checkpoint', '2', 'two',
                    '--ccf-artifact', 'coords', '--local']

            def baseline(folder, store, epoch, collection):
                sweep.atomic_json(folder / 'published_results.json', dict(id='plain'))
                return dict(run_id='baseline')

            with (patch.object(sys, 'argv', argv), patch.object(sweep, 'verify_source'),
                  patch.object(sweep, 'check_inputs'), patch.object(sweep, 'import_checkpoint'),
                  patch.object(sweep.ArtifactStore, 'read'), patch.object(sweep.shutil, 'disk_usage') as disk,
                  patch.object(sweep, 'extract', side_effect=['shared', ValueError('guard')]),
                  patch.object(sweep, 'baseline', side_effect=baseline),
                  patch.object(sweep, 'run_pair', return_value=dict(collection_id='shared', run_id='ccf')) as pair):
                disk.return_value.free = 10 * 2**30
                with self.assertRaisesRegex(ValueError, 'guard'):
                    sweep.main()
                pair.assert_called_once()
                self.assertEqual(pair.call_args.args[4:], (1, 'plain'))
                state = json.loads((root / 'queue-status.json').read_text())
                self.assertEqual(state['runs']['1']['ccf']['run_id'], 'ccf')
                self.assertEqual((state['epoch'], state['stage'], state['failed']), (2, 'extraction', True))
                with self.assertRaises(FileExistsError):
                    sweep.main()


if __name__ == '__main__':
    unittest.main(verbosity=2)
