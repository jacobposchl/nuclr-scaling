"""Shared multi-checkpoint ZEN VB extraction must reproduce one-at-a-time outputs.

Run within an authorized compute step (CPU suffices).
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from test_artifacts import checkpoint, fixture
from src.artifacts import zen_vb_extraction as zen
from src.artifacts.multi_extract import extract_many
from src.artifacts.store import ArtifactStore
from src.datasets.allen_sessions import windows

SPLITS = {'train': ['a', 'b'], 'val': ['c'], 'test': ['d']}
HASHES = {'train.txt': 'h1', 'val.txt': 'h2', 'test.txt': 'h3'}


def encoder_pair(root):
    """Two distinct encoders with identical tokenization, like two training seeds."""
    first = root / 'first.pt'
    checkpoint(first)
    raw = torch.load(first, weights_only=False)
    raw['epoch'] = 0
    torch.save(raw, first)
    torch.manual_seed(11)
    state = {k: v + .05 * torch.randn_like(v) if v.is_floating_point() else v
             for k, v in raw['model_state_dict'].items()}
    second = root / 'second.pt'
    torch.save(dict(raw, model_state_dict=state), second)
    return first, second


def register(store, path, label):
    return store.register_checkpoint(str(path), {'run_directory': str(path.parent), 'completed_epochs': 1,
                                                 'family': 'NuCLR'}, label)


def manifest(root, name, cid, intervals=((0., 5.5),)):
    path = root / f'{name}.json'
    path.write_text(json.dumps({'checkpoint_id': cid, 'sessions': [
        dict(dataset_id='behavior', session_id='1', intervals=[list(v) for v in intervals])]}))
    return str(path)


def config(store, work, registry_path, items):
    return dict(registry=str(registry_path), store=str(store.root), work_directory=str(work), step_seconds=1.,
                cover_interval_end=True, datasets=[dict(dataset_id='behavior', sessions=['1'])],
                checkpoints=[dict(label=label, family='NuCLR', epoch=1, rate_separation=False, checkpoint_id=cid,
                                  path=str(store.checkpoint_path(cid)), sampling_manifest=sampling)
                             for label, cid, sampling in items])


class SharedExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        _, self.registry = fixture(self.root)
        self.paths = encoder_pair(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def store(self, name):
        store = ArtifactStore(self.root / name)
        return store, [register(store, path, label) for path, label in zip(self.paths, ('s43-E1', 's44-E1'))]

    def test_shared_run_reproduces_single_runs_bitwise_with_identical_ids(self):
        shared, cids = self.store('shared')
        self.assertNotEqual(*cids)
        items = [(label, cid, manifest(self.root, f'shared-{label}', cid))
                 for label, cid in zip(('s43-E1', 's44-E1'), cids)]
        together = extract_many(config(shared, shared.root / '.working/all', self.registry, items),
                                device='cpu', workers=2, batch_windows=2)
        single, single_cids = self.store('single')
        self.assertEqual(cids, single_cids)
        for record, (label, cid, _) in zip(together, items):
            alone = extract_many(config(single, single.root / f'.working/{label}', self.registry,
                                        [(label, cid, manifest(self.root, f'single-{label}', cid))]),
                                 device='cpu', workers=1, batch_windows=2)[0]
            self.assertEqual(record['collection_id'], alone['collection_id'])
            recipe = shared.read('collections', record['collection_id'])['recipe']
            self.assertEqual(recipe['checkpoint_id'], cid)
            self.assertEqual(recipe['sampling']['protocol']['checkpoint_id'], cid)
            self.assertEqual(shared.read('collections', record['collection_id'])['parents'],
                             [{'kind': 'checkpoints', 'id': cid}])
            for name in ('units.json', 'windows.json'):
                self.assertEqual((Path(record['path']) / 'session-00000' / name).read_bytes(),
                                 (Path(alone['path']) / 'session-00000' / name).read_bytes())
            with h5py.File(Path(record['path']) / 'session-00000/embeddings.h5') as a, \
                    h5py.File(Path(alone['path']) / 'session-00000/embeddings.h5') as b:
                for key in ('unit_mean', 'observation_count'):
                    np.testing.assert_array_equal(a[key][:], b[key][:])
        with h5py.File(Path(together[0]['path']) / 'session-00000/embeddings.h5') as a, \
                h5py.File(Path(together[1]['path']) / 'session-00000/embeddings.h5') as b:
            self.assertFalse(np.array_equal(a['unit_mean'][:], b['unit_mean'][:]))

    def test_shared_preparation_refuses_inconsistent_inputs(self):
        store, cids = self.store('errors')
        work = store.root / '.working'
        cases = {
            'identical sampling domains': [('a', cids[0], manifest(self.root, 'a', cids[0])),
                                           ('b', cids[1], manifest(self.root, 'b', cids[1], ((0., 4.5),)))],
            'different checkpoint': [('a', cids[0], manifest(self.root, 'c', cids[1])),
                                     ('b', cids[1], manifest(self.root, 'd', cids[1]))],
            'requested twice': [('a', cids[0], manifest(self.root, 'e', cids[0])),
                                ('b', cids[0], manifest(self.root, 'f', cids[0]))],
        }
        for number, (message, items) in enumerate(cases.items()):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                extract_many(config(store, work / str(number), self.registry, items), device='cpu', workers=1)
        mixed = config(store, work / 'mixed', self.registry, cases['requested twice'][:1] +
                       [('b', cids[1], None)])
        with self.assertRaisesRegex(ValueError, 'one manifest for every checkpoint'):
            extract_many(mixed, device='cpu', workers=1)
        mixed['sampling_manifest'] = manifest(self.root, 'g', cids[0])
        mixed['checkpoints'][1]['sampling_manifest'] = manifest(self.root, 'h', cids[1])
        with self.assertRaisesRegex(ValueError, 'one manifest for every checkpoint'):
            extract_many(mixed, device='cpu', workers=1)


class FakeRegistry:
    def __init__(self, path):
        pass

    def spec(self, dataset):
        return {'domain': 'intervals/blocks/active'}

    def path(self, dataset, session):
        return session

    def describe(self, dataset, session):
        return {'rows': [{'unit_uid': f'{session}/{i}'} for i in range(2)], 'intervals': [(0., 200.)]}


def fake_trials(path, mode):
    return dict(session_id=path, subject_id='mouse-' + path, units=2, all_trials=10, all_rewarded=5,
                test_trials=4, test_rewarded=2, first_test_start=150., trial_metadata_sha256='trials-' + path)


def training(epoch=20, run='wl2b48dd', pretrain=('a', 'b', 'c')):
    return dict(completed_epochs=epoch, train_step=epoch * 448, run_id=run, config={'data_provenance': {
        'split_manifest': {'partitions': {'pretrain': [{'dataset_id': zen.DATASET, 'sessions': list(pretrain)}]}}}})


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.trainings = {'c43': training(), 'c44': training(run='6hd5z8tw'), 'c42': training(epoch=112, run='8zqz0ko7')}
        trainings, root = self.trainings, self.root

        class Store:
            def __init__(self, path='artifacts'):
                self.root = Path(path).resolve()

            def read(self, kind, cid, verify=True):
                return {'recipe': {'training': trainings[cid]}}

            def checkpoint_path(self, cid):
                return root / 'checkpoints' / cid / 'checkpoint.pt'

        self.patches = [patch.object(zen, 'ArtifactStore', Store), patch.object(zen, 'AllenRegistry', FakeRegistry),
                        patch.object(zen, 'reward_trials', fake_trials),
                        patch.object(zen, 'recording_splits', lambda: (SPLITS, HASHES))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def prepare(self, name, **overrides):
        config = dict(registry='registry.json', store=str(self.root / 'store'), reward_protocol='change_aligned',
                      work_directory=str(self.root / 'store/.working' / name))
        config.update(overrides)
        return zen.prepare_extraction(config)

    def items(self, *specs):
        return [dict(checkpoint_id=c, epoch=e, label=l, **extra) for c, e, l, extra in specs]

    def test_each_checkpoint_gets_its_own_protocol_over_shared_windows(self):
        extraction, summary = self.prepare('both', checkpoints=self.items(
            ('c43', 20, 'VB-s43-E20', dict(run_id='wl2b48dd', train_step=8960)),
            ('c44', 20, 'VB-s44-E20', dict(run_id='6hd5z8tw', train_step=8960))))
        self.assertNotIn('sampling_manifest', extraction)
        protocols = [json.loads(Path(c['sampling_manifest']).read_text()) for c in extraction['checkpoints']]
        self.assertEqual([p['checkpoint_id'] for p in protocols], ['c43', 'c44'])
        self.assertEqual([p['encoder_train_step'] for p in protocols], [8960, 8960])
        strip = [{k: v for k, v in p.items() if k not in ('checkpoint_id', 'encoder_train_step')} for p in protocols]
        self.assertEqual(strip[0], strip[1])
        test = next(s for s in protocols[0]['sessions'] if s['session_id'] == 'd')
        self.assertEqual((test['cutoff'], test['last_embedding_end'], test['embedding_windows']), (130., 130., 12))
        self.assertEqual(summary['decoder_recordings'], {'train': 2, 'val': 1, 'test': 1})
        self.assertEqual((summary['units'], summary['embedding_windows'], summary['neuron_window_observations']),
                         (8, 69, 138))
        self.assertEqual([c['run_id'] for c in summary['checkpoints']], ['wl2b48dd', '6hd5z8tw'])
        # The legacy single-checkpoint path writes the identical protocol, hence the same recipe.
        single, _ = self.prepare('single', checkpoint_id='c43', epoch=20, label='VB-s43-E20')
        self.assertEqual(json.loads(Path(single['sampling_manifest']).read_text()), protocols[0])
        self.assertTrue(single['sampling_manifest'].endswith('sampling_protocol.json'))

    def test_collisions_and_wrong_parents_are_refused(self):
        same_epoch = self.items(('c43', 20, 'VB-E20', {}), ('c44', 20, 'VB-E20', {}))
        cases = [
            ('label values', dict(checkpoints=same_epoch)),
            ('checkpoint_id values', dict(checkpoints=self.items(('c43', 20, 'x', {}), ('c43', 20, 'y', {})))),
            ('not both', dict(checkpoints=self.items(('c43', 20, 'x', {})), checkpoint_id='c43')),
            ('epoch does not match', dict(checkpoints=self.items(('c43', 10, 'x', {})))),
            ('different training run', dict(checkpoints=self.items(('c43', 20, 'x', dict(run_id='6hd5z8tw'))))),
            ('unexpected optimizer step', dict(checkpoints=self.items(('c43', 20, 'x', dict(train_step=20 * 447))))),
        ]
        for message, overrides in cases:
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.prepare(message.replace(' ', '-'), **overrides)
        self.trainings['c43'] = training(pretrain=('a', 'b', 'c', 'd'))
        with self.assertRaisesRegex(ValueError, 'exactly the 88'):
            self.prepare('split', checkpoint_id='c43', epoch=20, label='x')

    def collection(self, extraction, cid, protocol=None, parent=None):
        """Write a minimal published collection that matches (or deliberately breaks) the audit."""
        manifest_path = Path(next(c['sampling_manifest'] for c in extraction['checkpoints']
                                  if c['checkpoint_id'] == cid))
        if protocol is not None:
            manifest_path.write_text(json.dumps(protocol))
        protocol = json.loads(manifest_path.read_text())
        folder = self.root / 'collections' / f'{cid}-{len(list(self.root.glob("collections/*")))}'
        sessions = []
        for number, record in enumerate(protocol['sessions']):
            shard = folder / f'session-{number:05d}'
            shard.mkdir(parents=True)
            bounds = list(windows(record['intervals'], 20., 10., cover_end=True))
            (shard / 'windows.json').write_text(json.dumps([dict(index=i, start=a, end=b)
                                                            for i, (a, b) in enumerate(bounds)]))
            (shard / 'units.json').write_text(json.dumps(FakeRegistry(None).describe(None, record['session_id'])['rows']))
            with h5py.File(shard / 'embeddings.h5', 'w') as handle:
                handle['unit_mean'] = np.ones((2, 4), np.float32)
                handle['observation_count'] = np.full(2, len(bounds), np.int64)
            sessions.append(dict(session_id=record['session_id'], shard=shard.name))
        (folder / 'index.json').write_text(json.dumps({'sessions': sessions, 'dimension': 4}))
        manifest = {'recipe': {'checkpoint_id': cid, 'sampling': {'protocol': protocol}},
                    'parents': [{'kind': 'checkpoints', 'id': parent or cid}]}

        class Store:
            def __init__(self, path):
                pass

            def read(self, kind, artifact_id, verify=True):
                return manifest

            def path(self, kind, artifact_id):
                return folder

        return Store

    def verify(self, extraction, store):
        with patch.object(zen, 'ArtifactStore', store):
            return zen.verify_collection(extraction, 'collection')

    def test_verification_checks_lineage_protocol_parent_guard_and_splits(self):
        extraction, _ = self.prepare('verify', checkpoints=self.items(('c43', 20, 'a', {}), ('c44', 20, 'b', {})))
        result = self.verify(extraction, self.collection(extraction, 'c43'))
        self.assertEqual((result['neuron_window_observations'], result['minimum_test_gap_seconds']), (138, 20.))
        self.assertTrue(Path(extraction['work_directory'], 'verification', 'collection.json').exists())
        with self.assertRaisesRegex(ValueError, 'lineage'):
            self.verify(extraction, self.collection(extraction, 'c44', parent='c43'))
        protocol = json.loads(Path(extraction['checkpoints'][1]['sampling_manifest']).read_text())
        with self.assertRaisesRegex(ValueError, 'different encoder checkpoint'):
            self.verify(extraction, self.collection(extraction, 'c44', dict(protocol, checkpoint_id='c43')))
        leaked = json.loads(json.dumps(protocol))
        test = next(s for s in leaked['sessions'] if s['session_id'] == 'd')
        test['intervals'], test['embedding_windows'] = [[0., 140.]], 13
        with self.assertRaisesRegex(ValueError, 'Held-out activity'):
            self.verify(extraction, self.collection(extraction, 'c44', leaked))
        store = self.collection(extraction, 'c44', protocol)
        with patch.object(zen, 'recording_splits', lambda: (SPLITS, dict(HASHES, **{'test.txt': 'changed'}))):
            with self.assertRaisesRegex(ValueError, 'splits changed'):
                self.verify(extraction, store)


if __name__ == '__main__':
    # Extra arguments name related suites, e.g. test_multi_extract test_zen_vb_extraction.
    unittest.main(module=None, defaultTest='__main__')
