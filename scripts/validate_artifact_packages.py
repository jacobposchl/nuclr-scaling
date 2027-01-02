"""Bounded package validation; run only within a user-authorized CPU allocation.

Uses temporary synthetic bytes, never numerical workloads or scientific changes.
The tests/ tree is intentionally untouched.
"""

import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts.stage_transfer_packages import plan_transfer, stage_transfer
from src.artifacts import packages as pkg
from src.artifacts.store import ArtifactStore, file_digest
from src.artifacts.lifecycle import atomic_json


class PackageValidation(unittest.TestCase):
    scratch = None

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=self.scratch)
        self.root = Path(self.temp.name)
        self.store = ArtifactStore(self.root / 'source/artifacts')
        self.checkpoints = [self.checkpoint(e) for e in (5, 10)]
        self.collections = [self.collection(c, 'VB') for c in self.checkpoints]

    def tearDown(self):
        self.temp.cleanup()

    def artifact(self, kind, recipe, files, parents=()):
        identity = self.store.identity(kind, recipe)
        folder = self.store.path(kind, identity)
        folder.mkdir(parents=True)
        for relative, data in files.items():
            target = folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        atomic_json(folder / 'manifest.json', {
            'schema_version': 1, 'id': identity, 'kind': kind, 'recipe': recipe,
            'label': kind + '-' + identity[:8], 'created_at': 'fixture',
            'parents': list(parents), 'files': {r: file_digest(folder / r) for r in files}})
        return identity

    def checkpoint(self, epoch, legacy=False):
        payload = self.root / f'weights-{epoch}.pt'
        payload.write_bytes((f'synthetic weights {epoch}\n' * 20).encode())
        recipe = {'checkpoint_sha256': file_digest(payload), 'training': {
            'run_id': 'testrun1', 'completed_epochs': epoch, 'train_step': epoch * 100,
            'config': {'model': {'dim': 256}}}}
        reference = {'path': str(payload)} if legacy else {'path': 'checkpoint.pt', 'relative': True}
        files = {'reference.json': json.dumps(reference).encode()}
        if not legacy:
            files['checkpoint.pt'] = payload.read_bytes()
        return self.artifact('checkpoints', recipe, files)

    def collection(self, checkpoint, dataset):
        return self.artifact('collections', {'checkpoint_id': checkpoint, 'output': 'unit_mean',
            'selection': [{'dataset_id': dataset, 'session_id': '1'}], 'representation': 'encoder'},
            {'session-00000/embeddings.h5': b'synthetic embedding bytes', 'index.json': b'{}'},
            [{'kind': 'checkpoints', 'id': checkpoint}])

    def plan(self, **kwargs):
        return pkg.plan_package(self.store, ['testrun1'], **kwargs)

    def build(self, plan=None, copy=False):
        result = pkg.build_package(self.store, plan or self.plan(), 'fixture', copy=copy)
        return Path(result['path'])

    def test_complete_relocation_and_repeated_import(self):
        before = {c: (self.store.path('checkpoints', c) / 'manifest.json').read_bytes()
                  for c in self.checkpoints}
        plan = self.plan(products=['checkpoints', 'collections'], datasets=['VB'])
        source = self.build(plan)
        delivered = self.root / 'different-machine/inbox/package'
        shutil.copytree(source, delivered)
        self.assertEqual(pkg.verify_package(delivered)['artifacts'], 4)
        destination = ArtifactStore(self.root / 'different-machine/work/artifacts')
        first = pkg.import_package(destination, delivered, receipt_output=self.root / 'job')
        second = pkg.import_package(destination, delivered)
        self.assertEqual(len(first['imported']), 4)
        self.assertEqual(len(second['already_present']), 4)
        for identity in self.checkpoints:
            self.assertEqual((destination.path('checkpoints', identity) / 'manifest.json').read_bytes(), before[identity])
            destination.checkpoint_path(identity, verify=True)
        self.assertEqual(len(list(destination.list('checkpoints'))), 2)
        self.assertFalse((destination.root / 'catalog').exists())
        self.assertFalse((self.store.root / 'catalog').exists())
        self.assertTrue((self.root / 'job' / ('package-import-' + plan['package_id']) / 'import.json').is_file())

    def test_subset_final_and_missing_epoch(self):
        self.assertEqual([r['epoch'] for r in self.plan(epochs='final')['artifacts']], [10])
        self.assertEqual([r['epoch'] for r in self.plan(epochs='5')['artifacts']], [5])
        with self.assertRaisesRegex(ValueError, 'Missing requested'):
            self.plan(epochs='5,15')

    def test_ambiguous_collections_need_selection(self):
        self.collection(self.checkpoints[-1], 'VC')
        with self.assertRaisesRegex(ValueError, 'found 2'):
            self.plan(products=['collections'])
        self.assertEqual(len(self.plan(products=['collections'], datasets=['VB'])['artifacts']), 2)

    def test_embedding_only_keeps_parent_provenance_without_weights(self):
        plan = self.plan(products=['collections'], datasets=['VB'])
        folder = self.build(plan)
        self.assertEqual(len(plan['dependencies']), 2)
        self.assertFalse(any((folder / 'artifacts/checkpoints').glob('*/checkpoint.pt')))
        self.assertEqual(len(list((folder / 'provenance/checkpoints').glob('*/manifest.json'))), 2)

    def test_changed_source_does_not_produce_ready_package(self):
        plan = self.plan()
        path = self.store.path('checkpoints', self.checkpoints[0]) / 'checkpoint.pt'
        path.write_bytes(b'x' * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            self.build(plan)
        self.assertFalse(list((self.store.root / '.working/packages').glob('*')))

    def test_corrupt_received_file_and_missing_file_fail(self):
        source = self.build()
        received = self.root / 'received'
        shutil.copytree(source, received)
        path = received / 'artifacts/checkpoints' / self.checkpoints[0] / 'checkpoint.pt'
        path.write_bytes(b'x' * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            pkg.verify_package(received)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing'):
            pkg.verify_package(received)
        self.store.checkpoint_path(self.checkpoints[0], verify=True)

    def test_interrupted_build_is_recoverable(self):
        plan = self.plan()
        with patch.object(pkg, 'verify_package', side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.build(plan)
        self.assertFalse(list((self.store.root / '.working/packages').glob('*')))
        folder = self.build(plan)
        self.assertEqual(self.build(plan), folder)

    def test_hardlink_and_cross_device_copy(self):
        plan = self.plan()
        with patch.object(pkg.os, 'link', side_effect=OSError(errno.EXDEV, 'different device')):
            folder = self.build(plan)
        receipt = json.loads((folder / 'READY.json').read_text())
        self.assertEqual(receipt['storage']['copied'], len(plan['files']))
        self.assertEqual(receipt['storage']['hardlinked'], 0)
        linked = Path(pkg.build_package(self.store, plan, 'linked')['path'])
        relative = next(p for p in plan['files'] if p.endswith('/checkpoint.pt'))
        self.assertEqual((linked / relative).stat().st_ino, Path(plan['files'][relative]['source']).stat().st_ino)

    def test_import_conflict_does_not_overwrite(self):
        folder = self.build()
        destination = ArtifactStore(self.root / 'destination/artifacts')
        pkg.import_package(destination, folder)
        path = destination.path('checkpoints', self.checkpoints[0]) / 'checkpoint.pt'
        path.write_bytes(b'existing altered file')
        with self.assertRaises(ValueError):
            pkg.import_package(destination, folder)
        self.assertEqual(path.read_bytes(), b'existing altered file')

    def test_path_escape_and_symlink_rejected(self):
        with self.assertRaises(ValueError):
            pkg._inside(self.root, '../escape')
        folder = self.build()
        received = self.root / 'received'
        shutil.copytree(folder, received)
        path = received / 'artifacts/checkpoints' / self.checkpoints[0] / 'checkpoint.pt'
        path.unlink()
        path.symlink_to(self.store.path('checkpoints', self.checkpoints[0]) / 'checkpoint.pt')
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            pkg.verify_package(received)

    def test_legacy_reference_survives_source_removal(self):
        identity = self.checkpoint(15, legacy=True)
        folder = self.build(self.plan(epochs='15'))
        received = self.root / 'received'
        shutil.copytree(folder, received)
        (self.root / 'weights-15.pt').unlink()
        self.assertEqual(pkg.verify_package(received)['artifacts'], 1)
        destination = ArtifactStore(self.root / 'other/artifacts')
        pkg.import_package(destination, received)
        path = destination.checkpoint_path(identity, verify=True)
        self.assertTrue(path.is_relative_to(destination.root))

    def test_transfer_with_legacy_run_directory_and_pinned_epochs(self):
        original = self.root / 'old/checkpoints/061dk8lx/epoch_5.pt'
        original.parent.mkdir(parents=True)
        original.write_bytes(b'legacy')
        identity = self.artifact('checkpoints', {
            'checkpoint_sha256': file_digest(original), 'training': {'completed_epochs': 5}},
            {'reference.json': json.dumps({'path': str(original)}).encode()})
        legacy = self.collection(identity, 'VB')
        selection = {'datasets': ['VB'], 'output_mode': 'unit_mean', 'packages': [
            {'name': 'legacy', 'run_id': '061dk8lx', 'collections': {'5': legacy}},
            {'name': 'modern', 'run_id': 'testrun1',
             'collections': {'5': self.collections[0], '10': self.collections[1]}}]}
        parent = self.root / 'transfer'
        summary = stage_transfer(self.store, selection, self.root / 'plans', parent)
        self.assertEqual(len(list(parent.iterdir())), 2)
        self.assertEqual([r['artifacts'] for r in summary['packages'].values()], [2, 4])
        original.unlink()
        destination = ArtifactStore(self.root / 'received/artifacts')
        pkg.import_package(destination, summary['packages']['legacy']['path'])
        self.assertEqual(destination.checkpoint_path(identity).read_bytes(), b'legacy')
        self.assertNotIn('run_id', destination.read('checkpoints', identity)['recipe']['training'])

    def test_transfer_rejects_swapped_epochs(self):
        selection = {'datasets': ['VB'], 'output_mode': 'unit_mean', 'packages': [
            {'name': 'modern', 'run_id': 'testrun1',
             'collections': {'5': self.collections[1], '10': self.collections[0]}}]}
        with self.assertRaisesRegex(ValueError, 'Unexpected epoch mapping'):
            plan_transfer(self.store, selection)

    def test_package_metadata_and_identity_tampering(self):
        folder = self.build()
        received = self.root / 'received'
        shutil.copytree(folder, received)
        path = received / 'package.json'
        record = json.loads(path.read_text())
        record['payload_bytes'] += 1
        atomic_json(path, record)
        with self.assertRaisesRegex(ValueError, 'identity'):
            pkg.verify_package(received)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run within an explicitly authorized Slurm allocation')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    PackageValidation.scratch = output
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PackageValidation))
    atomic_json(output / 'validation.json', {'state': 'passed' if result.wasSuccessful() else 'failed',
        'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'job_id': os.environ['SLURM_JOB_ID']})
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
