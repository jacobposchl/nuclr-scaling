"""Session scheduling must preserve serial outputs, splits, and complete coverage."""

import json
from pathlib import Path
import tempfile
import time
import unittest

import h5py
import numpy as np
import torch

from test_artifacts import checkpoint, fixture
from src.artifacts.multi_extract import extract_many
from src.artifacts.parallel_extract import extract_many_parallel, merge_workers


class ParallelExtractionTests(unittest.TestCase):
    def test_shared_queue_matches_serial_and_rejects_incomplete_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, registry_path = fixture(root)
            path = root/'test.pt'
            checkpoint(path)
            raw = torch.load(path, weights_only=False)
            raw['epoch'] = 0
            torch.save(raw, path)
            config = dict(registry=str(registry_path), store=str(root/'artifacts'),
                work_directory=str(root/'parallel'), output='both',
                datasets=[dict(dataset_id='behavior', sessions=['1'], split='pretrain'),
                          dict(dataset_id='behavior', sessions=['2'], split='eval'),
                          dict(dataset_id='coding', sessions=['3', '4'], split='pretrain')],
                checkpoints=[dict(label='test', family='NuCLR', epoch=1,
                                  rate_separation=False, path=str(path))])
            parallel = extract_many_parallel(config, device='cpu', gpu_count=2,
                                             workers=1, batch_windows=3, max_batch_units=12)
            serial = extract_many(dict(config, work_directory=str(root/'serial')),
                                  device='cpu', workers=1, batch_windows=3, max_batch_units=12)
            self.assertEqual(parallel, serial)
            cid = parallel[0]['collection_id']
            for number in range(4):
                shard = f'session-{number:05d}'
                for name in ('units.json', 'windows.json'):
                    self.assertEqual((root/'parallel'/cid/shard/name).read_bytes(),
                                     (root/'serial'/cid/shard/name).read_bytes())
                with h5py.File(root/'parallel'/cid/shard/'embeddings.h5') as actual, \
                        h5py.File(root/'serial'/cid/shard/'embeddings.h5') as expected:
                    for key in expected:
                        np.testing.assert_array_equal(actual[key][:], expected[key][:])
            payload = root/'parallel'/cid/'session-00000'/'embeddings.h5'
            mtime = payload.stat().st_mtime_ns
            self.assertEqual(extract_many_parallel(config, device='cpu', gpu_count=2,
                             workers=1, batch_windows=3, max_batch_units=12), parallel)
            self.assertEqual(payload.stat().st_mtime_ns, mtime)
            worker_roots = [root/'parallel'/'workers'/str(i) for i in range(2)]
            owner = next(p for p in worker_roots
                         if json.loads((p/'completed.json').read_text())['entries'][0]['summary'])
            marker = owner/'completed.json'
            record = json.loads(marker.read_text())
            summary = record['entries'][0]['summary'].pop()
            marker.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'Missing sessions'):
                merge_workers(config, worker_roots, time.monotonic())
            record['entries'][0]['summary'].extend([summary, summary])
            marker.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                merge_workers(config, worker_roots, time.monotonic())


if __name__ == '__main__':
    unittest.main()
