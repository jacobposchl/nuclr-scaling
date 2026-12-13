"""Parallel extraction must preserve window boundaries, metadata and resumability."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from test_artifacts import fixture, checkpoint
from src.artifacts.collections import extract
from src.artifacts.multi_extract import extract_many
from src.artifacts.store import ArtifactStore
from src.models.unit_encoders.nuclr import NuCLR


def test_parallel_shared_inputs_match_reference_and_resume(tmp_path):
    registry, registry_path = fixture(tmp_path)
    base = tmp_path/'base.pt'
    checkpoint(base)
    raw = torch.load(base, weights_only=False)
    raw['epoch'] = 0
    torch.save(raw, base)
    cfg = OmegaConf.to_container(raw['cfg']['model'])
    cfg['rate_separation'] = True
    rate = tmp_path/'rd.pt'
    torch.save({'epoch': 0, 'cfg': OmegaConf.create({'model': cfg}),
                'model_state_dict': NuCLR(**cfg).state_dict()}, rate)
    config = dict(output='both', registry=str(registry_path), store=str(tmp_path/'artifacts'),
        work_directory=str(tmp_path/'artifacts'/'work'),
        datasets=[dict(dataset_id='behavior', sessions=['1']), dict(dataset_id='coding', sessions=['3'])],
        checkpoints=[dict(label=name, family=name, epoch=1, rate_separation=rd, path=str(path))
                     for name, rd, path in [('base', False, base), ('rate', True, rate)]])
    produced = extract_many(config, device='cpu', workers=2, batch_windows=3)
    store = ArtifactStore(config['store'])
    for record in produced:
        manifest = store.read('collections', record['collection_id'])
        reference = extract(store, manifest['recipe']['checkpoint_id'], registry,
                            dict(datasets=config['datasets'], output='both'))
        parallel_root = Path(record['path'])
        reference_root = store.path('collections', reference)
        assert json.loads((parallel_root/'index.json').read_text()) == json.loads((reference_root/'index.json').read_text())
        for session in ('session-00000', 'session-00001'):
            for name in ('units.json', 'windows.json'):
                assert json.loads((parallel_root/session/name).read_text()) == json.loads((reference_root/session/name).read_text())
            with h5py.File(parallel_root/session/'embeddings.h5') as actual, \
                    h5py.File(reference_root/session/'embeddings.h5') as expected:
                for key in ('windows', 'unit_mean', 'window_firing_rate_hz', 'observation_count'):
                    np.testing.assert_allclose(actual[key][:], expected[key][:], rtol=1e-5, atol=1e-5)
        if record['label'] == 'rate':
            assert manifest['recipe']['embedding_layout']['rate_coordinate'] == 0
    payload = Path(config['work_directory'])/produced[0]['collection_id']/'session-00000'/'embeddings.h5'
    mtime = payload.stat().st_mtime_ns
    assert extract_many(config, device='cpu', workers=2, batch_windows=3) == produced
    assert payload.stat().st_mtime_ns == mtime
    # Mean-only output must retain the exact same reduction and observations,
    # with no window-sized datasets, for both baseline and rate-separated models.
    mean_config = dict(config, work_directory=str(tmp_path/'means'))
    del mean_config['output']  # Streaming means are the production default.
    means = extract_many(mean_config, device='cpu', workers=2, batch_windows=3)
    for full, mean in zip(produced, means):
        assert store.read('collections', mean['collection_id'])['recipe']['output'] == 'unit_mean'
        for session in ('session-00000', 'session-00001'):
            for name in ('units.json', 'windows.json'):
                assert (Path(full['path'])/session/name).read_bytes() == (Path(mean['path'])/session/name).read_bytes()
            with h5py.File(Path(full['path'])/session/'embeddings.h5') as expected, \
                    h5py.File(Path(mean['path'])/session/'embeddings.h5') as actual:
                assert set(actual) == {'unit_mean', 'observation_count'}
                for key in actual:
                    np.testing.assert_array_equal(actual[key][:], expected[key][:])
    assert extract_many(mean_config, device='cpu', workers=2, batch_windows=3) == means
    with payload.open('ab') as handle:
        handle.write(b'corruption')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'Corrupt resumable shard'):
        extract_many(config, device='cpu', workers=2, batch_windows=3)


def test_overlapping_windows_use_only_the_audited_domain(tmp_path):
    registry, registry_path = fixture(tmp_path)
    path = tmp_path/'base.pt'
    checkpoint(path)
    raw = torch.load(path, weights_only=False)
    raw['epoch'] = 0
    torch.save(raw, path)
    sampling = tmp_path/'sampling.json'
    sampling.write_text(json.dumps({'sessions': [dict(dataset_id='behavior', session_id='1',
                                                     intervals=[[0., 5.5]])]}))
    config = dict(registry=str(registry_path), store=str(tmp_path/'artifacts'),
        work_directory=str(tmp_path/'artifacts/work'), sampling_manifest=str(sampling),
        step_seconds=1., cover_interval_end=True, datasets=[dict(dataset_id='behavior', sessions=['1'])],
        checkpoints=[dict(label='base', family='NuCLR', epoch=1, rate_separation=False, path=str(path))])
    result = extract_many(config, device='cpu', workers=1, batch_windows=2)[0]
    root = Path(result['path'])
    bounds = json.loads((root/'session-00000/windows.json').read_text())
    assert [(w['start'], w['end']) for w in bounds] == [(0., 2.), (1., 3.), (2., 4.), (3., 5.), (3.5, 5.5)]
    with h5py.File(root/'session-00000/embeddings.h5') as f:
        np.testing.assert_array_equal(f['observation_count'][:], np.full(4, 5))
    store = ArtifactStore(config['store'])
    manifest = store.read('collections', result['collection_id'])
    assert manifest['recipe']['window']['step_seconds'] == 1.
    assert manifest['recipe']['sampling']['protocol']['sessions'][0]['intervals'] == [[0., 5.5]]


class MultiExtractionTests(unittest.TestCase):
    def test_shared_inputs_reference_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            test_parallel_shared_inputs_match_reference_and_resume(Path(directory))

    def test_guarded_overlapping_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            test_overlapping_windows_use_only_the_audited_domain(Path(directory))
