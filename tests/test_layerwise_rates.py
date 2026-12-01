import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.analyze_layerwise_rates import LAYERS, evaluate
from scripts.plot_rate_encoding_epochs import rate_probe
from src.artifacts.store import ArtifactStore, write_json


class LayerwiseRateTests(unittest.TestCase):
    def test_saved_cohort_folds_and_output_predictions(self):
        rng = np.random.default_rng(91)
        groups = np.repeat([f'animal-{i}' for i in range(10)], 8)
        rates = rng.uniform(0, 20, len(groups))
        ids = np.array([f'unit-{i}' for i in range(len(groups))])
        x = np.column_stack([rates, rng.normal(size=(len(groups), 3))]).astype(np.float32)
        original = rate_probe(x, rates, groups)
        dataset = 'allen_visual_behavior'
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(Path(directory) / 'artifacts')
            with store.build('analyses', dict(operation='test_source')) as (stage, source_id):
                (stage / 'NuCLR-E30').mkdir()
                np.savez(stage / 'NuCLR-E30' / f'{dataset}_probes.npz', unit_uid=ids, animal=groups,
                         rates=rates, **{f'full_{key}': value for key, value in original.items()})
            with store.build('collections', dict(operation='test_layers')) as (stage, collection_id):
                shard = stage / 'session-00000'
                shard.mkdir()
                write_json(shard / 'units.json', [dict(unit_uid=str(uid), subject_uid=str(group),
                    firing_rate_hz=float(rate), dataset_id=dataset) for uid, group, rate in zip(ids, groups, rates)])
                write_json(shard / 'windows.json', [dict(start=0, end=20)])
                np.savez(shard / 'layer_means.npz', **{name: x for name in LAYERS})
                write_json(stage / 'index.json', dict(layers={name: 4 for name in LAYERS},
                    sessions=[dict(dataset_id=dataset, shard=shard.name, units=len(groups), windows=1)]))
            output = Path(directory) / 'analysis'
            result = evaluate((str(store.root), source_id, dict(label='NuCLR-E30', collection_id=collection_id),
                               dataset, str(output)))
            self.assertEqual(len(result['metrics']), 2*len(LAYERS))
            self.assertTrue(all(r['r2'] > .999999 for r in result['metrics'] if r['target'] == 'raw_hz'))
            with np.load(output / 'output_probe.npz') as saved:
                np.testing.assert_array_equal(saved['folds'], original['folds'])
                np.testing.assert_array_equal(saved['predictions'], original['predictions'])
            self.assertEqual(json.loads((output / 'index.json').read_text())['dataset'], dataset)


if __name__ == '__main__':
    unittest.main()
