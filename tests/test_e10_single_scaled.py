import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from scripts.compare_e10_single_scaled import MODELS, dataset_recipe
from scripts.compare_e10_visual_regions import REGIONS, evaluate
from src.artifacts.store import ArtifactStore, write_json


class SingleScaledTests(unittest.TestCase):
    def test_dataset_scope_allows_extra_datasets_but_preserves_windows_and_sources(self):
        recipe = dict(window={'duration_seconds': 20}, population='all', representation='encoder',
                      normalization='none', device='cuda', dtype='bfloat16', batch_windows=32,
                      max_batch_units=45000, implementation={'version': 1},
                      selection=[{'dataset_id': 'vb', 'session_id': '1'}],
                      sources=[{'dataset_id': 'vb', 'fingerprint': 'abc'}])
        multi = copy.deepcopy(recipe)
        multi['selection'].append({'dataset_id': 'vc', 'session_id': '2'})
        multi['sources'].append({'dataset_id': 'vc', 'fingerprint': 'def'})
        self.assertEqual(dataset_recipe(recipe, 'vb'), dataset_recipe(multi, 'vb'))
        multi['sources'][0]['fingerprint'] = 'changed'
        self.assertNotEqual(dataset_recipe(recipe, 'vb'), dataset_recipe(multi, 'vb'))
        with self.assertRaises(ValueError):
            dataset_recipe(recipe, 'ibl')

    def test_four_models_exclude_both_rd_rate_coordinates_and_pair_all_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ArtifactStore(root / 'artifacts')
            rows = [dict(unit_uid=f'{animal}-{region}-{unit}', subject_uid=f'animal-{animal}',
                         dataset_id='test', session_id='session', brain_region=region, firing_rate_hz=1., split='all')
                    for animal in range(12) for region in REGIONS for unit in range(5)]
            rng = np.random.default_rng(8)
            x = np.eye(6)[[REGIONS.index(r['brain_region']) for r in rows]] + rng.normal(0, .01, (len(rows), 6))
            entries = []
            for i, model in enumerate(MODELS):
                is_rd = model.startswith('NuCLR-RD')
                values = np.column_stack((rng.normal(size=len(rows)), x)) if is_rd else x
                recipe = {'test_model': i}
                if is_rd:
                    recipe['embedding_layout'] = dict(rate_coordinate=0, content_coordinates=list(range(1, 7)))
                with store.build('collections', recipe) as (stage, aid):
                    shard = stage / 'session-00000'
                    shard.mkdir()
                    write_json(shard / 'units.json', rows)
                    write_json(shard / 'windows.json', [dict(index=0, start=0, end=20)])
                    with h5py.File(shard / 'embeddings.h5', 'w') as handle:
                        handle['unit_mean'] = values
                        handle['observation_count'] = np.ones(len(rows), dtype=np.int64)
                    write_json(stage / 'index.json', dict(dimension=values.shape[1], sessions=[dict(
                        dataset_id='test', session_id='session', shard='session-00000', units=len(rows), windows=1)]))
                entries.append(dict(collection_id=aid, recipe=recipe, model=model))
            with patch('src.artifacts.brain_region_decoding.beryl_gray_mapping', return_value=dict(zip(REGIONS, REGIONS))):
                result = evaluate((str(store.root), entries, 'test', '', str(root / 'result')))
            self.assertEqual(len(result['metrics']), 4)
            self.assertEqual(len(result['differences']), 6)
            for metric in result['metrics']:
                self.assertEqual(metric['dimensions'], 6)
                self.assertEqual(metric['balanced_accuracy'], 1.)
            with np.load(root / 'result' / 'predictions.npz') as saved:
                self.assertEqual(list(saved['model_names']), list(MODELS))
                for i in range(4):
                    np.testing.assert_array_equal(saved[f'model_{i}_predictions'], saved['labels'])


if __name__ == '__main__':
    unittest.main()
