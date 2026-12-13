import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from src.artifacts.encoder_similarity import (
    atlas_cohort_mapping, center_groups, distance_comparison, linear_cka, matched_embeddings,
    residualize, shuffle_comparison, visual_area,
)
from src.artifacts.store import ArtifactStore


class EncoderSimilarityTests(unittest.TestCase):
    def test_rotation_translation_and_uniform_scale_preserve_similarity(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 8))
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        y = 3 * x @ rotation + rng.normal(size=8)
        self.assertAlmostEqual(linear_cka(x, y), 1.)
        _, rho = distance_comparison(x, y, 200, rng)
        self.assertAlmostEqual(rho, 1.)
        control = shuffle_comparison(x, y, np.zeros(len(x)), 5, rng)
        self.assertLess(control['shuffle_max'], .4)

    def test_group_offsets_and_rate_trends_are_removed(self):
        rng = np.random.default_rng(12)
        groups = np.repeat(np.arange(4), 30)
        rates = rng.uniform(0, 10, len(groups))
        log_rate = np.log1p(rates)
        values = rng.normal(size=(4, 3))[groups] + log_rate[:, None] ** 3 * np.arange(1, 4)
        np.testing.assert_allclose(residualize(values, groups, rates), 0., atol=1e-12)
        centered = center_groups(values, groups)
        for group in range(4):
            np.testing.assert_allclose(centered[groups == group].mean(axis=0), 0., atol=1e-12)

    def test_constant_embeddings_fail_instead_of_reporting_similarity(self):
        with self.assertRaisesRegex(ValueError, 'constant'):
            linear_cka(np.ones((10, 3)), np.eye(10))

    def test_visual_definition_keeps_association_areas_and_excludes_visceral(self):
        self.assertEqual(visual_area('VISrl2/3'), 'VISrl')
        self.assertEqual(visual_area('VISa6b'), 'VISa')
        self.assertIsNone(visual_area('VISC5'))
        self.assertIsNone(visual_area('CA1'))

    def test_same_shape_is_insufficient_when_neuron_ids_or_windows_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            ids = []
            for version in ('reference', 'matched', 'wrong_id', 'wrong_windows', 'wide', 'wrong_recipe'):
                with store.build('collections', {'checkpoint_id': version,
                        'window': 21 if version == 'wrong_recipe' else 20}) as (root, cid):
                    ids.append(cid)
                    shard = root / 'session-00000'
                    shard.mkdir()
                    rows = [dict(unit_uid=f'unit-{i}', session_id='recording',
                                 dataset_id='ibl_brain_wide_bench_2026',
                                 brain_region='VISp5', firing_rate_hz=1.) for i in range(3)]
                    if version == 'wrong_id':
                        rows[0]['unit_uid'] = 'different-unit'
                    (shard / 'units.json').write_text(json.dumps(rows))
                    bounds = [[20, 40]] if version == 'wrong_windows' else [[0, 20]]
                    (shard / 'windows.json').write_text(json.dumps(bounds))
                    values = np.concatenate([np.eye(3), 2 * np.eye(3)], axis=1) if version == 'wide' else np.eye(3)
                    (root / 'index.json').write_text(json.dumps(dict(dimension=values.shape[1], sessions=[dict(
                        dataset_id='ibl_brain_wide_bench_2026', session_id='recording',
                        shard='session-00000', units=3, windows=1)])))
                    with h5py.File(shard / 'embeddings.h5', 'w') as handle:
                        handle['unit_mean'] = values
                        handle['observation_count'] = np.ones(3)
            values, rows, _ = matched_embeddings(store, ids[:2])
            self.assertEqual(len(rows), 3)
            np.testing.assert_array_equal(values[0], values[1])
            for candidate in ids[2:4]:
                with self.assertRaisesRegex(ValueError, 'Neuron identities'):
                    matched_embeddings(store, [ids[0], candidate])
            values, rows, _ = matched_embeddings(store, [ids[0], ids[1], ids[4]])
            self.assertEqual([v.shape for v in values], [(3, 3), (3, 3), (3, 6)])
            self.assertAlmostEqual(linear_cka(values[0], values[2]), 1.)
            with self.assertRaisesRegex(ValueError, 'inputs or inference settings'):
                matched_embeddings(store, [ids[0], ids[1], ids[5]])

    def test_nonvisual_cohorts_follow_atlas_and_do_not_strip_region_numbers(self):
        atlas = Path(__file__).resolve().parents[1] / 'results/cache/ibl_atlas_regions/allen_structure_tree.csv'
        cortex = atlas_cohort_mapping(atlas, 'nonvisual_cortex')
        other = atlas_cohort_mapping(atlas, 'other_cortex')
        subcortical = atlas_cohort_mapping(atlas, 'subcortical')
        self.assertEqual(cortex['MOp5'], 'MOp')
        self.assertEqual(cortex['SSp-bfd2/3'], 'SSp-bfd')
        self.assertEqual(cortex['VISC5'], 'VISC')
        self.assertEqual(other['CA1'], 'CA1')
        self.assertEqual(subcortical['CENT2'], 'CENT2')
        self.assertEqual(subcortical['CP'], 'CP')
        for label in cortex:
            self.assertLessEqual(sum(m[label] is not None for m in (cortex, other, subcortical)), 1)
        for mapping in (cortex, other, subcortical):
            for label in ('VISp5', 'VISrl2/3', 'root', 'void', 'cc'):
                self.assertIsNone(mapping[label])

    def test_vb_selection_excludes_ibl_and_all_regions_keeps_nonvisual_neurons(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ArtifactStore(directory)
            ids = []
            for version in ('vb_encoder', 'vc_encoder'):
                with store.build('collections', {'checkpoint_id': version, 'window': 20}) as (root, cid):
                    ids.append(cid)
                    sessions = []
                    for dataset, offset in [('allen_visual_behavior', 0), ('ibl_brain_wide_bench_2026', 100)]:
                        shard = root / dataset
                        shard.mkdir()
                        rows = [dict(unit_uid=f'{dataset}/{i}', session_id=dataset, dataset_id=dataset,
                                     brain_region=region, firing_rate_hz=rate)
                                for i, (region, rate) in enumerate(zip(
                                    ('VISp5', 'CA1', 'root', 'VISp5'), (1., 2., 1., 0.)))]
                        (shard / 'units.json').write_text(json.dumps(rows))
                        (shard / 'windows.json').write_text(json.dumps([[0, 20]]))
                        with h5py.File(shard / 'embeddings.h5', 'w') as handle:
                            handle['unit_mean'] = np.arange(12).reshape(4, 3) + offset
                            handle['observation_count'] = np.ones(4)
                        sessions.append(dict(dataset_id=dataset, session_id=dataset,
                                             shard=dataset, units=4, windows=1))
                    (root / 'index.json').write_text(json.dumps(dict(dimension=3, sessions=sessions)))
            matrices, rows, _ = matched_embeddings(store, ids, dataset_id='allen_visual_behavior', all_regions=True)
            self.assertEqual([r['area'] for r in rows], ['VISp5', 'CA1', 'root'])
            self.assertTrue(all(r['dataset_id'] == 'allen_visual_behavior' for r in rows))
            np.testing.assert_array_equal(matrices[0], np.arange(9).reshape(3, 3))
            np.testing.assert_array_equal(matrices[0], matrices[1])
            visual, rows, _ = matched_embeddings(store, ids, dataset_id='allen_visual_behavior')
            self.assertEqual([r['area'] for r in rows], ['VISp'])
            np.testing.assert_array_equal(visual[0], [[0, 1, 2]])
            ibl, rows, _ = matched_embeddings(store, ids)
            self.assertEqual(rows[0]['dataset_id'], 'ibl_brain_wide_bench_2026')
            np.testing.assert_array_equal(ibl[0], [[100, 101, 102]])


if __name__ == '__main__':
    unittest.main()
