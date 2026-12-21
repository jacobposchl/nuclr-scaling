"""Seed extraction checks and the pinned 12-wavelength CCF grid for paired VB reward fits."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_zen_vb_seeds as seeds
from scripts.validate_zen_decoder import wavelength_override

GRID = [32000., 16000., 8000., 4000., 2000., 1000., 500., 250., 125., 62.5, 31.25, 15.625]
PROJECT = Path(__file__).resolve().parents[1]


class Package:
    def __init__(self, trainings):
        self.trainings = trainings

    def checkpoint_path(self, cid):
        return Path(cid)

    def read(self, kind, cid, verify=True):
        return {'recipe': {'training': self.trainings[cid]}}


def training(run, epoch, step):
    return dict(run_id=run, completed_epochs=epoch, train_step=step,
                config={'data_provenance': {'split_manifest': {'partitions': {}}}})


class SeedExtractionTests(unittest.TestCase):
    def test_package_checkpoints_must_match_run_epoch_and_schedule(self):
        item = dict(run_id='wl2b48dd', epoch=20, checkpoint_id='c', label='s43-E20')
        with patch.object(seeds, 'recording_splits', lambda: ({}, {})), \
                patch.object(seeds, 'check_encoder_split', lambda *a, **k: None):
            seeds.check_package(Package({'c': training('wl2b48dd', 20, 8960)}), [item], 448)
            self.assertEqual(item['train_step'], 8960)
            for wrong in (training('6hd5z8tw', 20, 8960), training('wl2b48dd', 10, 8960),
                          training('wl2b48dd', 20, 20 * 3658)):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'Unexpected checkpoint'):
                    seeds.check_package(Package({'c': wrong}), [dict(item)], 448)

    def test_labels_are_unique_per_seed_and_epoch(self):
        self.assertNotEqual(seeds.label(43, 20), seeds.label(44, 20))
        self.assertIn('s43-E20', seeds.label(43, 20))

    def test_duplicate_seed_epoch_is_refused_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = type('Args', (), dict(artifact_root=Path(tmp), package=Path(tmp), root=Path(tmp) / 'run',
                                         checkpoint=[('43', 'wl2b48dd', '20', 'a'), ('43', 'wl2b48dd', '20', 'b')]))
            with self.assertRaisesRegex(ValueError, 'distinct seed/epoch'):
                seeds.extract(args)
            self.assertFalse((Path(tmp) / 'run').exists())


class ReusedBaselineTests(unittest.TestCase):
    def layout(self, root, **changes):
        import json
        import yaml
        analysis = 'a' * 64
        results = root / 'analyses' / analysis
        results.mkdir(parents=True)
        folder = root / 'e5'
        folder.mkdir()
        (folder / 'exit_code').write_text('0\n')
        (folder / 'published_results.json').write_text(json.dumps(dict(id=analysis, path=str(results), run_id='r1')))
        config = dict(seed=42, batch_size=128, num_workers=25, persistent_workers=True, zen_reference_behavior=True,
                      task='reward', ccf=None, unit_encoder={'collection_id': 'c' * 64},
                      dataset={'reward_protocol': 'change_aligned', 'context_window': .8})
        config.update(changes.pop('config', {}))
        (results / 'config.yaml').write_text(yaml.safe_dump(config))
        (results / 'embeddings.json').write_text(json.dumps({'recipe': {'checkpoint_id': 'k'}}))
        (results / 'protocol.json').write_text(json.dumps({'recording_counts': {'train': 73, 'val': 15, 'test': 15}}))
        (results / 'best.json').write_text(json.dumps(dict(best_epoch_1based=8, best_val_metric=.87,
                                                           best_test_metric=.77)))
        training = dict(run_id='8zqz0ko7', completed_epochs=5, train_step=2240)
        training.update(changes.pop('training', {}))

        class Store:
            def path(self, kind, artifact_id):
                return root / kind / artifact_id

            def read(self, kind, artifact_id, verify=True):
                if kind == 'checkpoints':
                    return {'recipe': {'training': training}}
                if kind == 'collections':
                    return {'recipe': {'sampling': {'protocol': {'checkpoint_id': 'k', 'guard_seconds': 20.}}}}
                return {}

        return Store(), folder

    def test_only_matching_reference_fits_are_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, folder = self.layout(Path(tmp))
            entry = seeds.reused_baseline(store, 42, '8zqz0ko7', 5, folder)
            self.assertEqual((entry['train_step'], entry['collection_id']), (2240, 'c' * 64))
            self.assertEqual(entry['reused_no_ccf']['test_balanced_accuracy'], .77)
        for changes in (dict(config={'ccf': {'artifact_id': 'x'}}), dict(config={'seed': 43}),
                        dict(training={'run_id': 'wl2b48dd'}), dict(training={'completed_epochs': 10})):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as tmp:
                store, folder = self.layout(Path(tmp), **changes)
                with self.assertRaisesRegex(ValueError, 'reference settings'):
                    seeds.reused_baseline(store, 42, '8zqz0ko7', 5, folder)


class WavelengthGridTests(unittest.TestCase):
    def compose(self, name, overrides):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(version_base='1.2', config_dir=str(PROJECT / 'configs')):
            return OmegaConf.to_container(compose(config_name=name, overrides=overrides), resolve=True)

    def test_pinned_grid_resolves_exactly_and_pairs_with_baseline(self):
        from src.decoding.ccf import verify_ccf_baseline
        shared = ['unit_encoder=zen_vb_collection', f"unit_encoder.collection_id={'a' * 64}",
                  'data_root=/data', 'artifact_root=/artifacts', 'output_dir=/out', 'seed=42', 'batch_size=128',
                  'micro_batch_size=null', 'num_workers=25', 'persistent_workers=true',
                  'zen_reference_behavior=true', 'dataset.reward_protocol=change_aligned',
                  'dataset.context_window=0.8', 'disable_pbar=true', 'progress_every_n_batches=10',
                  'ckpt.every_n_epochs=null', 'ckpt.publish_best=false']
        baseline = self.compose('train_zen_vb', shared)
        default = self.compose('train_zen_vb_ccf', ['task=reward', f"ccf.artifact_id={'b' * 64}", *shared])
        self.assertEqual(len(default['decoder']['ccf_wavelengths_um']), 7)
        pinned = self.compose('train_zen_vb_ccf', ['task=reward', f"ccf.artifact_id={'b' * 64}", *shared,
                                                   wavelength_override(GRID)])
        self.assertEqual([float(w) for w in pinned['decoder']['ccf_wavelengths_um']], GRID)
        self.assertEqual(baseline['task'], 'reward')
        verify_ccf_baseline(baseline, pinned)

    def test_invalid_grids_are_rejected(self):
        for grid in ([], [1000., 1000.], [0., 500.], [-1.]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                wavelength_override(grid)
        self.assertIn('15.625', wavelength_override(GRID))


if __name__ == '__main__':
    unittest.main(module=None, defaultTest='__main__')
