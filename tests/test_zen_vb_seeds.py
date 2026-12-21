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
