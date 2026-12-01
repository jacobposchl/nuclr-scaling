import unittest
from scripts.analyze_42m_epochs import EPOCHS, VARIANTS, validate_checkpoint_set


class EpochSelectionTests(unittest.TestCase):
    def test_full_retained_checkpoint_grid(self):
        entries = [dict(variant=v, epoch=e) for v in VARIANTS for e in EPOCHS]
        validate_checkpoint_set(entries)
        with self.assertRaises(ValueError):
            validate_checkpoint_set(entries[:-1])
        with self.assertRaises(ValueError):
            validate_checkpoint_set(entries+[entries[0]])
        with self.assertRaises(ValueError):
            validate_checkpoint_set(entries[:-1]+[dict(variant=VARIANTS[-1], epoch=29)])

    def test_preflight_requires_both_models_at_e10(self):
        entries = [dict(variant=v, epoch=10) for v in VARIANTS]
        validate_checkpoint_set(entries, (10,))
        with self.assertRaises(ValueError):
            validate_checkpoint_set(entries[:1], (10,))

    def test_region_probe_retains_non_e10_epochs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import numpy as np
        from scripts.compare_e10_visual_regions import REGIONS, evaluate
        rows = [dict(unit_uid=f'{a}-{r}-{u}', subject_uid=f'animal-{a}', brain_region=r, firing_rate_hz=1.)
                for a in range(12) for r in REGIONS for u in range(5)]
        x = np.eye(6)[[REGIONS.index(r['brain_region']) for r in rows]]
        x = x + np.random.default_rng(42).normal(0, .01, x.shape)
        entries = [dict(model=f'test-E{epoch}', epoch=epoch, recipe={}, collection_id=str(epoch)) for epoch in (5, 30)]
        with TemporaryDirectory() as temporary, \
                patch('scripts.compare_e10_visual_regions.read_dataset', return_value=(rows, x, [], [])), \
                patch('src.artifacts.brain_region_decoding.beryl_gray_mapping', return_value=dict(zip(REGIONS, REGIONS))):
            result = evaluate((temporary, entries, 'test', '', str(Path(temporary)/'output')))
        self.assertEqual([r['epoch'] for r in result['metrics']], [5, 30])
        self.assertEqual([r['balanced_accuracy'] for r in result['metrics']], [1., 1.])


if __name__ == '__main__':
    unittest.main()
