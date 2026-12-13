"""Filtered reward windows and extraction boundaries must agree before inference."""

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from src.artifacts.multi_extract import sampling_domains
from src.artifacts.zen_vb_extraction import reward_trials
from src.datasets.allen_sessions import windows


class ZenVBExtractionTests(unittest.TestCase):
    def reward_file(self, root):
        path = Path(root) / '1.h5'
        changes = np.arange(100., 300., 20.)
        hit = np.arange(10) % 2 == 0
        retained = np.array([0, 2, 3, 5, 6, 7, 9])
        with h5py.File(path, 'w') as f:
            f.create_group('session').attrs['id'] = '1'
            f.create_group('subject').attrs['id'] = 'mouse1'
            f['units/id'] = [1, 2]
            f['spikes/domain/start'], f['spikes/domain/end'] = [0.], [400.]
            f['intervals/blocks/active/start'], f['intervals/blocks/active/end'] = [0.], [400.]
            f['behavior/trials/change_time'] = changes
            f['behavior/trials/reward_time'] = np.where(hit, changes + .4, np.nan)
            for key in ('is_change', 'go'):
                f['behavior/trials/' + key] = np.ones(10, bool)
            for key, index in [('catch', 1), ('auto_rewarded', 4), ('aborted', 8)]:
                mask = np.zeros(10, bool)
                mask[index] = True
                f['behavior/trials/' + key] = mask
            f['behavior/trials/hit'], f['behavior/trials/miss'] = hit, ~hit
            groups = {'all': retained, 'train': retained[:3], 'val': retained[3:4], 'test': retained[4:]}
            for name, indices in groups.items():
                prefix = 'intervals/benchmark/reward/' + name + '/'
                f[prefix + 'start'] = changes[indices] - .45
                f[prefix + 'end'] = changes[indices] + .25
                f[prefix + 'target'] = hit[indices].astype(float)
                f[prefix + 'target_ts'] = np.full(len(indices), .45)
                f[prefix + 'trial_index'] = indices
        return path

    def test_filtered_trials_and_chronological_held_out_prefix(self):
        with tempfile.TemporaryDirectory() as root:
            result = reward_trials(self.reward_file(root))
            self.assertEqual(result['all_trials'], 7)
            self.assertEqual(result['test_trials'], 3)
            self.assertEqual(result['test_rewarded'], 1)
            self.assertAlmostEqual(result['first_test_start'], 219.55)
            bounds = list(windows([(0., result['first_test_start'] - 20.)], 20., 10., cover_end=True))
            self.assertEqual(bounds[-1], (179.55, 199.55))
            self.assertGreaterEqual(result['first_test_start'] - bounds[-1][1], 20.)

    def test_sliding_windows_match_upstream_sampler_including_tail(self):
        from torch_brain.data import Interval
        from torch_brain.samplers import SequentialFixedWindowSampler
        intervals = [(28.1314636, 2131.12162 - 20.), (2200., 2240.), (2250., 2259.)]
        sampler = SequentialFixedWindowSampler(
            sampling_intervals={'session': Interval(start=[a for a, _ in intervals],
                                                   end=[b for _, b in intervals])},
            window_length=20., step=10., drop_short=True)
        expected = [(v.start, v.end) for v in sampler]
        np.testing.assert_allclose(list(windows(intervals, 20., 10., cover_end=True)),
                                   expected, rtol=0, atol=1e-10)

    def test_reference_extraction_uses_all_change_trials_for_held_out_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.reward_file(root)
            with h5py.File(path, 'r+') as handle:
                handle['behavior/trials/change_time'][0] = np.nan
            result = reward_trials(path, 'change_aligned')
            self.assertEqual(result['all_trials'], 9)
            self.assertEqual(result['test_trials'], 3)
            self.assertEqual(result['first_test_start'], 240.)
            bounds = list(windows([(0., result['first_test_start'] - 20.)], 20., 10., cover_end=True))
            self.assertEqual(bounds[-1][1], 220.)

    def test_stale_trial_filter_window_or_label_is_rejected(self):
        for key, replacement in [('behavior/trials/auto_rewarded', False),
                                 ('intervals/benchmark/reward/all/end', 999.),
                                 ('intervals/benchmark/reward/test/target', 0.)]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as root:
                path = self.reward_file(root)
                with h5py.File(path, 'r+') as f:
                    index = 4 if key.startswith('behavior') else 0
                    f[key][index] = replacement
                with self.assertRaisesRegex(ValueError, 'filtered 0.7s protocol'):
                    reward_trials(path)

    def test_sampling_manifest_cannot_leave_source_or_omit_sessions(self):
        class Registry:
            def describe(self, dataset, session):
                return {'intervals': [(0., 100.), (120., 200.)]}

        selection = [{'dataset_id': 'vb', 'session_id': '1'}]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'sampling.json'
            record = {'sessions': [dict(selection[0], intervals=[[0., 80.]])]}
            path.write_text(json.dumps(record))
            domains, _ = sampling_domains({'sampling_manifest': str(path)}, Registry(), selection)
            self.assertEqual(domains[('vb', '1')], [[0., 80.]])
            for intervals in ([[0., 130.]], [[0., float('nan')]], [[0., 20.], [10., 30.]], []):
                record['sessions'][0]['intervals'] = intervals
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    sampling_domains({'sampling_manifest': str(path)}, Registry(), selection)
            path.write_text(json.dumps({'sessions': []}))
            with self.assertRaisesRegex(ValueError, 'exactly'):
                sampling_domains({'sampling_manifest': str(path)}, Registry(), selection)


if __name__ == '__main__':
    unittest.main()
