"""Region filtering must remove source spikes and preserve probe-sorted identities."""

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from test_artifacts import fixture


class RegionSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry, _ = fixture(self.root)

    def test_filter_preserves_spike_identity_after_probe_sorting(self):
        for dataset, session in [('behavior', '1'), ('coding', '3')]:
            path = self.registry.path(dataset, session)
            with h5py.File(path, 'r+') as f:
                f['units/area_name'][:] = np.array(['A', 'B', 'A', 'A'], dtype='S')
                source_times = f['spikes/timestamps'][:]
                source_units = f['spikes/unit_index'][:]
            full = self.registry.describe(dataset, session)
            self.registry.spec(dataset)['unit_regions'] = ['A']
            desc = self.registry.describe(dataset, session)
            self.assertEqual(desc['order'].tolist(), [3, 0, 2])
            self.assertEqual(desc['source_unit_count'], 4)
            self.assertEqual(desc['intervals'], full['intervals'])
            data = self.registry.window(dataset, session, 1., 3., desc)
            keep = (source_times >= 1.) & (source_times < 3.) & (source_units != 1)
            np.testing.assert_array_equal(data.spikes.timestamps, source_times[keep] - 1.)
            np.testing.assert_array_equal(desc['order'][data.spikes.unit_index], source_units[keep])
            self.assertEqual(len(data.units), 3)
            self.assertEqual(data.units.probe_id.tolist(), [r['probe_uid'] for r in desc['rows']])
            self.registry.spec(dataset)['unit_regions'] = ['Z']
            empty = self.registry.window(dataset, session, 0., 2.)
            self.assertEqual(len(empty.units), 0)
            self.assertEqual(len(empty.spikes.timestamps), 0)

    def test_bad_selection_or_corrupt_source_index_fails(self):
        for allowed in [[], 'A', ['A', 'A'], [None]]:
            self.registry.spec('behavior')['unit_regions'] = allowed
            with self.assertRaisesRegex(ValueError, 'unit_regions'):
                self.registry.describe('behavior', '1')
        self.registry.spec('behavior')['unit_regions'] = ['A']
        with h5py.File(self.registry.path('behavior', '1'), 'r+') as f:
            f['spikes/unit_index'][0] = 4
        with self.assertRaisesRegex(ValueError, 'outside the unit table'):
            self.registry.window('behavior', '1', 0., 2.)
