import copy
import unittest

from scripts.compare_95m_model_sizes import data_recipe


class ComparisonIdentityTests(unittest.TestCase):
    def setUp(self):
        self.recipe = dict(window={'duration_seconds': 20, 'max_windows_per_session': None},
            population='all', representation='encoder', normalization='none', device='cuda',
            dtype='bfloat16', batch_windows=32, max_batch_units=45000,
            implementation={'source_sha256': 'old', 'packages': {'torch': '2.10'}},
            selection=[{'dataset_id': 'vb', 'session_id': '1'}],
            sources=[{'dataset_id': 'vb', 'fingerprint': 'same'}])

    def test_batching_and_output_storage_can_differ(self):
        candidate = copy.deepcopy(self.recipe)
        candidate.update(max_batch_units=24000, output='unit_mean', inference={'name': 'fused'})
        candidate['implementation']['source_sha256'] = 'new'
        self.assertEqual(data_recipe(self.recipe, 'vb'), data_recipe(candidate, 'vb'))
        self.assertEqual(candidate['max_batch_units'], 24000)

    def test_data_pooling_precision_and_packages_cannot_differ(self):
        reference = data_recipe(self.recipe, 'vb')
        for key, value in [('window', {'duration_seconds': 20, 'max_windows_per_session': 128}),
                           ('dtype', 'float32'), ('population', 'subset'),
                           ('sources', [{'dataset_id': 'vb', 'fingerprint': 'changed'}]),
                           ('implementation', {'source_sha256': 'old', 'packages': {'torch': 'different'}})]:
            candidate = copy.deepcopy(self.recipe)
            candidate[key] = value
            with self.subTest(key=key):
                self.assertNotEqual(reference, data_recipe(candidate, 'vb'))

    def test_cache_location_is_not_data_identity(self):
        self.recipe['sources'][0]['spec'] = {'stimulus_epochs_cache': '/cache/old', 'exclude_opto': True}
        candidate = copy.deepcopy(self.recipe)
        candidate['sources'][0]['spec']['stimulus_epochs_cache'] = '/cache/new'
        self.assertEqual(data_recipe(self.recipe, 'vb'), data_recipe(candidate, 'vb'))
        self.assertEqual(candidate['sources'][0]['spec']['stimulus_epochs_cache'], '/cache/new')
        candidate['sources'][0]['spec']['exclude_opto'] = False
        self.assertNotEqual(data_recipe(self.recipe, 'vb'), data_recipe(candidate, 'vb'))
