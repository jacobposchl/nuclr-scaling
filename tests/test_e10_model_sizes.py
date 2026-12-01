import copy
import unittest

from scripts.compare_e10_model_sizes import comparable_recipe


class ModelSizeComparisonTests(unittest.TestCase):
    def setUp(self):
        self.recipe = dict(window={'duration_seconds': 20}, population='all', representation='encoder',
                           normalization='none', device='cuda', dtype='bfloat16', batch_windows=32,
                           max_batch_units=45000,
                           implementation={'source_sha256': 'old', 'packages': {'numpy': '1'}},
                           selection=[{'dataset_id': 'vb', 'session_id': '1'}],
                           sources=[{'dataset_id': 'vb', 'fingerprint': 'abc'}])

    def test_other_datasets_and_source_stamp_do_not_change_evaluated_data(self):
        candidate = copy.deepcopy(self.recipe)
        candidate['selection'].append({'dataset_id': 'vc', 'session_id': '2'})
        candidate['sources'].append({'dataset_id': 'vc', 'fingerprint': 'def'})
        candidate['implementation']['source_sha256'] = 'new'
        self.assertEqual(comparable_recipe(self.recipe, 'vb'), comparable_recipe(candidate, 'vb'))
        self.assertEqual(candidate['implementation']['source_sha256'], 'new')

    def test_data_precision_and_package_changes_remain_detectable(self):
        reference = comparable_recipe(self.recipe, 'vb')
        for key, value in [('window', {'duration_seconds': 10}), ('dtype', 'float32'),
                           ('population', 'subset'), ('normalization', 'l2'),
                           ('sources', [{'dataset_id': 'vb', 'fingerprint': 'changed'}]),
                           ('implementation', {'source_sha256': 'old', 'packages': {'numpy': '2'}})]:
            candidate = copy.deepcopy(self.recipe)
            candidate[key] = value
            with self.subTest(key=key):
                self.assertNotEqual(reference, comparable_recipe(candidate, 'vb'))


if __name__ == '__main__':
    unittest.main()
