import unittest
import numpy as np
from scripts.decode_pretrain_eval_cell_types import make_cohorts, fit_decoder


class PretrainEvalCellTypeTests(unittest.TestCase):
    def rows(self):
        return [dict(dataset_id='allen_visual_behavior', unit_uid=f'u{i}', session_id=f's{i}',
            subject_uid=f'a{i}', split=split, cell_type=label, brain_region='VISp', firing_rate_hz=2.,
            optotagging_cre_positive='True', optotagged_cell_type=label)
            for i,(split,label) in enumerate((('pretrain','Sst'),('pretrain','Vip'),('eval','Sst'),('eval','Vip')))]

    def test_fixed_partitions_and_verified_labels(self):
        rows = self.rows()
        cohort = make_cohorts(rows)['all_regions']
        self.assertEqual(list(cohort['splits']), ['pretrain','pretrain','eval','eval'])
        rows[3]['optotagging_cre_positive'] = 'False'
        with self.assertRaisesRegex(ValueError,'optotagging'):
            make_cohorts(rows)

    def test_animal_leakage_detected_even_for_unlabeled_cells(self):
        rows = self.rows()
        rows.append(dict(rows[0], unit_uid='unlabeled', cell_type=None, split='eval'))
        with self.assertRaisesRegex(ValueError,'Animal leakage'):
            make_cohorts(rows)

    def test_eval_support_required_without_reassigning_animals(self):
        with self.assertRaisesRegex(ValueError,'lacks a cell type'):
            make_cohorts(self.rows()[:-1])

    def test_eval_features_cannot_change_fitted_decoder(self):
        train = np.array([[-3.,0.],[-2.,1.],[-1.,-1.],[1.,0.],[2.,1.],[3.,-1.]])
        labels = np.array(['Sst']*3+['Vip']*3)
        a,predicted = fit_decoder(train,labels,np.array([[-2.,0.],[2.,0.]]))
        b,_ = fit_decoder(train,labels,np.array([[1e6,-1e6],[-1e6,1e6]]))
        np.testing.assert_array_equal(predicted,['Sst','Vip'])
        np.testing.assert_array_equal(a.coef_,b.coef_)
        np.testing.assert_array_equal(a.intercept_,b.intercept_)
        np.testing.assert_allclose(a.priors_,[.5,.5])


if __name__ == '__main__':
    unittest.main()
