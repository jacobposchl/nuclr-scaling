import unittest
import numpy as np
from scripts.decode_transductive_six_variants import cell_indices,fit_oof,validate_folds


class TransductiveProbeTests(unittest.TestCase):
    def test_cell_selection_includes_nonvisual_regions_and_checks_labels(self):
        rows=[dict(cell_type='Sst',brain_region='LGd',firing_rate_hz=2.,
                   optotagging_cre_positive='True',optotagged_cell_type='Sst'),
              dict(cell_type='Vip',brain_region='VISp',firing_rate_hz=1.,
                   optotagging_cre_positive='True',optotagged_cell_type='Vip')]
        np.testing.assert_array_equal(cell_indices(rows),[0,1])
        rows[1]['optotagging_cre_positive']='False'
        with self.assertRaisesRegex(ValueError,'optotagging'): cell_indices(rows)

    def test_folds_reject_animal_leakage(self):
        y=np.array(['Sst','Vip','Sst','Vip']); animals=np.array(['a','b','a','c'])
        folds=[(np.array([0,1]),np.array([2,3])),(np.array([2,3]),np.array([0,1]))]
        with self.assertRaisesRegex(ValueError,'Animal leakage'): validate_folds(y,animals,folds)

    def test_heldout_features_do_not_change_their_fold_head(self):
        rng=np.random.default_rng(4); x=rng.normal(size=(100,6))
        y=np.tile(['Sst','Vip'],50); animals=np.repeat([f'a{i}' for i in range(10)],10)
        assignments=np.repeat(np.arange(5),20)
        _,heads,_=fit_oof(x,y,animals,assignments)
        changed=x.copy(); changed[assignments==0]+=1e3
        _,other,_=fit_oof(changed,y,animals,assignments)
        np.testing.assert_array_equal(heads['fold0_coef'],other['fold0_coef'])
        np.testing.assert_array_equal(heads['fold0_intercept'],other['fold0_intercept'])


if __name__=='__main__': unittest.main()
