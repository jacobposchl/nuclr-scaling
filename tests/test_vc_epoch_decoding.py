import unittest
import numpy as np
from scripts.decode_vc_epochs import genotype_folds, select_cells
from scripts.decode_transductive_six_variants import fit_oof, validate_folds


class VCEpochDecodingTests(unittest.TestCase):
    def test_three_class_animal_folds_and_heldout_head_isolation(self):
        labels=np.repeat(['Pvalb','Sst','Vip'],30)
        animals=np.repeat([f'a{i}' for i in range(15)],6)
        folds=genotype_folds(labels,animals)
        assignment=validate_folds(labels,animals,folds)
        for train,test in folds:
            self.assertEqual(set(labels[test]),{'Pvalb','Sst','Vip'})
            self.assertFalse(set(animals[train]) & set(animals[test]))
        x=np.random.default_rng(4).normal(size=(len(labels),4))
        _,heads,_=fit_oof(x,labels,animals,assignment)
        x[assignment==0]+=1000
        _,other,_=fit_oof(x,labels,animals,assignment)
        np.testing.assert_array_equal(heads['fold0_coef'],other['fold0_coef'])
        np.testing.assert_array_equal(heads['fold0_intercept'],other['fold0_intercept'])

    def test_all_region_cell_selection_requires_positive_matching_genotype(self):
        rows=[dict(cell_type='Pvalb',firing_rate_hz=2,session_id='s',unit_id='p/c/1',brain_region='LGd'),
              dict(cell_type='Unlabeled',firing_rate_hz=3,session_id='s',unit_id='p/c/2',brain_region='VISp')]
        lookup={('s','1'):dict(optotagging_cre_positive='True',optotagging_genotype='Pvalb')}
        np.testing.assert_array_equal(select_cells(rows,lookup,['Pvalb','Sst','Vip']),[0])
        lookup[('s','1')]['optotagging_genotype']='Sst'
        with self.assertRaisesRegex(ValueError,'optotagging'): select_cells(rows,lookup,['Pvalb','Sst','Vip'])

    def test_insufficient_animals_rejected(self):
        with self.assertRaisesRegex(ValueError,'five animals'):
            genotype_folds(np.array(['Sst','Vip']),np.array(['a','b']))


if __name__=='__main__': unittest.main()
