import unittest
import numpy as np
from scripts.transfer_vc_cell_type_decoder import similarity_map,predict,map_training_mask,bootstrap,linear_cka


class TransferTests(unittest.TestCase):
    def test_cka_invariant_but_decoder_requires_alignment(self):
        rng=np.random.default_rng(12);target=rng.normal(size=(300,3))
        rotation=np.eye(3)[:,[1,2,0]]
        source=(target-4)@rotation/2
        classes=np.array(['Pvalb','Sst','Vip']);coef=np.eye(3);bias=np.zeros(3)
        truth=predict(target,coef,bias,classes)
        self.assertAlmostEqual(linear_cka(target,source),1,places=12)
        self.assertLess(np.mean(predict(source[200:],coef,bias,classes)==truth[200:]),.5)
        w,b,scale=similarity_map(source[:200],target[:200])
        np.testing.assert_allclose(source[200:]@w+b,target[200:],atol=1e-12)
        np.testing.assert_array_equal(predict(source[200:]@w+b,coef,bias,classes),truth[200:])
        self.assertAlmostEqual(scale,2)

    def test_all_test_animal_neurons_excluded_from_alignment(self):
        all_animals=np.array(['a','a','b','b','c','c'])
        selected=map_training_mask(all_animals,np.array([1,0,1,1,1,1]),np.array(['a','b']),np.array([0,1]),1)
        np.testing.assert_array_equal(selected,[True,False,False,False,False,False])
        with self.assertRaisesRegex(ValueError,'leakage'):
            map_training_mask(all_animals,np.ones(6),np.array(['a','a']),np.array([0,1]),1)

    def test_three_class_bootstrap_is_paired(self):
        labels=np.repeat(['Pvalb','Sst','Vip'],8);animals=np.repeat(np.arange(6),4)
        draws=bootstrap(labels,animals,dict(perfect=labels,identical=labels,constant=np.full(24,'Pvalb')),repeats=50)
        np.testing.assert_allclose(draws['perfect'],1)
        np.testing.assert_array_equal(draws['perfect'],draws['identical'])
        np.testing.assert_allclose(draws['constant'],1/3)


if __name__=='__main__':unittest.main()
