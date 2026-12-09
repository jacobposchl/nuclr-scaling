import unittest
import numpy as np
from sklearn.linear_model import LogisticRegression
from scripts.decode_pretrain_eval_logistic import fit_logistic, PARAMETERS


class LogisticProbeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(8)
        self.x=rng.normal(size=(100,8))
        self.y=np.array(['Sst']*80+['Vip']*20)
        self.x[self.y=='Vip']+=.4

    def test_eval_features_cannot_affect_fit_and_saved_head_reconstructs(self):
        model,pred=fit_logistic(self.x,self.y,self.x[:10])
        changed,_=fit_logistic(self.x,self.y,self.x[:10]+1000)
        np.testing.assert_array_equal(model.coef_,changed.coef_)
        np.testing.assert_array_equal(model.intercept_,changed.intercept_)
        reconstructed=model.classes_[(self.x[:10]@model.coef_[0]+model.intercept_[0]>0).astype(int)]
        np.testing.assert_array_equal(pred,reconstructed)

    def test_balanced_matches_training_inverse_frequency_weights(self):
        model,_=fit_logistic(self.x,self.y,self.x)
        weights=np.array([len(self.y)/(2*np.sum(self.y==c)) for c in self.y])
        reference=LogisticRegression(**dict(PARAMETERS,class_weight=None)).fit(self.x,self.y,sample_weight=weights)
        np.testing.assert_allclose(model.coef_,reference.coef_,atol=1e-12)
        np.testing.assert_allclose(model.intercept_,reference.intercept_,atol=1e-12)
        self.assertAlmostEqual(weights[self.y=='Sst'].sum(),weights[self.y=='Vip'].sum())


if __name__=='__main__': unittest.main()
