import unittest
import numpy as np
from scripts.compare_vb_joint_spaces import linear_cka,fit_map,variance_r2,residualize_rate


class VBJointSpaceTests(unittest.TestCase):
    def test_cka_handles_rotation_translation_scale_and_different_widths(self):
        rng=np.random.default_rng(2); x=rng.normal(size=(150,8))
        rotation=np.linalg.qr(rng.normal(size=(8,8)))[0]
        y=np.column_stack([3*x@rotation+5,np.zeros((150,5))])
        self.assertAlmostEqual(linear_cka(x,y),1.,places=12)
        self.assertLess(linear_cka(x,y[rng.permutation(len(y))]),.2)

    def test_train_only_map_recovers_known_cross_width_transform(self):
        rng=np.random.default_rng(3); x=rng.normal(size=(250,6)); w=rng.normal(size=(6,11))
        y=x@w+2
        fitted,bias=fit_map(x[:200],y[:200],alpha=1e-10)
        self.assertGreater(variance_r2(y[200:],x[200:]@fitted+bias),.999999)
        frozen=fitted.copy(); changed=x[200:]+1e6
        _=changed@fitted+bias
        np.testing.assert_array_equal(fitted,frozen)

    def test_rate_control_fits_only_training_neurons(self):
        rng=np.random.default_rng(5); rates=np.arange(100.)
        train=np.arange(100)<70; x=np.log1p(rates)[:,None]*np.array([[1.,2.]])+3
        residual=residualize_rate(x,rates,train)
        np.testing.assert_allclose(residual,0,atol=1e-12)
        altered=x.copy(); altered[~train]+=100
        other=residualize_rate(altered,rates,train)
        np.testing.assert_allclose(other[train],residual[train],atol=1e-12)
        np.testing.assert_allclose(other[~train]-residual[~train],100,atol=1e-12)


if __name__=='__main__': unittest.main()
