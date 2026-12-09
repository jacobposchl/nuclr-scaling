import unittest
import numpy as np
from scripts.analyze_residual_rate import fit_rate_heads,crossfit_training_residuals,score_interval


class ResidualRateTests(unittest.TestCase):
    def test_known_linear_log_rate(self):
        log_rate=np.linspace(.01,5,100)
        rates=np.expm1(log_rate)
        y=np.column_stack((2*log_rate+3,-log_rate+1))
        train=np.arange(100)%2==0;test=~train
        heads=fit_rate_heads(rates[train],y[train],rates[test])
        np.testing.assert_allclose(heads['linear']['prediction'],y[test],atol=1e-12)

    def test_smooth_rate_recovers_curvature(self):
        z=np.linspace(.01,5,200);rates=np.expm1(z);y=np.column_stack((z*z,2*z*z-z))
        train=np.arange(200)%3!=0;test=~train
        heads=fit_rate_heads(rates[train],y[train],rates[test])
        smooth=np.sum((heads['spline']['prediction']-y[test])**2)
        linear=np.sum((heads['linear']['prediction']-y[test])**2)
        self.assertLess(smooth,linear*1e-5)

    def test_test_rates_cannot_change_fitted_heads(self):
        z=np.linspace(.01,5,100);rates=np.expm1(z);y=np.column_stack((z*z,z))
        a=fit_rate_heads(rates,y,np.array([1.,2.]))
        b=fit_rate_heads(rates,y,np.array([1e4,1e5]))
        for kind in a:
            np.testing.assert_array_equal(a[kind]['coef'],b[kind]['coef'])
        np.testing.assert_array_equal(a['spline']['knots'],b['spline']['knots'])

    def test_inner_residuals_hold_out_whole_animals(self):
        rng=np.random.default_rng(17);x=rng.normal(size=(180,4));y=x@rng.normal(size=(4,8))+2
        groups=np.repeat(np.arange(9).astype(str),20)
        residual,audit=crossfit_training_residuals(x,y,groups,0,42)
        np.testing.assert_allclose(residual,0,atol=1e-12)
        for fold in audit:self.assertFalse(set(fold['train_animals'])&set(fold['test_animals']))
        self.assertEqual(set().union(*(set(f['test_animals']) for f in audit)),set(groups))

    def test_fraction_uses_residual_denominator_and_no_clipping(self):
        residual=np.tile(np.array([[-1.,1.],[1.,-1.]]),(10,1))
        groups=np.repeat(['a','b'],10);null=np.sum(residual**2,axis=1)
        perfect=score_interval(residual,null,np.zeros(20),groups)
        self.assertAlmostEqual(perfect['rate_explained_fraction'],1.)
        bad=score_interval(residual,null,2*null,groups)
        self.assertAlmostEqual(bad['rate_explained_fraction'],-1.)


if __name__=='__main__':unittest.main()
