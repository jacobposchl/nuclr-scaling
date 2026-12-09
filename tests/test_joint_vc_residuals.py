import unittest
import numpy as np
from scripts.residualize_joint_vc_embeddings import (
    ridge_path,group_folds,select_alpha,variance_metrics,ALPHAS,
)


class JointResidualTests(unittest.TestCase):
    def test_known_transform_on_heldout_rows(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(180,7));w=rng.normal(size=(7,12));y=x@w+4
        _,fitted,b=next(ridge_path(x[:120],y[:120],(0.,)))
        residual=y[120:]-(x[120:]@fitted+b)
        self.assertLess(variance_metrics(y[120:],residual)['residual_energy_fraction'],1e-20)

    def test_ridge_matches_direct_solution(self):
        rng=np.random.default_rng(9);x=rng.normal(size=(80,5));y=rng.normal(size=(80,9))
        alpha=.1;_,w,b=next(ridge_path(x,y,(alpha,)))
        xc=x-x.mean(0);yc=y-y.mean(0);g=xc.T@xc/len(x)
        expected=np.linalg.solve(g+alpha*np.trace(g)/5*np.eye(5),xc.T@yc/len(x))
        np.testing.assert_allclose(w,expected,atol=1e-12)
        np.testing.assert_allclose(b,y.mean(0)-x.mean(0)@expected,atol=1e-12)

    def test_animals_never_cross_folds(self):
        groups=np.repeat(np.arange(17),np.arange(1,18))
        folds=group_folds(groups)
        np.testing.assert_array_equal(folds,group_folds(groups))
        for f in range(5):self.assertFalse(set(groups[folds==f])&set(groups[folds!=f]))
        for g in np.unique(groups):self.assertEqual(len(set(folds[groups==g])),1)

    def test_known_orthogonal_component_removal(self):
        rng=np.random.default_rng(12);z=rng.normal(size=(100,2));z-=z.mean(0);y=np.linalg.qr(z)[0]
        residual=y.copy();residual[:,0]=0
        values=variance_metrics(y,residual)
        self.assertAlmostEqual(values['residual_variance_fraction'],.5,places=12)
        self.assertAlmostEqual(values['shared_r2'],.5,places=12)

    def test_bad_predictions_are_not_clipped(self):
        y=np.array([[-1.,1.],[1.,-1.]])
        result=variance_metrics(y,2*y)
        self.assertEqual(result['shared_r2'],-3.)
        self.assertEqual(result['residual_variance_fraction'],4.)

    def test_inner_losses_match_explicit_predictions(self):
        rng=np.random.default_rng(31);x=rng.normal(size=(90,6));y=rng.normal(size=(90,9))
        groups=np.repeat(np.arange(9),10);_,actual=select_alpha(x,y,groups,7)
        folds=group_folds(groups,3,7);expected=np.zeros(len(ALPHAS))
        for f in range(3):
            for i,(_,w,b) in enumerate(ridge_path(x[folds!=f],y[folds!=f])):
                expected[i]+=np.sum((y[folds==f]-x[folds==f]@w-b)**2)
        np.testing.assert_allclose(actual,expected/y.size,rtol=1e-12,atol=1e-12)


if __name__=='__main__':unittest.main()
