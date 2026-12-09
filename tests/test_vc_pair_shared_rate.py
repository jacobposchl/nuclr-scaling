import unittest
import numpy as np
from scripts.analyze_vc_pair_shared_rate import shared_components, shared_pca, rate_curve
from scripts.analyze_shared_complementary_residuals import cca_fit, cca_scores, correlations

class PairSharedRateTests(unittest.TestCase):
    def test_shared_subspace_and_remainder(self):
        rng=np.random.default_rng(6);n=2500;s=rng.normal(size=(n,3));rx=rng.normal(size=(n,2));ry=rng.normal(size=(n,2))
        a=np.column_stack([s+.01*rng.normal(size=s.shape),rx]);b=np.column_stack([s+.01*rng.normal(size=s.shape),ry])
        qx=np.linalg.qr(rng.normal(size=(5,5)))[0];qy=np.linalg.qr(rng.normal(size=(5,5)))[0];a=a@qx;b=b@qy
        model=cca_fit(a[:1800],b[:1800]);sa,ra,maps=shared_components(model,a[:1800],b[:1800],3)
        sb,rb,_=shared_components(model,a[1800:],b[1800:],3,maps)
        np.testing.assert_allclose(sb[0]+rb[0],a[1800:]);np.testing.assert_allclose(sb[1]+rb[1],b[1800:])
        u,v=cca_scores(model,a[1800:],b[1800:],3);self.assertGreater(correlations(u,v).min(),.99)
        mean,basis,spectrum,x,y=shared_pca(sa[0],sb[0]);self.assertEqual(basis.shape[1],3)
        self.assertLess(np.mean(np.var(rb[0]@qx.T,axis=0)[:3]),.01)

    def test_one_rate_direction_preserves_orthogonal_signal(self):
        rng=np.random.default_rng(7);a=rng.normal(size=(1500,5));b=rng.normal(size=(800,5));ta=3*a[:,0];tb=3*b[:,0]
        fit,pred,remaining=rate_curve(a,b,ta,tb,np.eye(5),'raw_hz')
        self.assertEqual(len(fit['directions']),1);np.testing.assert_allclose(pred[:,0],tb,atol=1e-10)
        self.assertLess(fit['training_r2'][-1],.01);self.assertGreater(remaining[-1]/remaining[0],.7)
        removed=np.sum(((b-b.mean(0))@fit['directions'].T)**2)
        self.assertAlmostEqual(remaining[0]-remaining[-1],removed)

if __name__=='__main__':unittest.main()
