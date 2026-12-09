import unittest
import numpy as np
from scripts.analyze_vc_three_view_shared import fit_shared, scores, rank_curves, choose_rank, fit_map


class SharedThreeViewTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(123)
        n=3000
        common=rng.normal(size=(n,2)); pair=rng.normal(size=(n,2))
        self.views=[]
        for i in range(3):
            private=rng.normal(size=(n,2))
            data=np.column_stack((common,pair if i<2 else rng.normal(size=(n,2)),private))
            q=np.linalg.qr(rng.normal(size=(6,6)))[0]
            self.views.append(data@q)
        self.target=np.column_stack((common,rng.normal(size=(n,1))))
        self.groups=np.repeat(np.arange(30),100)

    def test_common_axes_exclude_pair_only(self):
        curves=rank_curves(self.views,self.groups)
        self.assertEqual(choose_rank(curves,.9),2)
        a,b=[x[:2000] for x in self.views],[x[2000:] for x in self.views]
        model=fit_shared(a)
        source=sum(scores(model,a,2))/3; query=sum(scores(model,b,2))/3
        w,bias=fit_map(source,self.target[:2000]); pred=query@w+bias
        r2=1-np.sum((self.target[2000:]-pred)**2)/np.sum((self.target[2000:]-self.target[2000:].mean(0))**2)
        self.assertGreater(r2,.60);self.assertLess(r2,.73)

    def test_rotation_invariance_and_zero_rank(self):
        rng=np.random.default_rng(55)
        rotated=[x@np.linalg.qr(rng.normal(size=(6,6)))[0] for x in self.views]
        def predict(views):
            model=fit_shared([x[:2000] for x in views])
            a=sum(scores(model,[x[:2000] for x in views],2))/3
            b=sum(scores(model,[x[2000:] for x in views],2))/3
            w,bias=fit_map(a,self.target[:2000]);return b@w+bias
        np.testing.assert_allclose(predict(self.views),predict(rotated),atol=1e-8)
        w,bias=fit_map(np.empty((2000,0)),self.target[:2000])
        self.assertEqual(w.shape,(0,3));np.testing.assert_allclose(bias,self.target[:2000].mean(0))


if __name__=='__main__':unittest.main()
