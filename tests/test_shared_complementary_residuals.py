import tempfile
from pathlib import Path
import unittest
import numpy as np
from scripts.analyze_shared_complementary_residuals import (
    cca_fit,cca_scores,rank_validation,choose_rank,fit_shared,residuals,
    path,r2,cka,select_penalties,within_groups,group_folds)


class SharedComplementaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(12)
        s=rng.normal(size=(3000,3));v=rng.normal(size=(3000,2));i=rng.normal(size=(3000,2))
        novel=rng.normal(size=(3000,1))
        rotate=lambda a:a@np.linalg.qr(rng.normal(size=(a.shape[1],a.shape[1])))[0]
        cls.x=rotate(np.column_stack((s,v,rng.normal(size=(3000,3))))+rng.normal(size=(3000,8))*.02)
        cls.y=rotate(np.column_stack((s,i,rng.normal(size=(3000,3))))+rng.normal(size=(3000,8))*.02)
        cls.j=rotate(np.column_stack((s,v,i,novel)))
        cls.groups=np.repeat(np.arange(30),100)

    def test_recovers_known_shared_plus_complementary_structure(self):
        x,y,j=self.x,self.y,self.j
        curves=rank_validation(x[:2400],y[:2400],self.groups[:2400])
        k=choose_rank(curves,.9);self.assertEqual(k,3)
        model=fit_shared(x[:2400],y[:2400],j[:2400],cca_fit(x[:2400],y[:2400]),k)
        rx,ry,rj,_=residuals(model,x,y,j)
        scores=[]
        for features in (rx,ry,np.column_stack((rx,ry))):
            _,w,b=next(t for t in path(features[:2400],rj[:2400]) if t[0]==.001)
            scores.append(r2(rj[2400:],features[2400:]@w+b))
        self.assertGreater(scores[2],.72);self.assertLess(scores[2],.87)
        self.assertGreater(scores[2]-max(scores[:2]),.25)
        self.assertLess(cka(rx[2400:],ry[2400:]),.05)
        u,v=cca_scores(model['cca'],x[:2400],y[:2400],k)
        np.testing.assert_allclose(u.T@rx[:2400],0,atol=1e-8)
        np.testing.assert_allclose(v.T@ry[:2400],0,atol=1e-8)

    def test_rotation_invariance_and_queries_do_not_change_fit(self):
        x,y,j=self.x[:1000],self.y[:1000],self.j[:1000]
        rng=np.random.default_rng(11)
        q=np.linalg.qr(rng.normal(size=(8,8)))[0]
        m1=fit_shared(x,y,j,cca_fit(x,y),3)
        m2=fit_shared(x@q,y@q.T,j,cca_fit(x@q,y@q.T),3)
        before={key:value.copy() for key,value in m1['cca'].items()}
        a=residuals(m1,self.x[2400:],self.y[2400:],self.j[2400:])[2]
        b=residuals(m2,self.x[2400:]@q,self.y[2400:]@q.T,self.j[2400:])[2]
        np.testing.assert_allclose(a,b,atol=1e-7)
        for key in before:np.testing.assert_array_equal(m1['cca'][key],before[key])

    def test_zero_rank_and_nested_animal_cv(self):
        x,y,j=self.x[:1200],self.y[:1200],self.j[:1200]
        groups=self.groups[:1200]
        folds=group_folds(groups,3)
        for g in np.unique(groups):self.assertEqual(len(set(folds[groups==g])),1)
        model=fit_shared(x,y,j,cca_fit(x,y),0)
        for actual,expected in zip(residuals(model,x,y,j)[:3],(x-x.mean(0),y-y.mean(0),j-j.mean(0))):
            np.testing.assert_allclose(actual,expected)
        with tempfile.TemporaryDirectory() as folder:
            selected=select_penalties(x,y,j,groups,.9,Path(folder))
            self.assertEqual(set(selected),{'vb','ibl','both','ibl_to_vb','vb_to_ibl','raw_both'})
        centered=within_groups(x,groups)
        for g in np.unique(groups):np.testing.assert_allclose(centered[groups==g].mean(0),0,atol=1e-12)


if __name__=='__main__':unittest.main()
