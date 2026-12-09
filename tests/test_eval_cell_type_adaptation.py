import unittest
import numpy as np
from scripts.adapt_eval_cell_types_fewshot import support_plan, adapted_head, source_precision, uncertainty, SHOTS
from scripts.decode_pretrain_eval_cell_types import fit_decoder


class EvalCellTypeAdaptationTests(unittest.TestCase):
    def test_support_is_paired_nested_and_disjoint_from_fixed_queries(self):
        labels=np.array(['Sst']*18+['Vip']*11)
        animals=np.repeat(['s1','s2','s3','v1','v2'],[6,6,6,5,6])
        a,q=support_plan(labels,animals,repeats=7)
        b,r=support_plan(labels,animals,repeats=7)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(q,r)
        for repeat in range(7):
            self.assertEqual(int(q[repeat].sum()),21)
            self.assertEqual(set(animals[q[repeat]]),set(animals))
            for ci,label in enumerate(('Sst','Vip')):
                self.assertEqual(len(set(a[repeat,ci])),4)
                self.assertTrue(np.all(labels[a[repeat,ci]]==label))
                for k in SHOTS:
                    self.assertFalse(q[repeat,a[repeat,ci,:k]].any())

    def test_zero_support_exactly_preserves_original_head(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(60,5)); y=np.array(['Sst']*30+['Vip']*30)
        x[30:]+=1
        model,_=fit_decoder(x,y,x)
        precision=source_precision(model)
        w,b=adapted_head(model,precision,np.empty((0,5)),np.array([],dtype=str))
        np.testing.assert_array_equal(w,model.coef_[0])
        self.assertEqual(b,float(model.intercept_[0]))

    def test_mean_update_uses_only_support_and_leaves_covariance_fixed(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(60,3)); y=np.array(['Sst']*30+['Vip']*30)
        x[30:]+=1
        model,_=fit_decoder(x,y,x)
        covariance=model.covariance_.copy(); precision=source_precision(model)
        support=np.array([[-3.,-2.,-1.],[4.,3.,2.]])
        w,b=adapted_head(model,precision,support,np.array(['Sst','Vip']))
        means=(4*model.means_+support)/5
        expected=(precision@means.T).T
        np.testing.assert_allclose(w,expected[1]-expected[0])
        self.assertAlmostEqual(b,float(-.5*(means[1]@expected[1]-means[0]@expected[0])))
        np.testing.assert_array_equal(model.covariance_,covariance)

    def test_resampling_has_exact_zero_gain_for_identical_predictions(self):
        labels=np.array(['Sst']*18+['Vip']*11)
        animals=np.repeat(['s1','s2','s3','v1','v2'],[6,6,6,5,6])
        _,queries=support_plan(labels,animals,repeats=7)
        predictions=np.full((len(SHOTS),7,len(labels)),-1,dtype=np.int8)
        for ri,q in enumerate(queries): predictions[:,ri,q]=(labels[q]=='Vip').astype(np.int8)
        scores,draws=uncertainty(labels,animals,queries,predictions)
        np.testing.assert_allclose(scores,1.)
        np.testing.assert_allclose(draws,1.)
        np.testing.assert_array_equal(draws-draws[0],0.)


if __name__=='__main__': unittest.main()
