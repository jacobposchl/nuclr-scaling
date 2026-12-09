import unittest
import numpy as np
from scripts.compare_vc_embedding_similarity import (
    linear_cka, remove_effects, normalized, paired_cosines, nearest_neighbors, neighbor_overlap, active_indices)


class VCSimilarityTests(unittest.TestCase):
    def test_zero_spike_units_excluded_by_fixed_metadata_only(self):
        rows=[dict(firing_rate_hz=r) for r in (0., .01, 5., 0.)]
        np.testing.assert_array_equal(active_indices(rows),[1,2])
        with self.assertRaisesRegex(ValueError,'Invalid firing rates'):
            active_indices([dict(firing_rate_hz=float('nan'))])

    def test_cka_invariant_to_rotation_scale_translation_and_zero_padding(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(200,7))
        rotation=np.linalg.qr(rng.normal(size=(7,7)))[0]
        y=np.pad(3*x@rotation+5,((0,0),(0,3)))
        self.assertAlmostEqual(linear_cka(x,y),1.,places=12)
        self.assertAlmostEqual(linear_cka(x,y),linear_cka(y,x),places=12)
        self.assertLess(linear_cka(x,y[rng.permutation(len(y))]),.15)

    def test_cka_matches_explicit_centered_gram_formula(self):
        rng=np.random.default_rng(2)
        x,y=rng.normal(size=(23,4)),rng.normal(size=(23,6))
        h=np.eye(23)-np.ones((23,23))/23
        k,l=h@x@x.T@h,h@y@y.T@h
        expected=np.sum(k*l)/(np.linalg.norm(k)*np.linalg.norm(l))
        self.assertAlmostEqual(linear_cka(x,y),expected,places=12)
        with self.assertRaisesRegex(ValueError,'Degenerate'):
            linear_cka(np.ones((23,4)),y)

    def test_residualization_removes_session_offsets_and_within_session_log_rate(self):
        rng=np.random.default_rng(9)
        groups=np.repeat(np.arange(3),20)
        rates=np.exp(rng.uniform(.1,2,size=60))-1
        x=rng.normal(size=(60,4))
        base=remove_effects(x,groups,rates,'session_rate_residual')
        perturbed=x+groups[:,None]*np.array([2.,4.,1.,-3.])+np.log1p(rates)[:,None]*np.array([3.,2.,-1.,7.])
        np.testing.assert_allclose(base,remove_effects(perturbed,groups,rates,'session_rate_residual'),atol=1e-13)
        centered_rate=np.log1p(rates)
        for group in np.unique(groups):
            mask=groups==group
            np.testing.assert_allclose(base[mask].mean(axis=0),0,atol=1e-13)
            centered_rate[mask]-=centered_rate[mask].mean()
        np.testing.assert_allclose(centered_rate@base,0,atol=1e-12)

    def test_neighbors_match_full_cosine_sort_and_exclude_self(self):
        rng=np.random.default_rng(11)
        x=normalized(rng.normal(size=(101,8)))
        queries=np.array([0,7,50,100])
        neighbors=nearest_neighbors(x,queries,10)
        cosine=x[queries]@x.T
        cosine[np.arange(len(queries)),queries]=-np.inf
        expected=np.argsort(-cosine,axis=1)[:,:10]
        np.testing.assert_array_equal(neighbors,expected)
        self.assertTrue(all(q not in row for q,row in zip(queries,neighbors)))
        np.testing.assert_array_equal(neighbor_overlap(neighbors,neighbors,10),np.ones(4))
        rotation=np.linalg.qr(rng.normal(size=(8,8)))[0]
        np.testing.assert_array_equal(nearest_neighbors(x@rotation,queries,10),neighbors)

    def test_pair_cosines_and_overlap(self):
        x=normalized(np.array([[1.,0.],[1.,1.],[0.,1.]]))
        np.testing.assert_allclose(paired_cosines(x,np.array([0,0,1]),np.array([1,2,2])),[2**-.5,0,2**-.5])
        a,b=np.array([[1,2,3],[3,4,5]]),np.array([[1,7,8],[4,5,9]])
        np.testing.assert_allclose(neighbor_overlap(a,b,3),[1/3,2/3])
        with self.assertRaisesRegex(ValueError,'zero-norm'):
            normalized(np.zeros((3,2)))


if __name__=='__main__':
    unittest.main()
