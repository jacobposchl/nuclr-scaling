import unittest
import numpy as np

from scripts.analyze_region_transfer_alignment_fewshot import (
    fit_alignment, alignment_from_statistics, aligned_scores, ridge_head,
    sample_labels, source_scale, bootstrap_plan, correct_counts, summarize_counts)


class RegionTransferAlignmentFewshotTests(unittest.TestCase):
    def test_alignment_restores_rotated_shifted_scaled_held_out_neurons(self):
        rng=np.random.default_rng(98)
        anchor=rng.normal(size=(300,12))
        rotation=np.linalg.qr(rng.normal(size=(12,12)))[0]
        later=2.7*anchor@rotation+np.arange(12)
        train=np.arange(220)
        test=np.arange(220,300)
        w,b=rng.normal(size=(6,12)),rng.normal(size=6)
        fit=fit_alignment(later[train],anchor[train],rotate=True)
        expected=anchor[test]@w.T+b
        np.testing.assert_allclose(aligned_scores(later[test],fit,w,b),expected,rtol=1e-11,atol=1e-11)
        shift_only=fit_alignment(later[train],anchor[train],rotate=False)
        self.assertGreater(np.mean((aligned_scores(later[test],shift_only,w,b)-expected)**2),1.)
        # Evaluation changes cannot alter a previously fitted map.
        original=[v.copy() if isinstance(v,np.ndarray) else v for v in fit]
        aligned_scores(later[test]+100,fit,w,b)
        for a,c in zip(original,fit):
            np.testing.assert_array_equal(a,c)

    def test_subtracting_held_out_statistics_equals_training_only_fit(self):
        rng=np.random.default_rng(2)
        x,y=rng.normal(size=(180,9)),rng.normal(size=(180,9))
        test=np.arange(180)%5==0
        train=~test
        n=train.sum()
        mx=(x.sum(0)-x[test].sum(0))/n
        my=(y.sum(0)-y[test].sum(0))/n
        cross=x.T@y-x[test].T@y[test]-n*np.outer(mx,my)
        norm=np.sum(x*x)-np.sum(x[test]*x[test])-n*(mx@mx)
        for rotate in (False,True):
            direct=fit_alignment(x[train],y[train],rotate)
            sufficient=alignment_from_statistics(mx,my,cross,norm,rotate)
            for a,b in zip(direct,sufficient):
                np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)

    def test_fewshot_samples_are_nested_paired_and_never_from_test_animals(self):
        labels=np.tile(np.repeat(np.arange(6),15),5)
        folds=np.repeat(np.arange(5),90)
        a=sample_labels(labels,folds,0,repeats=4)
        b=sample_labels(labels,folds,0,repeats=4)
        np.testing.assert_array_equal(a,b)
        for fold in range(5):
            for repeat in range(4):
                for region in range(6):
                    ids=a[fold,repeat,region]
                    self.assertEqual(len(set(ids)),10)
                    self.assertTrue(np.all(labels[ids]==region))
                    self.assertTrue(np.all(folds[ids]!=fold))
                    self.assertTrue(set(ids[:1]).issubset(ids[:3]))
                    self.assertTrue(set(ids[:3]).issubset(ids[:10]))

    def test_one_shot_ridge_and_dual_solution_match_weighted_primal(self):
        rng=np.random.default_rng(23)
        x=rng.normal(size=(6,18))
        labels=np.arange(6)
        w,b=ridge_head(x,labels)
        np.testing.assert_array_equal((x@w+b).argmax(1),labels)
        xc=x-x.mean(0)
        y=np.eye(6)-1/6
        expected=np.linalg.solve(xc.T@xc/6+.01*np.eye(18),xc.T@y/6)
        np.testing.assert_allclose(w,expected,rtol=1e-10,atol=1e-10)
        # Scalar normalization removes arbitrary global scale, including at k=1.
        train=rng.normal(size=(70,18))
        scale=source_scale(train)
        np.testing.assert_allclose(source_scale(train*17),scale*17)
        w2,b2=ridge_head(x*17/source_scale(train*17),labels)
        w3,b3=ridge_head(x/scale,labels)
        np.testing.assert_allclose(w2,w3,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(b2,b3,rtol=1e-10,atol=1e-10)

    def test_bootstrap_correct_counts_preserve_perfect_accuracy(self):
        labels=np.tile(np.arange(6),12)
        animals=np.repeat(np.arange(12),6)
        ids,counts,weights,denom=bootstrap_plan(labels,animals,repeats=100)
        self.assertTrue(np.all(denom>0))
        correct=correct_counts(labels,np.tile(labels,(20,1)),ids,len(counts))
        result=summarize_counts(correct,counts,weights,denom)
        for value in result.values():
            self.assertEqual(value,1.)


if __name__=='__main__':
    unittest.main()
