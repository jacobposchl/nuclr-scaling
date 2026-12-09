import unittest
from itertools import combinations
import numpy as np
from scripts.analyze_residual_recording_structure import group_projection,categorical_r2,centroid_crossvalidation,neighborhood_scores


class RecordingStructureTests(unittest.TestCase):
    def test_nested_decomposition(self):
        animals=np.repeat([0,1],20);sessions=np.repeat(np.arange(4),10)
        y=np.column_stack((animals*3,sessions%2,np.tile([-1.,1.],20)))
        a,_=group_projection(y,animals);s,_=group_projection(y,sessions)
        self.assertGreater(s['explained_fraction'],a['explained_fraction'])
        total=np.var(y,axis=0).sum()
        self.assertAlmostEqual(a['explained_fraction'],2.25/total)
        self.assertAlmostEqual(s['explained_fraction']-a['explained_fraction'],.25/total)

    def test_shuffle_expectation(self):
        y=np.arange(18,dtype=float).reshape(6,3)**1.3
        fractions=[]
        for subset in combinations(range(6),2):
            labels=np.zeros(6,dtype=int);labels[list(subset)]=1
            result,_=group_projection(y,labels);fractions.append(result['explained_fraction'])
        self.assertAlmostEqual(np.mean(fractions),1/5)

    def test_region_confound_is_not_unique_animal_signal(self):
        regions=np.repeat([0,1],20);animals=regions.copy()
        y=np.column_stack((regions*3,np.tile([-1.,1.],20)))
        base=categorical_r2(y,regions);adjusted=categorical_r2(y,regions,animals)
        self.assertAlmostEqual(adjusted['r2']-base['r2'],0)
        self.assertEqual(adjusted['design_rank'],2)

    def test_centroid_prediction_and_neighbors(self):
        sessions=np.repeat(np.arange(4),10);animals=sessions//2
        y=np.column_stack((sessions.astype(float),sessions.astype(float)*2))
        cv,folds=centroid_crossvalidation(y,animals,sessions)
        self.assertAlmostEqual(cv['session']['r2'],1)
        self.assertEqual(set(folds),set(range(5)))
        queries=np.arange(0,40,3)
        scores,neighbors=neighborhood_scores(y,animals,sessions,queries,k=3)
        self.assertFalse(np.any(neighbors==queries[:,None]))
        self.assertEqual(scores['session']['neighbor_agreement'],1)


if __name__=='__main__':unittest.main()
