import unittest
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scripts.ablate_vb_cell_type_pcs import fit_pca, residual_features, lda_grid, animal_folds, retained, TYPES


class PCAProbeTests(unittest.TestCase):
    def test_numeric_lda_matches_sklearn(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(100,12)); y = np.array(['Sst']*80+['Vip']*20)
        x[y=='Vip'] += .2
        query = rng.normal(size=(20,12))
        scores,_,_ = lda_grid(x,y,query,alphas=(.001,.1,1.))
        for i,alpha in enumerate((.001,.1,1.)):
            model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage=alpha,priors=[.5,.5]).fit(x,y)
            np.testing.assert_allclose(scores[:,i],model.decision_function(query),atol=1e-10)

    def test_pca_removes_only_selected_training_directions(self):
        rng=np.random.default_rng(1); x=rng.normal(size=(100,6))*np.arange(1,7)
        mean,vectors,values=fit_pca(x[:80])
        self.assertTrue(np.all(np.diff(values)<=0))
        np.testing.assert_array_equal(residual_features(x,mean,vectors,0),x)
        residual=residual_features(x,mean,vectors,2)
        np.testing.assert_allclose((residual-mean)@vectors[:,:2],0,atol=1e-12)
        np.testing.assert_allclose((residual-mean)@vectors[:,2:],(x-mean)@vectors[:,2:],atol=1e-12)
        changed=x.copy(); changed[80:]+=1e6
        other_mean,other_vectors,_=fit_pca(changed[:80])
        np.testing.assert_array_equal(mean,other_mean); np.testing.assert_array_equal(vectors,other_vectors)

    def test_validation_groups_and_classes(self):
        animals=np.repeat([f'a{i}' for i in range(16)],3)
        labels=np.repeat(['Sst']*8+['Vip']*8,3)
        folds=animal_folds(labels,animals)
        for f in range(4):
            self.assertFalse(set(animals[folds==f])&set(animals[folds!=f]))
            self.assertEqual(set(labels[folds==f]),set(TYPES))
        np.testing.assert_array_equal(folds,animal_folds(labels,animals))

    def test_matched_dimension_controls(self):
        np.testing.assert_array_equal(retained(8,3,'top'),np.arange(3,8))
        np.testing.assert_array_equal(retained(8,3,'bottom'),np.arange(5))
        np.testing.assert_array_equal(retained(8,0,'top'),retained(8,0,'bottom'))


if __name__=='__main__': unittest.main()
