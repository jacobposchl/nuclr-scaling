import unittest
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from scripts.compare_logistic_refit_retained import best_threshold, predict, fit_head, tune, PANELS


class RetainedLogisticTests(unittest.TestCase):
    def test_threshold_matches_exhaustive_search_with_tied_scores(self):
        y=np.array(['Sst','Vip','Sst','Vip','Sst','Vip'])
        scores=np.array([-2.,-2.,1.,2.,2.,4.])
        threshold,score=best_threshold(y,scores)
        candidates=[-3.,-2.,0.,1.,1.5,2.,3.,4.,5.]
        expected=max(balanced_accuracy_score(y,predict(scores,t)) for t in candidates)
        self.assertAlmostEqual(score,expected)
        self.assertAlmostEqual(score,balanced_accuracy_score(y,predict(scores,threshold)))

    def test_frozen_scaler_reconstruction_under_query_shift(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(90,5))*np.arange(1,6)+10
        y=np.where(x[:,0]>10,'Vip','Sst')
        head=fit_head(x,y,'standard',.1)
        query=rng.normal(size=(15,5))*20-50
        np.testing.assert_allclose(query@head['weight']+head['bias'],
            ((query-head['mean'])/head['scale'])@head['coef']+head['intercept'],atol=1e-10)
        self.assertGreater(np.max(np.abs(head['mean']-query.mean(0))),1)

    def test_animal_tuning_and_panel_selection(self):
        rng=np.random.default_rng(8)
        animals=np.repeat(np.array([f'a{i}' for i in range(16)]),5)
        y=np.repeat(np.array(['Sst']*8+['Vip']*8),5)
        x=rng.normal(size=(80,4)); x[:,0]+=(y=='Vip')*1.5
        selected,grid,folds,oof=tune(x,y,animals,cs=(.01,1.))
        for animal in np.unique(animals):
            self.assertEqual(len(np.unique(folds[animals==animal])),1)
        self.assertEqual(oof.shape,(4,80))
        for panel in PANELS:
            r=selected[panel]
            self.assertAlmostEqual(r[panel],max(g[panel] for g in grid))
            self.assertAlmostEqual(r[panel],balanced_accuracy_score(y,predict(oof[r['candidate_index']],r['threshold'])))
        self.assertEqual(selected[PANELS[0]]['threshold'],0.)


if __name__=='__main__':
    unittest.main()
