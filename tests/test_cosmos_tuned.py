import tempfile
from pathlib import Path
import unittest
import numpy as np
from sklearn.metrics import f1_score
from scripts.decode_cosmos_tuned import animal_folds, macro, tune_offsets, fit_tuned, Readout


class TunedCosmosTests(unittest.TestCase):
    def test_offset_search_matches_exhaustive_coordinate_sweep(self):
        rng = np.random.default_rng(9)
        scores = rng.normal(size=(90,3)); scores[:,0] += 2
        y = np.tile(np.arange(3),30)
        expected = np.zeros(3)
        best = macro(y,scores.argmax(1),3)
        for c in range(3):
            other = scores + expected; other[:,c] = -np.inf
            margins = np.unique(other.max(1)-scores[:,c])
            candidates = np.r_[-4,(margins[:-1]+margins[1:])/2,4]
            candidates = candidates[(candidates>=-4)&(candidates<=4)]
            values=[]
            for candidate in candidates:
                offsets=expected.copy();offsets[c]=candidate
                values.append(f1_score(y,(scores+offsets).argmax(1),average='macro'))
            idx=int(np.argmax(values))
            if values[idx]>best+1e-12:
                expected[c]=candidates[idx];best=values[idx]
        actual, score=tune_offsets(scores,y,passes=1)
        np.testing.assert_allclose(actual,expected)
        self.assertAlmostEqual(score,best)
        self.assertGreater(score,macro(y,scores.argmax(1),3))

    def test_folds_keep_animals_whole_and_cover_each_class(self):
        animals=np.repeat(np.arange(18),12)
        labels=np.tile(np.arange(3),72)
        fold=animal_folds(labels,animals)
        for a in np.unique(animals):self.assertEqual(len(set(fold[animals==a])),1)
        for f in range(3):self.assertEqual(set(labels[fold==f]),{0,1,2})

    def test_saved_head_reproduces_and_query_cannot_change_fit(self):
        rng=np.random.default_rng(4)
        animals=np.repeat(np.arange(18),12)
        y=np.tile(np.array(['CB','HPF','TH']),72)
        x=rng.normal(size=(216,6))*np.arange(1,7)+3
        x[y=='CB',0]+=3;x[y=='TH',1]-=4
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'fit'
            model,params=fit_tuned(x,y,animals,folder,'test')
            with np.load(folder/'decoder.npz') as saved:
                clone=Readout(saved['classes'],saved['raw_coef'],saved['raw_intercept'],saved['offsets'])
                query=rng.normal(size=(30,6))*100
                np.testing.assert_array_equal(model.predict(query),clone.predict(query))
                before=model.weights.copy();model.predict(query*1000)
                np.testing.assert_array_equal(before,model.weights)
            with np.load(folder/'selected_oof.npz') as saved:
                predicted=saved['classes'][(saved['logits']+saved['offsets']).argmax(1)]
                self.assertAlmostEqual(params['oof_macro_f1'],f1_score(y,predicted,average='macro'))
                self.assertGreaterEqual(params['oof_macro_f1'],f1_score(y,saved['classes'][saved['logits'].argmax(1)],average='macro'))


if __name__=='__main__':unittest.main()
