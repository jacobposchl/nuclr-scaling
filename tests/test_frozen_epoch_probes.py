import unittest
from unittest.mock import patch
import numpy as np
from scripts.analyze_frozen_epoch_probes import REGIONS, fit_frozen, apply_frozen, validate_folds, score_predictions


class FrozenEpochProbeTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(9)
        self.y=np.tile(np.repeat(REGIONS,5),10)
        self.animals=np.repeat([f'a{i}' for i in range(10)],30)
        self.folds=np.repeat(np.arange(10)%5,30)
        self.x=np.eye(6)[np.tile(np.repeat(np.arange(6),5),10)]*5+rng.normal(0,.1,(300,6))

    def test_frozen_readout_detects_rotation_while_fresh_readout_recovers(self):
        w,b=fit_frozen(self.x,self.y,self.animals,self.folds)
        original_w,original_b=w.copy(),b.copy()
        initial,_=apply_frozen(self.x,self.folds,w,b)
        np.testing.assert_array_equal(initial,self.y)
        rotated=np.roll(self.x,1,axis=1)
        with patch('sklearn.discriminant_analysis.LinearDiscriminantAnalysis.fit',side_effect=AssertionError('Unexpected refit')):
            later,_=apply_frozen(rotated,self.folds,w,b)
        self.assertLess(np.mean(later==self.y),.05)
        w2,b2=fit_frozen(rotated,self.y,self.animals,self.folds)
        recovered,_=apply_frozen(rotated,self.folds,w2,b2)
        np.testing.assert_array_equal(recovered,self.y)
        np.testing.assert_array_equal(w,original_w)
        np.testing.assert_array_equal(b,original_b)
        self.assertFalse(w.flags.writeable)

    def test_held_out_animal_labels_do_not_affect_their_frozen_probe(self):
        w,b=fit_frozen(self.x,self.y,self.animals,self.folds)
        altered=self.y.copy()
        test=self.folds==0
        altered[test]=np.array(REGIONS)[(np.searchsorted(REGIONS,altered[test])+1)%6]
        w2,b2=fit_frozen(self.x,altered,self.animals,self.folds)
        np.testing.assert_array_equal(w[0],w2[0])
        np.testing.assert_array_equal(b[0],b2[0])
        bad=self.folds.copy()
        bad[0]=1
        with self.assertRaisesRegex(ValueError,'Animal leakage'):
            validate_folds(self.y,self.animals,bad)

    def test_identical_predictions_have_zero_change_and_paired_gap(self):
        stats=score_predictions(self.y,self.animals,self.y,self.y,self.y)
        self.assertEqual(stats['balanced_accuracy'],1.)
        for key in ('change_from_anchor','change_from_anchor_low','change_from_anchor_high',
                    'prediction_change_fraction','region_balanced_prediction_change',
                    'gap_to_refit','gap_to_refit_low','gap_to_refit_high'):
            self.assertEqual(stats[key],0.)


if __name__=='__main__':
    unittest.main()
