import unittest
import numpy as np
from scripts.examine_vc_shared_residual import nested_training_predictions, bootstrap_classification, bootstrap_rate, bootstrap_known_identity


class ResidualCharacterizationTests(unittest.TestCase):
    def test_nested_residuals_and_animal_separation(self):
        rng=np.random.default_rng(11);n=2400
        shared=rng.normal(size=(n,2));joint=np.column_stack((shared,rng.normal(size=n)))
        views=[np.column_stack((shared,rng.normal(size=(n,3)))) for _ in range(3)]
        animals=np.repeat(np.arange(24),100).astype(str)
        pred,audit=nested_training_predictions(views,joint,animals)
        self.assertLess(np.mean((pred[:,:2]-shared)**2),.001)
        self.assertGreater(np.mean((pred[:,2]-joint[:,2])**2),.8)
        tests=[]
        for entry in audit:
            self.assertFalse(set(entry['train_animals'])&set(entry['test_animals']))
            self.assertEqual(set(entry['train_animals'])|set(entry['test_animals']),set(animals))
            tests.extend(entry['test_animals'])
        self.assertEqual(sorted(tests),sorted(set(animals)))

    def test_metrics_perfect_and_failed_predictions(self):
        y=np.tile(['A','B','C'],100);animals=np.repeat(np.arange(30),10)
        perfect=bootstrap_classification(y,y,animals)
        self.assertEqual(perfect['macro_f1'],1.)
        self.assertEqual(perfect['balanced_accuracy_low'],1.)
        bad=bootstrap_classification(y,np.roll(y,1),animals)
        self.assertEqual(bad['macro_f1'],0.)
        rate=np.arange(len(y),dtype=float)
        self.assertEqual(bootstrap_rate(rate,rate,animals)['r2'],1.)

    def test_identity_bootstrap_retains_all_classes(self):
        y=np.repeat(['a','b','c'],100)
        pred=y.copy();pred[0]='b';pred[100]='c';pred[200]='a'
        result=bootstrap_known_identity(y,pred)
        self.assertGreater(result['macro_f1_low'],.95)
        self.assertGreaterEqual(result['macro_f1_high'],result['macro_f1'])
        perfect=bootstrap_known_identity(y,y)
        self.assertEqual(perfect['macro_f1_low'],1.)


if __name__=='__main__':unittest.main()
