import unittest

import numpy as np

from scripts.tune_inductive_single_regions import RUNS, single_entries, validate_assignment


class SingleRegionTuning(unittest.TestCase):
    def test_excludes_joint_and_preserves_actual_steps(self):
        source = [dict(model=d, run_id=run, epoch=e, steps=e*n, collection_id=f'{run}/{e}')
                  for d, (run, n, epochs, _) in RUNS.items() for e in epochs]
        selected = single_entries(source)
        self.assertEqual(len(selected), 76)
        self.assertEqual({e['model'] for e in selected}, {'VB', 'VC', 'IBL'})
        self.assertEqual({e['steps'] for e in selected[:3]}, {49950, 50076, 50176})
        with self.assertRaises(ValueError):
            single_entries(selected[:-1])
        for wrong in [dict(steps=3), dict(collection_id=selected[1]['collection_id']),
                      dict(run_id='gy8rikh7')]:
            with self.assertRaises(ValueError):
                single_entries([dict(selected[0], **wrong)] + selected[1:])

    def test_requires_same_grouped_training_population(self):
        data = dict(test=np.arange(14) >= 12, labels=np.arange(14) % 2,
                    animals=np.arange(14)//2)
        plan = dict(n_train=12, n_animals=6)
        f = np.repeat([0, 1, 2], 4)
        validate_assignment(data, f, plan)
        for wrong in (f[:-1], f % 2, np.roll(f, 1)):
            with self.assertRaises(ValueError):
                validate_assignment(data, wrong, plan)
        data['animals'][-1] = 0
        with self.assertRaises(ValueError):
            validate_assignment(data, f, plan)
