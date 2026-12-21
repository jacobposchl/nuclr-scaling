import unittest

import numpy as np

from scripts.transfer_inductive_vis_regions import (
    EPOCHS, REGIONS, animal_confusions, confusion, interval, map_label, multiplicities, resampled,
    scores, summarize, vis_mapping,
)


def tree():
    rows = [dict(id='1', acronym='root', structure_id_path='/1/'),
            dict(id='2', acronym='VIS', structure_id_path='/1/2/')]
    for i, area in enumerate(REGIONS):
        rows.append(dict(id=str(10 + i), acronym=area, structure_id_path=f'/1/2/{10 + i}/'))
        rows.append(dict(id=str(100 + i), acronym=area + '2/3', structure_id_path=f'/1/2/{10 + i}/{100 + i}/'))
    rows.append(dict(id='50', acronym='VISa', structure_id_path='/1/2/50/'))
    rows.append(dict(id='51', acronym='VISa5', structure_id_path='/1/2/50/51/'))
    return rows


class MappingTests(unittest.TestCase):
    def test_layers_map_to_parent_and_other_areas_are_excluded(self):
        m = vis_mapping(tree())
        self.assertEqual(m['VISp2/3'], 'VISp')
        self.assertEqual(m['VISal'], 'VISal')
        self.assertIsNone(m['VISa5'])
        self.assertIsNone(m['VIS'])
        self.assertIsNone(map_label('CA1', m))
        with self.assertRaises(ValueError):
            map_label('VISxyz', m)

    def test_nested_requested_areas_fail(self):
        rows = tree() + [dict(id='99', acronym='odd', structure_id_path='/1/2/10/11/99/')]
        with self.assertRaises(ValueError):
            vis_mapping(rows)


class MetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.true = rng.choice(REGIONS, 300)
        self.pred = np.where(rng.random(300) < .6, self.true, rng.choice(REGIONS, 300))
        self.animals = rng.choice(['a', 'b', 'c', 'd'], 300)

    def test_scores_match_definitions(self):
        m = confusion(self.true, self.pred)
        s = scores(m)
        recall = [np.mean(self.pred[self.true == r] == r) for r in REGIONS]
        self.assertAlmostEqual(s['balanced_accuracy'], np.mean(recall))
        f1 = []
        for r in REGIONS:
            tp = np.sum((self.true == r) & (self.pred == r))
            f1.append(2 * tp / (np.sum(self.true == r) + np.sum(self.pred == r)))
        self.assertAlmostEqual(s['macro_f1'], np.mean(f1))
        try:
            from sklearn.metrics import balanced_accuracy_score, f1_score
        except ImportError:
            return
        self.assertAlmostEqual(s['balanced_accuracy'], balanced_accuracy_score(self.true, self.pred))
        self.assertAlmostEqual(s['macro_f1'], f1_score(self.true, self.pred, labels=list(REGIONS),
                                                       average='macro', zero_division=0))

    def test_undefined_values(self):
        true = np.array(['VISp'] * 5 + ['VISl'] * 5 + ['VISam', 'VISal', 'VISpm', 'VISrl'])
        pred = np.array(['VISp'] * 10 + ['VISam', 'VISal', 'VISpm', 'VISrl'])
        s = scores(confusion(true, pred))
        i = REGIONS.index('VISl')
        self.assertTrue(np.isnan(s['precision'][i]))  # never predicted
        self.assertEqual(s['f1'][i], 0.0)
        self.assertEqual(s['recall'][i], 0.0)
        missing = scores(confusion(true[true != 'VISrl'], pred[true != 'VISrl']))
        self.assertTrue(np.isnan(missing['balanced_accuracy']))
        self.assertTrue(np.isnan(missing['recall'][REGIONS.index('VISrl')]))

    def test_bootstrap_counts(self):
        order = np.array(sorted(set(self.animals)))
        per = animal_confusions(self.true, self.pred, self.animals, order)
        self.assertTrue(np.array_equal(per.sum(0), confusion(self.true, self.pred)))
        w = multiplicities(len(order), 50, 7)
        self.assertTrue(np.array_equal(w, multiplicities(len(order), 50, 7)))
        self.assertTrue((w.sum(1) == len(order)).all())
        ones = np.ones((1, len(order)), dtype=np.int64)
        self.assertTrue(np.array_equal(resampled(per, ones)[0], per.sum(0)))
        w2 = np.zeros((1, len(order)), dtype=np.int64)
        w2[0, 0] = len(order)
        self.assertTrue(np.array_equal(resampled(per, w2)[0], per[0] * len(order)))
        lo, hi, n = interval([np.nan, 1, 2, 3])
        self.assertEqual(n, 3)


class ProbeTests(unittest.TestCase):
    def test_default_probe_passes_settings_guard(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest('sklearn unavailable')
        from scripts.transfer_inductive_vis_regions import fit
        rng = np.random.default_rng(1)
        y = np.repeat(np.array(REGIONS), 30)
        x = rng.normal(size=(len(y), 8)) + np.repeat(np.eye(6, 8), 30, axis=0) * 3
        model = fit(x, y)
        self.assertEqual(list(model.classes_), list(REGIONS))


class SummaryTests(unittest.TestCase):
    def test_tables_and_paired_differences(self):
        rng = np.random.default_rng(5)
        conditions = [('VB', 'VB', 'refit'), ('IBL', 'VB', 'transfer'), ('VC', 'VB', 'transfer'),
                      ('VC', 'VC', 'refit'), ('IBL', 'VC', 'transfer'), ('VB', 'VC', 'transfer')]
        data = {t: (rng.choice(REGIONS, 400), rng.choice(['m1', 'm2', 'm3', 'm4', 'm5'], 400))
                for t in ('VB', 'VC')}
        boots = {t: (np.array(sorted(set(a))), multiplicities(5, 200, 11)) for t, (_, a) in data.items()}
        results = {}
        for epoch in EPOCHS:
            for s, t, k in conditions:
                true, animals = data[t]
                pred = np.where(rng.random(400) < .7, true, rng.choice(REGIONS, 400))
                per = animal_confusions(true, pred, animals, boots[t][0])
                results[epoch, s, t, k] = dict(
                    matrix=per.sum(0), per_animal=per, iterations=10, train_neurons=1, train_animals=1,
                    test_neurons=400, test_animals=5, train_support={r: (1, 1) for r in REGIONS},
                    test_support={r: 5 for r in REGIONS})
        cond, region, diffs, matrix = summarize(results, boots, 200, 11)
        self.assertEqual(len(cond), 12)
        self.assertEqual(len(region), 12 * 6)
        self.assertEqual(len(matrix), 12 * 36)
        same = [d for d in diffs if d['comparison'] == 'transfer_minus_refit' and d['metric'] == 'balanced_accuracy']
        self.assertEqual(len(same), 8)
        row = next(c for c in cond if c['condition'] == 'IBL->VB' and c['epoch'] == 41)
        refit = next(c for c in cond if c['condition'] == 'VB->VB (refit)' and c['epoch'] == 41)
        d = next(x for x in same if x['a'] == 'IBL->VB' and x['epoch'] == '41')
        self.assertAlmostEqual(d['difference'], row['balanced_accuracy'] - refit['balanced_accuracy'])
        self.assertLessEqual(row['ba_ci_low'], row['balanced_accuracy'])
        self.assertGreaterEqual(row['ba_ci_high'], row['balanced_accuracy'])


if __name__ == '__main__':
    unittest.main()
