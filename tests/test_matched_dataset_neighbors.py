import unittest
import numpy as np
from scripts.analyze_matched_dataset_neighbors import (
    make_matches, aggregate_regions, DATASETS, REGIONS, MODES, WIDTH, SUMMARY_METRICS,
)


class MatchedDatasetNeighborsTests(unittest.TestCase):
    def cohort(self):
        rows=[]
        for region in REGIONS:
            for di,d in enumerate(DATASETS):
                for i in range(70):
                    # Plenty of shared support and a dataset-specific tail.
                    rate=10**(.01+(.1 if i<40 else .2*di))
                    rows.append(dict(unit_uid=f'{region}-{d}-{i}',dataset_id=d,brain_region=region,
                                     subject_uid=f'{d}-a{i//5}',firing_rate_hz=rate if i else 0.))
        return rows

    def test_equal_histograms_common_support_no_duplicates_and_reproducibility(self):
        rows=self.cohort()
        mapping={r:r for r in REGIONS}
        matches,coverage,quotas,balance=make_matches(rows,mapping,repeats=2)
        other,_,_,_=make_matches(rows,mapping,repeats=2)
        self.assertEqual(len(matches),len(REGIONS)*len(MODES)*2)
        for m,n in zip(matches,other):
            np.testing.assert_array_equal(m['indices'],n['indices'])
            selected=[rows[i] for i in m['indices']]
            self.assertEqual(len({r['unit_uid'] for r in selected}),len(selected))
            self.assertTrue(all(r['firing_rate_hz']>0 and r['brain_region']==m['region'] for r in selected))
            hist=[np.sort([int(np.floor(np.log10(r['firing_rate_hz'])/WIDTH)) for r in selected if r['dataset_id']==d]) for d in DATASETS]
            self.assertEqual(len(set(map(len,hist))),1)
            if m['mode']=='region_rate':
                for h in hist[1:]:
                    np.testing.assert_array_equal(h,hist[0])
        self.assertTrue(all(r['zero_rate_excluded']==1 for r in coverage))
        self.assertTrue(any(r['selected_per_dataset']==0 for r in quotas))
        # Large dataset-specific tails should disappear after histogram matching.
        rate_smd=np.mean([r['abs_log_rate_smd'] for r in balance if r['mode']=='region_rate'])
        control_smd=np.mean([r['abs_log_rate_smd'] for r in balance if r['mode']=='region_count'])
        self.assertLess(rate_smd,control_smd)

    def test_regions_are_equal_weight_despite_different_sample_sizes(self):
        records=[]
        for i,region in enumerate(REGIONS):
            records.append(dict(variant='test',epoch=5,mode='region_rate',condition='other_animals',
                repeat=0,dataset=DATASETS[0],region=region,neurons=(i+1)*100,
                **{key:i/10 for key in SUMMARY_METRICS}))
        result=aggregate_regions(records)[0]
        self.assertAlmostEqual(result['same_fraction'],.25)
        with self.assertRaises(ValueError):
            aggregate_regions(records[:-1])

    def test_rejects_no_common_rate_support(self):
        rows=self.cohort()
        for r in rows:
            if r['dataset_id']==DATASETS[2]:
                r['firing_rate_hz']=100000.
        with self.assertRaises(ValueError):
            make_matches(rows,{r:r for r in REGIONS})


if __name__=='__main__':
    unittest.main()
