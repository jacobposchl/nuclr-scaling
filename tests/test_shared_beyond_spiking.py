import unittest
import numpy as np
from scripts.extract_vc_spike_statistics import isi_features, merged_windows
from scripts.analyze_vc_shared_beyond_spiking import StatisticBasis, adjusted_fit

class SharedSpikingTests(unittest.TestCase):
    def test_spike_intervals_do_not_cross_gaps(self):
        f=isi_features([np.arange(5.),100+np.arange(5.)])
        np.testing.assert_allclose(f,[1,1,0,0,0,0,0])
        f=isi_features([np.array([0.,1.,4.])])
        self.assertAlmostEqual(f[3],1.)
        self.assertAlmostEqual(f[4],.75)
        self.assertEqual(merged_windows([dict(start=0,end=20),dict(start=20,end=40),dict(start=80,end=100)]),[[0,40],[80,100]])

    def test_nuisance_removal_preserves_independent_signal(self):
        rng=np.random.default_rng(45);x=rng.lognormal(size=(3000,16));signal=rng.normal(size=(3000,2))
        basis=StatisticBasis().fit(x[:2000]);a=basis.transform(x[:2000]);b=basis.transform(x[2000:])
        effects=np.column_stack([3*np.log1p(x[:,0]),2*np.log1p(x[:,1])])
        y=effects+signal
        ca,cb,_=adjusted_fit([y[:2000]]*3,[y[2000:]]*3,a,b)
        self.assertLess(np.mean((cb[0]-signal[2000:])**2),.3)
        self.assertGreater(np.corrcoef(cb[0][:,0],signal[2000:,0])[0,1],.9)
        original=basis.median.copy();basis.transform(np.full((3,16),1e12));np.testing.assert_array_equal(original,basis.median)
        np.testing.assert_allclose(ca[0],ca[1])

if __name__=='__main__':unittest.main()
