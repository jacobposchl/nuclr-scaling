"""Exercise Steinmetz ALF-to-HDF5 conversion on a small two-probe session."""

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from preprocess.steinmetz_2019.prepare_data import prepare_session
from preprocess.steinmetz_2019.steinmetz_split_probes import split_session


def _session_files(path):
    path.mkdir(parents=True)
    # Probe 2 has continuous spiking. Probe 8 has an empty bin at t = 3 s.
    continuous = [(s + 0.1, [1, 2, 4][s % 3]) for s in range(9)]
    gappy = [(s + 0.2, 3 if s % 2 else 0) for s in range(9) if s != 3]
    events = [(10.0, 2), *gappy, *continuous, (-0.1, 0)]
    t, u = zip(*events)
    for name, values in {
        "spikes.times": t, "spikes.clusters": u,
        "clusters.depths": [14.3, 9.5, 1.0, 2.1, 3.7],
        "clusters.probes": [8, 2, 2, 8, 2],
        "clusters.peakChannel": [4, 2, 3, 1, 5],
    }.items():
        np.save(path / (name + ".npy"), np.array(values)[:, None])
    (path / "channels.brainLocation.tsv").write_text(
        "ccf_ap\tccf_dv\tccf_lr\tallen_ontology\n"
        "10\t11\t12\tVISam\n20\t21\t22\tVISa\n30\t31\t32\tVISal\n"
        "40\t41\t42\tVISp\n50\t51\t52\tCA1\n", encoding="ascii"
    )


class SteinmetzLoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        name = "Cori_2016-12-14"
        _session_files(self.root / name)
        self.session = prepare_session(self.root, self.root / "sessions", name)

    def test_fine_regions_and_original_cluster_ids(self):
        self.assertEqual(self.session.name, "cori_20161214.h5")
        with h5py.File(self.session, "r") as f:
            self.assertEqual(f["subject"].attrs["id"], "cori")
            units = f["units"]
            self.assertEqual(units["id"].asstr()[:].tolist(), [f"cori_20161214_u{i}" for i in range(5)])
            self.assertEqual(units["brain_area"].asstr()[:].tolist(), ["VISp", "VISa", "VISal", "VISam", "CA1"])
            np.testing.assert_array_equal(units["channel"][:], [3, 1, 2, 0, 4])
            np.testing.assert_array_equal(units["depths"][:], [14, 9, 1, 2, 3])
            for offset, coord in enumerate(("ccf_ap", "ccf_dv", "ccf_lr")):
                np.testing.assert_array_equal(units[coord][:], np.array([40, 20, 30, 10, 50]) + offset)
            # Upstream takes the half-open interval [0, max_timestamp).
            times = f["spikes/timestamps"][:]
            self.assertEqual(len(times), 17)
            self.assertTrue(np.all(np.diff(times) > 0))
            np.testing.assert_allclose(times[[0, -1]], [0.1, 8.2])

    def test_probe_remapping_and_dropout_intervals(self):
        paths = split_session(self.session, self.root / "probes")
        self.assertEqual([p.name for p in paths], ["cori_20161214_p0.h5", "cori_20161214_p1.h5"])
        with h5py.File(paths[0], "r") as f:
            np.testing.assert_array_equal(f["units/probe_id"][:], [2, 2, 2])
            self.assertEqual(f["units/brain_area"].asstr()[:].tolist(), ["VISa", "VISal", "CA1"])
            np.testing.assert_array_equal(f["spikes/unit_index"][:], [0, 1, 2] * 3)
            np.testing.assert_allclose(f["spikes/timestamps"][:], np.arange(9) + 0.1)
        with h5py.File(paths[1], "r") as f:
            self.assertEqual(f["session"].attrs["id"], paths[1].stem)
            self.assertEqual(f["units/id"].asstr()[:].tolist(), ["cori_20161214_u0", "cori_20161214_u3"])
            np.testing.assert_array_equal(f["units/probe_id"][:], [8, 8])
            np.testing.assert_array_equal(f["spikes/unit_index"][:], [0, 1, 0, 0, 1, 0, 1, 0])
            # All events survive splitting, but the padded gap [2, 5) is excluded from sampling.
            for domain in ("domain", "spikes/domain"):
                np.testing.assert_allclose(f[domain + "/start"][:], [0.2, 5.0])
                np.testing.assert_allclose(f[domain + "/end"][:], [2.0, 8.2])
