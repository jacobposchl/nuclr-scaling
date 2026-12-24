"""IBL RAM preload selection and deterministic verification."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.trainers.ibl_preload import preload_ibl_windows


@patch.dict(os.environ, SLURM_CPUS_PER_TASK="6")
class IBLPreloadTests(unittest.TestCase):
    def setUp(self):
        records = {str(i): ("ibl_brain_wide_bench_2026", str(i), {"intervals": [(0., 1.), (3., 25.)]})
                   for i in range(391)}
        self.registry = SimpleNamespace(verified_ram_windows=3, preload_windows=Mock(return_value={"sessions": 391}))
        self.base = SimpleNamespace(registry=self.registry, _recordings=records, provenance={"probe_qc": "exclude_fail"})

    def test_one_raw_complete_window_per_session(self):
        seen = []

        def verify(dataset, session, start, end, desc):
            self.assertEqual(os.environ["NUCLR_VERIFY_INDEXED_WINDOWS"], "1")
            self.assertEqual((start, end), (3., 23.))
            self.assertEqual(self.base._recordings[session], (dataset, session, desc))
            seen.append(session)
            self.registry.verified_ram_windows += 1

        self.registry.window = verify
        with patch.dict(os.environ, NUCLR_VERIFY_INDEXED_WINDOWS="0"):
            report = preload_ibl_windows(self.base, 20., workers=6)
            self.assertEqual(os.environ["NUCLR_VERIFY_INDEXED_WINDOWS"], "0")
        self.registry.preload_windows.assert_called_once_with(self.base._recordings, max_bytes=32 * 2**30, workers=6)
        self.assertEqual(seen, list(self.base._recordings))
        self.assertEqual(report["verified_windows"], 391)

    def test_failed_checks_restore_verification_setting(self):
        with patch.dict(os.environ):
            os.environ.pop("NUCLR_VERIFY_INDEXED_WINDOWS", None)
            self.registry.window = Mock(side_effect=AssertionError("changed source"))
            with self.assertRaisesRegex(AssertionError, "changed source"):
                preload_ibl_windows(self.base, 20.)
            self.assertNotIn("NUCLR_VERIFY_INDEXED_WINDOWS", os.environ)
            self.registry.window = Mock()
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                preload_ibl_windows(self.base, 20.)

    def test_worker_and_cohort_guards_precede_reads(self):
        for workers in (0, True, 7):
            with self.assertRaisesRegex(ValueError, "readers"):
                preload_ibl_windows(self.base, 20., workers=workers)
        with patch.dict(os.environ, SLURM_CPUS_PER_TASK="4"):
            with self.assertRaisesRegex(ValueError, "readers"):
                preload_ibl_windows(self.base, 20., workers=5)
        self.base._recordings.pop("0")
        with self.assertRaisesRegex(ValueError, "391"):
            preload_ibl_windows(self.base, 20.)
        self.registry.preload_windows.assert_not_called()
