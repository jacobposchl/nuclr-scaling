"""Preload the IBL-only inductive cohort without advancing any training RNG."""

import os


def preload_ibl_windows(base, duration, *, workers=1):
    if type(workers) is not int or not 1 <= workers <= min(6, int(os.getenv("SLURM_CPUS_PER_TASK", "1"))):
        raise ValueError("Use 1–6 IBL RAM readers within the assigned CPU count")
    records = base._recordings
    if (len(records) != 391 or base.provenance.get("probe_qc") != "exclude_fail"
            or any(ds != "ibl_brain_wide_bench_2026" for ds, _, _ in records.values())):
        raise ValueError("Expected the 391 IBL-only training sessions with failed probes excluded")
    registry = base.registry
    report = registry.preload_windows(records, max_bytes=32 * 2**30, workers=workers)
    # Verify a complete window directly, before constructing the sampler. Going
    # through base.__getitem__ would also consume the random unit dropout draws.
    previous = os.environ.get("NUCLR_VERIFY_INDEXED_WINDOWS")
    before = registry.verified_ram_windows
    os.environ["NUCLR_VERIFY_INDEXED_WINDOWS"] = "1"
    try:
        for dataset, session, desc in records.values():
            for start, stop in desc["intervals"]:
                if start + duration <= stop:
                    registry.window(dataset, session, start, start + duration, desc)
                    break
            else:
                raise ValueError(f"No complete {duration}s verification window for IBL {session}")
    finally:
        if previous is None:
            os.environ.pop("NUCLR_VERIFY_INDEXED_WINDOWS", None)
        else:
            os.environ["NUCLR_VERIFY_INDEXED_WINDOWS"] = previous
    report["verified_windows"] = registry.verified_ram_windows - before
    if report["sessions"] != len(records) or report["verified_windows"] != len(records):
        raise ValueError("Incomplete IBL training window verification")
    return report
