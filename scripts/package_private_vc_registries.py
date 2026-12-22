"""Package a reproducible inventory of Betty registries for the private VC repair."""
import argparse
import hashlib
import unittest
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import h5py
import numpy as np

from src.artifacts.store import file_digest, write_json
from src.datasets.allen_sessions import AllenRegistry, text, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    suite = unittest.defaultTestLoader.loadTestsFromNames(["tests.test_allen_intervals", "tests.test_allen_metadata"])
    result = unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful() and result.testsRun >= 16
    configs = Path("configs/registries")
    ds = "allen_visual_coding"
    sid = "816200189"
    private = Path("/vast/projects/dyer1/lab/user/jacob/nuclr-scaling/artifacts/.working/cache/allen_vc_repairs/816200189.h5")
    shared = Path("/vast/projects/dyer1/lab/shared/neural_data/allen_visual_coding_neuropixels_2019/816200189.h5").parent
    sha = file_digest(private)
    assert sha == "ee5c2cd6d3fed168c624a14a0238b269a7ada1f1f38afafd6b920d043628ad09"
    assert file_digest(shared / private.name) == "38ba606bc1cff4dc861173e0d2b48add77d1bd83367191437bf6cd18cfed4bb4"
    with h5py.File(private, "r") as f:
        assert text(f["session"].attrs["id"]) == sid
        times = f["spikes/timestamps"][:]
        units = f["spikes/unit_index"][:]
        assert hashlib.sha256(times).hexdigest() == "262ba266b3f5399dd0b37a820b18d5c1f8787177dbd0d9a0f50bad7d93064f19"
        assert len(times) == len(units) == 51424126
        assert (np.diff(times) >= 0).all()
        idx = f["spikes/timestamp_indices_1s"][:]
        np.testing.assert_array_equal(np.searchsorted(times, times[0]+np.arange(len(idx))), idx)
    packaged, manifests = [], {}
    for config in sorted(configs.glob("parcc_*.json")):
        reg = AllenRegistry(config.resolve())
        if ds not in reg.config["datasets"]:
            continue
        assert reg.spec(ds)["session_paths"] == {sid:str(private)}
        sessions = reg.sessions(ds)
        assert len(sessions) == 58 and sid in sessions
        source = reg.fingerprint(ds, sessions)
        assert len(source["files"]) == 58
        for item in source["files"]:
            session = item["session_id"]
            expected = private if session == sid else shared / (session + ".h5")
            assert Path(item["path"]) == expected and reg.path(ds, session) == expected
            assert item["stimulus_epochs_sidecar_sha256"]
        desc = reg.describe(ds, sid)
        assert len(desc["rows"]) == 634
        grid = list(windows(desc["intervals"], 20., 10., cover_end=True))
        assert len(grid) == 938
        mapping = np.argsort(desc["order"])
        sizes = []
        for a,b in grid:
            left,right = np.searchsorted(times,[a,b])
            assert right>left
            spikes = reg.window(ds,sid,a,b,desc).spikes
            np.testing.assert_array_equal(spikes.timestamps,times[left:right]-a)
            np.testing.assert_array_equal(spikes.unit_index,mapping[units[left:right]])
            sizes.append(len(spikes.timestamps))
        manifests[config.name] = dict(sha256=file_digest(config), sources=source, windows=len(grid),
                                      min_events=min(sizes),median_events=int(np.median(sizes)))
        packaged.append(config)
        print("Verified", config.name, len(sessions), len(grid), min(sizes), flush=True)
    assert len(packaged)==3
    manifest = out/"manifest.json"
    write_json(manifest,dict(script=file_digest(__file__),private_sha256=sha,
                            private_file=str(private),tests=result.testsRun,registries=manifests))
    dest=out/"vc_registries.zip"
    with ZipFile(dest,"w",compression=ZIP_DEFLATED) as z:
        for path in [manifest]+packaged:
            z.write(path,path.name)
    outputs=[dict(versionId=file_digest(dest),path=dest.name,kind="analysis")]
    try:
        from eden_compute.manifest import write_manifest
    except ImportError:
        write_json(out/"eden-artifacts.json",dict(inputs=[],outputs=outputs))
    else:
        write_manifest(inputs=[],outputs=outputs,output_dir=out)
    print("Packaged",outputs,flush=True)


if __name__=="__main__":
    main()
