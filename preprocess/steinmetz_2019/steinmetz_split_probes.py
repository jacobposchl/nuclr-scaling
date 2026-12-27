# Adapted from nerdslab/nuclr, commit e46b3410ee019fd12a343868181c98fc8c32a578.
# SPDX-License-Identifier: Apache-2.0
# Local changes expose a reusable API and make the CLI paths configurable.
# pyright: reportAttributeAccessIssue=false

from pathlib import Path
import copy
import h5py
import numpy as np
import argparse

from torch_brain.data import Data, IrregularTimeSeries, Interval


def split_session(session_file: Path, output_dir: Path) -> list[Path]:
    """Write one NuCLR HDF5 per probe, preserving the original unit IDs."""
    output_dir.mkdir(exist_ok=True, parents=True)
    outputs = []
    with h5py.File(session_file, "r") as f:
        data = Data.from_hdf5(f, lazy=False)
    probes = np.unique(data.units.probe_id)
    print(f"Opened {session_file}, found {len(probes)} probes")

    for i, probe in enumerate(probes):
        new_data = copy.deepcopy(data)

        new_data.brainset.id = "steinmetz_2019_probes"
        new_data.session.id = f"{data.session.id}_p{i}"

        unit_mask = new_data.units.probe_id == probe
        new_data.units = new_data.units.select_by_mask(unit_mask)

        old_unit_idx = np.arange(len(data.units))[unit_mask]

        unit_idx_remap = np.zeros(len(data.units), dtype=int)
        unit_idx_remap[old_unit_idx] = np.arange(len(old_unit_idx))

        # Spikes
        spike_mask = np.isin(new_data.spikes.unit_index, old_unit_idx)
        new_timestamps = data.spikes.timestamps[spike_mask]
        new_unit_index = unit_idx_remap[data.spikes.unit_index[spike_mask]]

        # Find places where probe was dropped
        step = 1.0
        invalid_domain = Interval(0.0, 0.0)
        nspikes_bin = np.bincount(np.floor(new_timestamps / step).astype(int))
        for bin_idx, nspikes in enumerate(nspikes_bin):
            if nspikes == 0:
                invalid_domain |= Interval((bin_idx - 1) * step, (bin_idx + 2) * step)
        invalid_domain = invalid_domain.coalesce(1.0)

        valid_domain = Interval(new_timestamps[0], new_timestamps[-1])
        valid_domain = valid_domain.difference(invalid_domain)
        valid_time = (valid_domain.end - valid_domain.start).sum()
        assert valid_time > 0.0

        new_data.spikes = IrregularTimeSeries(
            timestamps=new_timestamps,
            unit_index=new_unit_index,
            domain=valid_domain,
        )
        setattr(new_data, "_domain", valid_domain)

        new_fname = output_dir / f"{new_data.session.id}.h5"
        new_data.save(new_fname)

        print(f"Written to {new_fname}: {valid_time=}, {len(new_data.units)=}")
        outputs.append(new_fname)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session_file", type=Path)
    parser.add_argument("--input_dir", type=Path, default=Path("../data/processed/steinmetz_2019"))
    parser.add_argument("--output_dir", type=Path, default=Path("../data/processed/steinmetz_2019_probes"))
    args = parser.parse_args()
    split_session(args.input_dir / args.session_file, args.output_dir)


if __name__ == "__main__":
    main()
