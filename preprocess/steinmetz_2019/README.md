# Steinmetz 2019 spike preprocessing

These files adapt the [NuCLR preprocessing scripts](https://github.com/nerdslab/nuclr/tree/e46b3410ee019fd12a343868181c98fc8c32a578/preprocess/steinmetz_2019) from Arora et al., *Know Thyself by Knowing Others*, NeurIPS 2025. The upstream code is licensed under [Apache 2.0](LICENSE). The session list is unchanged. This revision uses `torch_brain.data` in place of the paper tag's separate `brainsets` and `temporaldata` packages.

The local versions expose two functions, keep the original CLI arguments, add configurable probe directories and convert pandas labels to a NumPy array for compatibility with pandas 3. Neither module performs I/O on import.

## Inputs and outputs

Use extracted sessions from the [original sorted-spike release](https://figshare.com/articles/dataset/Dataset_from_Steinmetz_et_al_2019/9598406). Each of the 39 directories in [session_ids.txt](session_ids.txt) must contain `spikes.times.npy`, `spikes.clusters.npy`, `clusters.probes.npy`, `clusters.peakChannel.npy`, `clusters.depths.npy` and `channels.brainLocation.tsv`.

For example, with `Path` arguments and fresh output directories, call

```python
from preprocess.steinmetz_2019.prepare_data import prepare_session
from preprocess.steinmetz_2019.steinmetz_split_probes import split_session

session = prepare_session(raw_dir, processed_dir, "Cori_2016-12-14")
probes = split_session(session, probe_dir)
```

This writes `cori_20161214.h5` and one HDF5 file per probe. Probe suffixes `_p0`, `_p1`, etc. follow the sorted unique source probe IDs. The files retain the original `units/probe_id` and session-wide unit IDs. Spike unit indices refer to the local unit table in each file.

## Upstream conventions

- Cluster indices start at zero and must be contiguous after sorting spikes and slicing to the half-open interval from zero to the maximum spike timestamp.
- Peak channels are one-based. Subtracting one selects the row in the channel table. `units/brain_area` retains the original `allen_ontology` acronym alongside `ccf_ap`, `ccf_dv` and `ccf_lr`. The loader does not group areas or filter units by anatomy or quality.
- Probe splitting excludes empty one-second bins and a one-second margin on each side from the sampling domain, then applies the original `coalesce(1.0)` rule. Sample only within valid intervals. The file still contains all spike rows for that probe from the prepared session.

## Full release

Run `python -m scripts.prepare_steinmetz --root /path/to/steinmetz_2019` with the project environment on a compute node. The driver uses curl to resume the archive under `raw/`, verifies its size and Figshare MD5, and unpacks all 39 sessions under `raw/sessions/`. It streams the nested tars without keeping separate copies.

The driver publishes `processed/` after reopening the HDF5s and checking anatomy, sampling intervals, event times and unit mappings against the ALF inputs. The two HDF5 directories are `steinmetz_2019/` and `steinmetz_2019_probes/`. The manifest includes counts by area and hashes. Join the companion `units.csv` by unit ID or by probe filename stem and zero-based local unit index. The Phy annotation column is blank if the source lacks that file. All counts refer to spike-sorted clusters before quality selection.

If interrupted, first inspect the existing job and its outputs. A retry can reuse the verified ZIP and the matching extracted inventory. The driver refuses to replace a published processed directory.
