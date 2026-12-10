# Visual Coding optotagging

The standalone VC labeling pipeline reads original Allen NWB files and publishes
an immutable annotation artifact. Processed training recordings exclude the
optotagging block and cannot supply these responses. The pipeline does not edit
shared recordings, existing LOLCAT/benchmark annotations, VB labels, or animal
splits. It does not launch pretraining or decoder evaluation.

## Version 1 protocol

The complete settings are in
[`configs/labeling/allen_vc_optotagging_v1.json`](../configs/labeling/allen_vc_optotagging_v1.json).

1. Start with the units in the current VC inventory. Verify the session,
   genotype, unit ID, and peak channel against the original NWB. Read quality
   metrics from that NWB, including the `quality` field absent from the inventory.
2. Require quality `good`, ISI violations <0.5, amplitude cutoff <0.1, presence
   ratio >0.95, SNR >1, and source firing rate >0.1 Hz. These are the existing VB
   unit-QC settings, not Allen's default VC settings.
3. Select 10 ms pulses (duration tolerance 1 microsecond). Select the highest
   intensity **among those 10 ms pulses within that session**. Do not mix in
   5 ms pulses, and do not select power using another pulse duration.
4. Count raw spikes in baseline [-10, -2) ms and response [1, 9) ms. Both
   windows are 8 ms. Average across selected trials and divide by window duration
   to obtain rates. Count every spike, including multiple spikes within a
   0.5 ms bin; there is no PSTH-bin occupancy approximation.
5. Require response rate / (baseline rate + 1 Hz) >3 and a response-window
   spike on at least 30% of trials. There is no additional absolute rate floor
   or mean-latency gate. Mean first-spike latency is recorded descriptively,
   conditional on responding within the response window.
6. Assign passing units their animal's Pvalb/Sst/Vip class. Otherwise retain
   `Unlabeled`. Wild-type units remain unlabeled; their response-criterion passes
   are recorded as controls. Missing 10 ms pulses produce no labels, with an
   explicit reason. Unknown genotypes and identity inconsistencies are errors.

These are provisional operational thresholds, not a claim of validated label
accuracy or a universal Allen recommendation. Allen's tutorial supports using
10 ms pulses and avoiding onset/offset artifacts, and demonstrates a different,
ratio-only example threshold:
[optotagging tutorial](https://allensdk.readthedocs.io/en/stable/_static/examples/nb/ecephys_optotagging.html),
[unit QC](https://allensdk.readthedocs.io/en/stable/_static/examples/nb/ecephys_quality_metrics.html).

Optotagging positivity does not guarantee usable activity in the non-opto
recording windows. Downstream consumers must retain their existing activity
availability checks. Unit-QC failures remain in the annotation table, with
response metrics unmeasured; they are not silently dropped or called negatives.

## Running

Use an existing allocation authorized for this chat. Do not request a new
allocation or run numerical work on a login node. The user authorized CPU job
12011247 on 2026-12-08; its use ends when that allocation expires.

Prefer existing original NWBs with a local path template. If they are absent,
`--allow-remote` explicitly enables bounded HTTPS reads using the source URLs in
the existing VC stimulus metadata cache. The remote reader requires honored
byte ranges, limits transfer per session, uses a bounded memory cache, and
records hashes of every consumed block. The default transfer cap is 1024 MiB per
session; exceeding it fails rather than silently downloading the full file.

Example full-inventory run (58 sessions, including WT controls):

```bash
srun --jobid=12011247 --overlap -N1 -n1 -c8 \
  /usr/bin/env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/tag_allen_vc.py \
  --allow-remote --workers 8 --diagnostics \
  --work artifacts/.working/vc-optotagging-v1-full
```

For local NWBs replace `--allow-remote` with, for example,
`--nwb-template '/path/to/original/session_{session_id}.nwb'`.
Use `--sessions ID ...` for a session subset. `--unit-ids ID ...` requires
`--purpose validation`; those outputs are not accepted as production label
sources. Work directories must be new. Failed runs retain their state and
completed session outputs; automatic resume is not implemented in version 1.
`--workers` processes independent sessions and must fit within the CPUs assigned
to the job step. `--diagnostics` also saves spikes from -20 to +30 ms around each
selected pulse for every measured unit. It does not change classification.

## Outputs and use

The execution directory contains a status record with separate computation and
W&B publication states. Successful runs publish under `artifacts/analyses/<id>`
and log to `nuclr-scaling/analysis`, including:

- `labels.csv`: all requested units, labels, measured response statistics,
  QC metrics and rejection reasons, source genotype, and identity keys.
- `coverage.csv`: unit/animal coverage by class, all-regions/VIS scope, and the
  published 42/16 cohort boundary. That boundary is for reporting only; no train,
  validation, or evaluation configuration is modified.
- Per-session selected trial tables and `trial_responses.npz`: baseline counts,
  evoked counts, and first-spike latency for each unit and selected trial.
  Unmeasured units have `measured=False` and count sentinel -1.
- With `--diagnostics`, `pulse_spikes.npz` stores event times relative to pulse
  onset, unit and trial indices, unit IDs, and the selected trial count. These
  events support rasters and PSTHs without re-reading remote NWBs.
- Source fingerprints, frozen implementation/configuration, session summaries,
  execution metadata, and an immutable artifact manifest.

`load_label_lookup(artifact_path)` validates a production annotation artifact
and returns rows keyed by `(session_id, unit_id)`.
`join_vc_labels(rows, artifact_path)` explicitly joins labels onto collection
metadata, verifying unit, probe, and region identity. It returns new dictionaries
and preserves other datasets and split fields. Existing decoders continue using
their established label sources until explicitly wired to the new artifact.

## Validation

`scripts/validate_vc_optotagging.py --work <new-working-directory>` runs focused
synthetic checks inside an authorized allocation, leaving `tests/` unchanged.
The checks cover pulse selection, temporal and QC boundaries, low-reliability
bursts, genotype handling, missing pulses, identity mismatches, and NWB-to-output
processing. A separate run of the actual CLI against previously inspected raw
VC units checks the scientific measurements and artifact publication end to end.

Inspect distributions and response traces on development animals before
changing the thresholds; freeze the labeling protocol before decoder evaluation.

## Diagnostic figures

After a full-inventory run with `--diagnostics`, use the artifact ID recorded in
its `status.json`:

```bash
srun --jobid=12011247 --overlap -N1 -n1 -c2 \
  /usr/bin/env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/plot_vc_optotagging.py \
  --artifact-id <full-label-artifact-id> \
  --work artifacts/.working/vc-optotagging-v1-figures
```

This publishes PNGs, individual PDFs, a combined PDF, and supporting tables as a
separate analysis artifact linked to the exact labels. Figures show VIS response
decisions, old/new label yield and attrition, animal coverage, individual rasters,
population response timing, threshold sensitivity, and WT controls. Raster
events must reconstruct the saved baseline and evoked counts for every measured
VIS unit before publication. Example-selection rules and heatmap row identities
are saved, including the normalization used for population plots.

An additional pre-light diagnostic applies the same response gates to a baseline
of [-20, -12) ms and a mock response of [-10, -2) ms, shown descriptively in both
cohorts with the thresholds fixed. Both windows precede the pulse. This measures how frequently background
fluctuations satisfy the gates; it is not a calibrated false-discovery estimate.
The windows are both 8 ms but have a 2 ms gap, versus 3 ms for the actual protocol.

The published 42/16 cohorts are shown descriptively. Threshold sensitivity and
example selection use pretrain animals only. WT response passes remain unlabeled
and diagnose nonspecific responses; they do not establish the false discovery
rate in transgenic animals. Old/new label overlap is not an accuracy metric,
because pulse selection, QC, spike counting, and response thresholds differ.
