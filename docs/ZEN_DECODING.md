# ZEN behavioral decoding

Dated results below retain their original path labels. Resolve those historical
paths through `artifacts/catalog/locations.json`; current launch examples write
under `artifacts/.working/`.

## Current reference replication (December 11)

`train_zen_vb` now reproduces the original Allen reward task: **0 to +0.8
seconds after change**, all finite-change trials in the active block, a finite
reward timestamp as the binary label, and a readout query at +0.4 seconds.
Held-out evaluation uses the final `floor(0.4 * n)` eligible trials per recording.
The local cohort contains 19,974 training, 4,520 validation, and 1,596 test trials
across the unchanged 73/15/15 recording split.

Direct batches of 128, 25 persistent workers, and the original optimizer schedule
give 156 updates per epoch and 1,560 warmup updates. `zen_reference_behavior: true`
intentionally preserves the original EMA evaluation bug: the EMA copy remains
in training mode, so its dropout stays active during validation and test.
Metrics retain the model output dtype, including bf16 sigmoid rounding near the
classification threshold. The decoder class matches the reference source
fingerprint, including complete 200 ms patches and the original spike binning.
The earlier partial-patch implementation is retained in completed run snapshots.

The reference mode rejects gradient accumulation or nonreference trial windows,
and resumption rejects changes to this behavior or worker settings. Other decoder
configurations keep their previous deterministic EMA evaluation. The GPU validator
replays RNG state to verify reference predictions without disabling dropout.
`scripts/run_zen_vb_paper.py` requires validation at the original batch/worker
settings before running the paper-cache comparison and retaining its selected model.

Forty focused tests and batch-128 GPU validation with 25 workers passed. The
validation checked every sampling window, representative sliced labels, neuron
coverage, finite gradients, and reproducibility with the EMA dropout RNG replayed.
Peak allocated GPU memory for those bounded batches was 22.67 GiB.
The full run under `paper-seed42-0.8s-20261211-reference/` and its
`paper-seed42-0.8s-20261211-reference-allocator/` retry both exhausted GPU memory
in the first epoch while another process held 5.96 GiB. These attempts produced
no completed evaluation epoch; their logs and frozen runtimes are retained.

After the suspended fold-2 process was terminated with user approval, the same
validated snapshot was launched under
`paper-seed42-0.8s-20261211-reference-gpu-free/` (run ID `y860ej3x`).
It retains direct batch 128, 25 workers, and `expandable_segments:True`; the
run directory contains its live status, logs, and validation-selected outputs.
The paper control completed with early stopping after epoch 21. Validation
selected epoch 11: mean balanced accuracy was 0.867455 on validation and
0.841815 on held-out recordings. Results are published as analysis
`94dd4f2b678f4178feeee536ec96b2143d99cc27a463b2bdb6b2f10e642cee70`.

The VB-only E5/E10/E20/E30/E112 follow-up is configured in
`configs/analyses/zen_vb_reward_reference_epochs.json` and runs sequentially under
`vb-epochs-20261211-reference-r2/`. Each encoder checkpoint gets a newly audited
collection, batch-128 GPU validation, and one seed-42 reference decoder run.
The queue retains selected checkpoints and renders validation/test learning
curves plus selected held-out performance after all five runs finish.

The old filtered-trial collections cannot be reused for this trial split:
their embedding windows overlap the new held-out block in 3 of 15 recordings.
The new extraction uses the same fixed pretrained checkpoints and 20-second
windows with a 10-second stride, ending exactly 20 seconds before the first
reference test trial. All five plans cover 103 recordings, 72,370 neurons, and
35,063 windows. Decoder startup checks the protocol, trial metadata hashes,
and held-out guard. Thirty-one focused queue, extraction, and decoder tests
passed. An initial queue launch failed before GPU work because the extraction
entry point lacked its project import path; that was corrected before the
`-r2` launch, and the failed launch remains preserved.

The separate `reference-analysis-runtime/` supervisor waits for that queue to
finish, then audits checkpoint selection, compares the common post-warmup epoch
range, and writes paired recording differences. A descriptive 0.5-percentage-point
validation tolerance exposes sensitivity among near-best decoder epochs without
selecting on held-out scores. `reference-analysis-status.json` and
`reference-analysis.json` track completion and the resulting tables. The analysis
runs on CPU with remote sync disabled. All five decoder runs and the analysis
completed. At each run's validation-selected decoder checkpoint:

| NuCLR epoch | Decoder epoch | Validation balanced accuracy | Held-out balanced accuracy |
| --- | --- | --- | --- |
| 5 | 8 | 87.02% | 76.90% |
| 10 | 23 | 87.38% | 84.81% |
| 20 | 26 | 87.48% | 84.18% |
| 30 | 23 | 87.05% | 85.80% |
| 112 | 20 | 87.20% | 85.93% |

The user selected **E20** as the reference for variants, based on its highest
validation score. The maximum validation gap across encoder checkpoints is
only 0.46 percentage points, with one decoder seed. E5's selected epoch precedes
its held-out plateau; its decoder epochs 11–18 average 84.75% held-out accuracy.
Final learning curves are analysis
`8ba9791a3e6a616cd54927601f637afacf64aa40b411691a1e3f21083d6caf63`;
the checkpoint analysis is
`631c4e5fe9e20a5ae03a90a4a854612ba810585c00edeff3df62f44041f7c834`.

## E20 Allen VBN CCF variant (December 12)

`train_zen_vb_ccf` adds the existing projected CCF sinusoidal features to the
fixed E20 NuCLR embeddings. It inherits the baseline decoder settings, seed 42,
direct batch 128, 25 workers, 30-epoch maximum, early stopping, and reference EMA
dropout behavior. The coordinate join now supports Allen VBN's native AP/DV/ML
fields, checks exact namespaced neuron IDs and source coordinates, and preserves
neurons without usable locations through the learned unknown-location vector.

The coordinate artifact is
`49a7260ac5a757068b14fd56bd3c41da8868d580cb05d43118171b6316a6a58c`:
69,887 of 72,370 neurons have usable locations; 2,480 are missing and 3 are
outside atlas bounds. The E20 embedding collection remains
`5bb9891dd4d68ed405c7ee634623f8a937c47835e7ef87592667f7a5e41237ec`.

`scripts/run_zen_vb_ccf.py` compares scientific settings to the completed no-CCF
baseline, requires bounded GPU validation with identical embedding provenance,
and retains the validation-selected checkpoint with both embedding and coordinate
parents. Its frozen run is under
`artifacts/.working/pretraining/zen-vb-ccf/reward/e20-20261212-reference/`;
`run-status.json`, `validation/validation.json`, and `training.log` track progress.
Remote sync is disabled. Eighteen focused coordinate, CCF, reference-behavior,
and queue tests passed before launch.

## Completed 0.7-second paper control (December 11)

The paper cache `/home/jposchl/zen/repo/embeddings/seed_42_dqysthuf.pt` is used
by the seed-42 control under
`artifacts/.working/pretraining/zen-vb/reward/paper-seed42-0.7s-20261211-effective128/`.
It used the same decoder, filtered −0.45 to +0.25 second trials, effective batch
128 from two micro-batches of 64, optimizer schedule, EMA, and validation-only
checkpoint selection as the E5/E10/E20/E30/E112 comparison. Only the embedding
source changed. This was a 0.7-second experiment, not an exact reproduction
of the original 0.8-second change-aligned protocol.

`unit_encoder=zen_vb_paper` with `unit_encoder.embs_path` loads the legacy cache
directly, preserves its values through the original float32 cast, and requires
complete neuron coverage. Startup verifies the cache's recording splits,
finite 256-dimensional vectors, and stated 20-second window/10-second stride/
20-second guard metadata. Its exact extraction timestamps are unavailable and
are explicitly recorded as unverified; the stricter collection audit remains
required for our extracted collections. All 72,370 neurons matched, 17 focused
tests passed, and batch-64 GPU validation passed on training, validation, and
held-out data before launch.

The run completed 30 epochs and selected decoder epoch 29: validation balanced
accuracy 0.745041 and held-out balanced accuracy 0.727573. The frozen launcher,
validation report, log, scores, and source snapshot remain in that run directory.

## Historical 0.7-second VB comparison (December 11)

The frozen runtimes for these runs used stored filtered reward trials from **−0.45 to
+0.25 seconds** relative to stimulus change, with the binary hit target queried
at change time (0.45 seconds into the window). Training and validation use all
eligible trials in their separate recording lists; held-out evaluation uses the
stored chronological test partition. Raw trial metadata independently verifies
the filters, labels, timing, and partitions before training.

The frozen VB encoder at epoch 112 (50,176 optimizer steps) supplies collection
`1a62a5088470e736ce08dc124736df77a991d7ff579121fa63319e31b092db84`.
Its means use 20-second contexts every ten seconds over active behavior; held-out
embedding extraction ends twenty seconds before the first reward test window.
Training checks that the collection and decoder use identical trial metadata
and recording splits. These historical runs use their saved runtime snapshots;
the current default is the original change-aligned protocol described above.

The decoder keeps 20 ms bins and 200 ms patches. Its final partial patch contains
100 ms of observed activity and 100 ms of zero padding, with no activity read
beyond the 0.7-second window. This is the agreed 0.7-second experiment, not an
exact reproduction of the paper's 0.8-second window.

The seed-42 run uses batch 64, four workers, the existing 30-epoch schedule,
EMA evaluation, and validation patience ten. Its launch script, log, validation
report, results, and checkpoints are under
`artifacts/.working/pretraining/zen-vb/reward/vb-e112-0.7s-seed42-20261211-batch64/`.
W&B is disabled for this local run. Before launch, 28 focused tests and a
batch-128 GPU validation passed, including all 22,566 trial windows across
73 training, 15 validation, and 15 held-out recordings.
The first batch-128 attempt exhausted GPU memory during training while another
job held 6 GB, so seed 42 was restarted from initialization at batch 64. The
failed attempt's log remains in the sibling directory without `-batch64`.

The batch-64 run completed all 30 epochs. Validation selected epoch 25, with
mean balanced accuracy 0.735330 on validation and 0.711258 on held-out test
recordings. It made 269 optimizer updates per epoch.

The follow-up uses seed 42 from initialization with `batch_size=128` and
`micro_batch_size=64`, under
`artifacts/.working/pretraining/zen-vb/reward/vb-e112-0.7s-seed42-20261211-effective128-micro64/`.
Two micro-batches contribute to one target-count-weighted mean loss. Clipping,
AdamW, and the learning-rate scheduler run once per effective batch; EMA also
updates once, retaining the source's pre-optimizer ordering. The same incomplete
effective batch as direct batch-128 training is dropped, yielding 134 updates
per epoch and 1,340 warmup updates over ten epochs. Evaluation uses batches of
64 without accumulation. This preserves the effective batch and update schedule;
dropout and floating-point differences can still change the exact trajectory.
Thirty-two focused tests passed, including equivalence of gradients, clipped
updates, optimizer state, and EMA for combined versus accumulated batches,
unequal target counts, rejected samples, and the dropped remainder.

The effective-128 E112 run completed 30 epochs and selected decoder epoch 28:
validation balanced accuracy 0.729951 and test balanced accuracy 0.699223.
The E5/E10/E20/E30 comparison uses the same seed, accumulated batches,
schedule, and corrected extraction domains. Its inputs and output locations
are in `configs/analyses/zen_vb_reward_epochs.json`; the sequential runner is
`scripts/run_zen_vb_epoch_queue.py`. It executes a frozen source snapshot under
the configured runtime directory.

For this queue, `ckpt.every_n_epochs=null` and `ckpt.publish_best=false` keep
rolling `last.pt` and validation-selected `best.pt` files without publishing
every epoch or intermediate selection. After each successful run the queue
publishes the final selected checkpoint. All epoch metrics are retained.
After all four runs, `scripts/plot_zen_vb_epochs.py` verifies matching protocols,
recomputes recording means, checks validation-only selection, and generates
two PNG figures plus CSV tables including the effective-128 E112 baseline.

## VB reward port

`train_zen_vb` adapts the original ZEN `train_zs_allen_vbn` configuration and
`scripts/allen_vbn/average_embs/pretrain_nuclr.py` workflow. Source fingerprints
and reference settings are saved in `configs/references/zen_vb_reward.json`.
The VB dataset implementation and recording lists are reused unchanged.
On December 3, the port passed 30 tests and bounded GPU validation on existing
B200 job `11531012`, after joint 10M embedding extraction completed. The tested
collection was joint 10M E30,
`26218463ef036985ba54d317b50c9fef77df596cae149a65afb86f0d73f429de`.
One optimizer step plus validation/test forwards passed at batch 2 with two
workers and batch 128 with 25 workers. The full seed-42 run was launched on
December 3 in existing B200 allocation `11531012`, using that frozen validated
runtime, batch 128, and the reference schedule of at most 30 epochs with
validation patience ten. W&B:
[joint 10M E30 VB reward](https://forge.coreweave.com/wandb/nuclr-scaling/pretraining/runs/oh125tn5).
The launcher, configuration, status, results, and checkpoints are under
`runs/zen-vb/reward/joint10m-pretrain537-e30-seed42-20261203/`.

Every source-retained neuron matched: 49,512 training, 10,849 validation and
12,009 test, with zero missing embeddings. The fixed splits contain 38, 8 and
8 disjoint animals. All 26,090 selected windows matched the independent trial
metadata, and 309 representative sliced labels matched their trial rewards.
EMA evaluation was deterministic and the frozen embeddings received no
gradients. Batch 128 used 22.67 GiB peak PyTorch-allocated GPU memory across the
tested batches; this is not a worst-case memory bound or a full-epoch timing.
Reports, logs and the frozen tested source are under
`runs/zen-vb-validation/reward-joint10m-e30-20261203-11531012/`.
An initial test-fixture domain omission was corrected before the successful pass.

The task is rewarded versus unrewarded trials from 0.8 seconds of neural
activity after a finite stimulus change, intersected with the active task block.
The label is whether the corresponding trial has a finite reward timestamp.
Training and validation use all eligible windows in their separate recording
lists (73 and 15 recordings); test uses the final `floor(0.4 * n)` eligible
windows in each of the 15 eval recordings. No labels from eval recordings are
used for fitting or checkpoint selection. At startup, the protocol checks the
reference split fingerprints, file presence, recording identities and animal
separation, and saves trial metadata fingerprints and counts.

Use our all-region source data and frozen per-neuron collection means. The
collection must be specified explicitly; only `allen_visual_behavior` rows
are loaded, with exact session/unit-ID matching and no missing-neuron padding.
VB does not have IBL's `qc_neural` field: all source-retained VB neurons are
checked for embedding coverage. The inherited QC transform still removes
`FAIL` units if that field is present. Training retains the reference unit
dropout. This is not a claim of identical data populations or scores to the
historical ZEN runs.

The reference decoder is unchanged: dimension 256, four heads, eight encoding
and four decoding layers, 20 ms bins and 200 ms patches. VB uses batch **128**,
seed 42, at most 30 decoder epochs, ten warmup epochs, peak LR 0.0005, AdamW
weight decay 0.0001, EMA 0.999, and validation patience ten. The source launcher
also supports seeds 43 and 44; this port defaults to one seed. Checkpoint
selection uses mean validation balanced accuracy. Test scores are averaged
across recordings. The existing deterministic EMA evaluation, checkpoint
resumption and local per-recording metrics are preserved. W&B defaults online
for full training runs. Code, Git diffs, plots and decoder outputs stay local.

### Validation after extraction

Run only in an existing authorized GPU step, after the extraction supervisor
reports `completed`. The validator checks that state before GPU imports when
`--after-extraction` is supplied. It does not allocate resources or wait in the
background. Set `COLLECTION_ID` to a verified completed collection from
`artifacts/.working/extraction/joint10m-pretrain537-all-epochs-20261203/collections.json`.
The same config accepts the other encoder variants' completed collections.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/.validation-deps/zen-venv:$PWD${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -m unittest discover -s tests -p 'test_zen*.py' -v
.venv/bin/python scripts/validate_zen_decoder.py \
  --dataset vb --collection-id "$COLLECTION_ID" \
  --artifact-root "$PWD/artifacts" \
  --after-extraction runs/joint10m-posttrain-extraction-20261203/supervisor-status.json \
  --batch-size 2 --num-workers 2 --output artifacts/.working/validation/zen-vb-validation/reward-batch2
```

The bounded validator checks all sampling intervals against independent trial
metadata and representative sliced reward labels for every recording, then
takes one optimizer step and validation/test forward passes. It checks frozen
embeddings, finite gradients, and repeatable EMA predictions. W&B is disabled.
A subsequent check at batch 128 with workers checks that larger setting;
neither check establishes a worst-case memory bound or a full-epoch runtime.

After validation, an equivalent full training invocation is:

```bash
.venv/bin/python train.py --config-name train_zen_vb \
  unit_encoder.collection_id="$COLLECTION_ID" artifact_root="$PWD/artifacts" \
  output_dir=artifacts/.working/pretraining/zen-vb/reward/CHOSEN_ENCODER_EPOCH_seed42
```

The launched run uses the frozen validation runtime and verifies its source,
embedding provenance, and data protocol before training. Full-recording
embedding means include unlabeled test-session activity, even when the NuCLR
encoder was pretrained without eval animals. The current task is zero-shot
reward decoding; per-recording finetuning and CCF comparisons are separate.

## CCF reward comparison

The optional `train_zen_ibl_ccf` configuration uses the same reward decoding
protocol and frozen NuCLR embeddings as `train_zen_ibl task=reward`. Its separate
decoder adds anatomical features to the neuron tokens. The original decoder
class and configuration remain unchanged. The bounded with/without-CCF reward
validation passed on job `11412939`; see `scripts/validate_zen_ccf.py` for the
checks and `runs/zen-ccf-validation/reward-11412939/summary.json` for the report.
This is implementation validation, not a measured CCF performance improvement.

Coordinates use one shared convention: continuous Allen CCF `(AP, DV, ML)` in
micrometers. `scripts/build_ccf_coordinates.py` creates a versioned, immutable
metadata artifact from all registered VB, VC and IBL sessions. It preserves raw
coordinates, anatomical quality and missing-value reasons. It reads no spikes
and modifies no shared source files. Its manifest fingerprints the consumed
metadata and implementation. Units are joined by dataset, recording and exact
local neuron ID, never by row position.

The IBL conversion is the unscaled Allen affine used by
[`iblatlas.AllenAtlas.xyz2ccf`](https://docs.internationalbrainlab.org/_autosummary/iblatlas.atlas.html#iblatlas.atlas.AllenAtlas.xyz2ccf).
The validation runner compares every finite IBL coordinate with the reference
library using `get_bc`, without downloading or loading atlas volumes. Coordinates
are never clipped, rounded to voxels, mirrored, or centered per recording.
Bounds checks do not establish brain tissue membership or registration accuracy.

The initial encoding uses seven fixed wavelengths: 32,000, 16,000, 8,000, 4,000,
2,000, 1,000 and 500 micrometers. Each axis contributes sine and cosine at every
wavelength, giving 42 features. A learned linear projection adds these features
to the existing NuCLR readin and spike patch tokens. Frequencies are an initial
experimental choice, not selected using test performance. NuCLR stays frozen.

Missing coordinates, Allen all-zero sentinels, positions outside atlas bounds,
and failed anatomical alignment receive a shared learned unknown-location
vector. Warning alignments are retained by default; setting
`ccf.include_warnings=false` masks them. IBL `(0,0,0)` is bregma and remains valid.
All neurons selected by the existing neural QC and dropout policy remain in
the decoder. Coordinate masking changes only the anatomical input. ID lookup
happens after neuron filtering/reordering; workers hold only CPU arrays. At
startup the artifact is checked against every decoder recording's source
coordinates and QC annotations. Artifact identity, wavelength choices, mask
policy and coverage are saved in `ccf.json` and checkpoints; changing them on
resume is rejected.

The completed IBL-only E10 no-CCF reward baseline is run `xxq1w39m` under
`runs/zen-ibl/nuclr-ibl-e10-reward-full-20261126/reward/results`. It selected epoch
28 using validation balanced accuracy and achieved mean test balanced accuracy
0.838802943969595. Use the same `zen_nuclr_ibl_e10` embeddings, seed 42, batch 512,
30-epoch schedule, splits and QC for the full CCF comparison. The existing
encoder-exposure limitations described below apply to both variants.

Inside an **existing, explicitly authorized GPU step**, the bounded validation
command is:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/.validation-deps/zen-venv:$PWD${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python scripts/validate_zen_ccf.py \
  --expected-job-id "$SLURM_JOB_ID" \
  --output artifacts/.working/validation/zen-ccf-validation/reward
```

This runs synthetic coordinate/decoder tests, builds and verifies the shared
coordinate artifact, checks IBL's reference conversion, and performs one
optimizer step plus validation/test forwards **for each variant** at batch 2
with two loading workers. It checks CCF gradients, deterministic EMA evaluation,
masked-location invariance, and compatibility with the saved baseline. It does
not train a full epoch or measure a CCF decoding score. The reference library
must be installed (`iblatlas`); the optional isolated installation location is
`.validation-deps/ccf-reference`, overridable with `--reference-path`.

Once validation passes, a full experiment can use the coordinate artifact ID
recorded in the validation summary:

```bash
.venv/bin/python train.py --config-name train_zen_ibl_ccf \
  ccf.artifact_id=COORDINATE_ARTIFACT_ID task=reward \
  unit_encoder=zen_nuclr_ibl_e10 zen_reference_behavior=false
```

Full training is a separate action. An additional batch-512 CCF check passed
on the allocated B200, using 22.14 GiB peak PyTorch-allocated GPU memory across
the tested train/validation/test batches. This is not a worst-case memory bound
over all batches. Its report is
`runs/zen-ccf-validation/reward-11412939/with_ccf_batch512/validation.json`.
On another workstation, copy the coordinate
artifact and frozen embedding collection as well as the IBL data, install the
dependencies, and set `data_root`/`artifact_root` for that host. These payloads
are not supplied by a Git pull. The coordinate builder is guarded for Slurm;
an already-built artifact can be consumed by the decoder on a local GPU.

The validated shared coordinate artifact is
`d3120c193cab70c4bcc363d204778ab97ae1d46b793aadbba194eac6ba69af42`.
All 67,160 finite IBL coordinates agree with `iblatlas` 1.3.1 to within
`3.64e-12` micrometers. Twenty-seven coordinate, CCF, configuration and baseline
decoder tests passed. For the fixed ZEN splits, usable anatomical inputs are:

| Split | Retained neurons | Usable CCF | Masked alignment failures |
| --- | ---: | ---: | ---: |
| Train | 36,530 | 34,569 | 1,961 |
| Validation | 5,682 | 5,489 | 193 |
| Test | 3,778 | 3,432 | 346 |

Warning alignments remain included. No additional neurons were dropped.

## IBL decoding with frozen ZEN embeddings

The default `train_zen_ibl` workflow follows workstation ZEN `main` at
`5090787b6fe099109dddbd8dd484d4db109ed22a`. Extract one new cache for each
encoder checkpoint and reuse it for whisker motion energy, wheel speed and
reward. Existing full-recording means include activity from the test period.
They are unsuitable for this comparison.

- `scripts/extract_zen_ibl.py` follows ZEN's `scripts/ibl_benchmark/extract_unit_embs.py`.
  For both recording groups it intersects the union of train and validation
  intervals with the spike domain. It preserves gaps and rejects any overlap
  with test intervals in evaluation recordings. The v0.1.0 mapping uses
  `pretrain_*` and causal `ts1_*` intervals, respectively.
- With the 20 s NuCLR checkpoints, the sequential sampler steps by 10 s,
  drops short intervals and includes the final window ending at the interval
  boundary. Extraction applies neural QC, uses bfloat16 autocast and averages
  observations per neuron in float64. The `.pt.json` file records intervals,
  observation counts and checkpoint and cache hashes.
- The frozen lookup uses neuron IDs. Missing IDs and NaN coordinates map
  to zero. The decoder reports coverage and warns about absent IDs, even
  if a whole split is unmatched. Check these counts before interpreting scores.
- Validation and test keep **EMA decoder dropout active**. Repeated evaluation
  can give different scores. Metrics receive stitched predictions and targets
  in their original dtypes. Training uses direct batches of 512.
- Normalization is recording-specific. Wheel speed uses the recording's
  train-domain movement samples. Whisker motion energy uses the stored
  `pretrain_normalize` or `ts1_normalize` statistics. Reward is binary and
  unnormalized. The continuous tasks therefore use calibration information
  from each held-out recording.

The lab's three reference runs document the decoder settings.

- [Whisker motion](https://forge.coreweave.com/wandb/nuclr_zeroshot/final_may01_whisker/runs/x9wfiirx)
- [Wheel speed](https://forge.coreweave.com/wandb/nuclr_zeroshot/final_may01_wheel_speed/runs/1y4kil8m)
- [Reward](https://forge.coreweave.com/wandb/nuclr_zeroshot/final_may01_reward/runs/40v2mt1m)

The sanitized configurations retrieved from W&B are saved in
`configs/references/zen_ibl_may01.json`, together with fingerprints of the source
files read from `/vast/projects/dyer1/lab/user/jacob/zen/repo`.

## What is trained

The decoder receives **one second of spikes plus a frozen embedding for each
neuron**. Spikes are binned at 20 ms and grouped into 200 ms patches. Each patch
receives its neuron's embedding; a transformer predicts behavior at the query
times. It is not a behavioral probe of neuron embeddings alone.

The three tasks train separate decoders. Whisker motion and wheel speed use MSE
and report per-recording R², Pearson correlation, and the reference's affine
matched R². Reward uses binary cross-entropy and reports balanced accuracy,
macro average precision, AUROC, and macro F1. Scores are averaged across
recordings, not pooled across all time points. The primary validation metric
(R² or balanced accuracy) selects the best checkpoint; test scores never select
the checkpoint. Overlapping predictions are averaged at matching timestamps,
as in ZEN.

The default architecture and optimization match all three saved W&B configs:
256-dimensional transformer, four heads, eight encoding layers, four decoding
layers, batch 512, seed 42, 30 epochs maximum, AdamW, peak LR 0.0005, ten warmup
epochs followed by cosine decay, weight decay 0.0001, and EMA decay 0.999.
Validation patience is ten epochs. The source's EMA update ordering is retained.
Batch 512 is the reference setting, **not a memory-fit result for our current
release/GPU**; validate it before a full run.

## Fixed recording and animal splits

The existing `src/datasets/ibl_benchmark/zs_behavior_rid_split.py` is identical
to ZEN's list. No new random split was generated.

| Decoder split | Recordings | Animals | Source folder | Behavior intervals |
| --- | ---: | ---: | --- | --- |
| Training | 288 | 94 | `pretrain` | Eligible task intervals across each recording |
| Validation | 40 | 12 | `pretrain` | Eligible task intervals across each recording |
| Test | 29 | 13 | `eval` | Eligible task intervals within the causal `ts1_test_domain` |

Recordings and animals are disjoint between all three splits. The metadata
audit checks these properties, the reference split hash, and file presence.
Whisker/wheel use the movement intervals; reward uses reward-aligned intervals.
Recordings without eligible behavior intervals are listed in the result file.
The original task normalization policy is retained, including the use of
allowed training-partition behavior statistics for held-out recordings where
the loader requires them.

The default root is the same `v0.1.0/selected_units` release used for our
pretraining and embedding extraction. Override `IBL_DATA_ROOT` or `data_root`
to use a different release deliberately. QC-failing probes are removed. Training
uses the reference unit dropout; validation/test do not. The wrapper retains
the preceding 20-second context and inactive-unit filtering even when neuron
embeddings are cached, preserving the reference sample eligibility rule.

The released files use a newer schema than the original ZEN loader. The explicit
`dataset.schema=bwb_v0.1.0` setting maps movement intervals to `movement_window`,
continuous values to `wheel.wheel_speed` / `whisker.whisker_motion_energy`, and
whisker normalization to the corresponding `pretrain_normalize` or
`ts1_normalize` fields. Held-out recordings use the **causal** `ts1_*_domain`
partitions, never the interleaved `ts2_*_domain` partitions. This mapping follows
the release pipeline's documented schema. `dataset.schema=zen` retains the
original names for older files. Matching architecture and run settings does
not establish exact reproduction across these processed-data releases.

Both historical E10 encoders were pretrained
using all IBL sessions, including the decoder test recordings. Their existing
collections average full-recording neural windows, including evaluation-time
activity. Thus this compares held-out behavioral decoding with unsupervised
exposure to those recordings; it does not establish strict generalization to
animals unseen by the encoder. A strict benchmark would require compatible
encoder-pretraining and embedding-extraction restrictions. The original cache's
extraction domains have not been audited, so its exact provenance should not be
inferred from newer extraction scripts in ZEN.

## Historical embedding sources

To reproduce the earlier E10 runs, specify the corresponding `unit_encoder`
preset and `zen_reference_behavior=false`. The queue and validator apply this
setting automatically for historical presets.

| Preset | Encoder pretraining | Cache |
| --- | --- | --- |
| `zen_nuclr_ibl_e10` | NuCLR, IBL only, E10 | Collection `6611b70c9da3c6c5cd5bd77e8950d0309f2fcb34544b76293a2585480193678e` |
| `zen_nuclr_scaled_e10` | NuCLR, VB + VC + IBL, E10 | Collection `59658f60a138831d9ae27777b278d8f5557d8caab2e9abf208c41f20f753d914` |

Both historical collections contain all 357 decoder recordings. Runtime preflight
also checks every QC-retained neuron, not just the recording IDs. Collection
rows are matched by recording and original unit ID, never by row position.
Only the IBL unit means are read from the scaled collection; the much larger
per-window embedding arrays are not loaded or hashed. Metadata hashes and a
fingerprint of the consumed means are recorded. This does not verify the whole
collection's window payloads.

Missing collection embeddings fail before training. The original lab cache
is unavailable for the planned comparison. All embedding sources stay frozen
and are omitted from decoder checkpoints.

## Running later, inside an authorized compute step

These commands do not allocate or open a node. Run them only from an existing
compute step when authorized. The first port supports **one visible GPU**.
The configuration uses 25 loading workers, suitable for the previously used
28-CPU B200 allocation; reduce `num_workers` for a smaller CPU budget. Workers
are released between train/validation/test phases so the phases do not retain
three separate worker pools. Limit CPU math threads to prevent oversubscription:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

For an explicitly authorized workstation run, the queue and validation scripts
accept `--local`. The queue requires an idle GPU and at least 15 GiB free storage.
Use `--embedding-cache`, `--artifact-root`, and `--data-root` to select local inputs;
the queue forwards those same inputs to its mandatory local GPU preflight.
`--num-workers` changes the queue's loader concurrency without changing the
reference batch size or optimization schedule. The queue still requires a frozen
runtime with `source.sha256` and never interrupts another GPU process.

The existing environment needs `torchmetrics` for reward metrics. All dependencies
are now declared in the root `requirements.txt`; see [Setup](SETUP.md). No packages
were installed as part of the initial port. The reward pilot installed torchmetrics 1.9.0 and
lightning-utilities 0.15.3 in `.validation-deps/zen-venv`, leaving `.venv`
unchanged. Historical runs used the following overlay in an authorized compute
step; fresh environments should use the consolidated requirements instead:

```bash
export PYTHONPATH="$PWD/.validation-deps/zen-venv:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Use absolute paths for the NuCLR checkpoint, processed data root and a fresh
cache path. For an authorized workstation check, run the following commands.

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_zen*.py' -v
.venv/bin/python scripts/extract_zen_ibl.py "$checkpoint" \
  --data-root "$data_root" --out "$cache"
for task in whisker wheel_speed reward; do
  .venv/bin/python scripts/validate_zen_decoder.py --local \
    --task "$task" --embedding-cache "$cache" --data-root "$data_root" \
    --batch-size 2 --output "$run_root/validation/$task"
done
```

The validation script reports neuron-ID coverage, takes one optimizer step,
checks gradients, and runs one validation and test batch. It writes
`validation.json`; it does not run a full epoch or save training checkpoints.
Repeat for the other tasks/embedding source before starting comparisons. A
two-sample check establishes functionality, not batch-512 memory fit or speed.

For a full fit after validation, set `task` to one of the three task names.
The storage-saving overrides below keep local `best.pt` and `last.pt` and
disable archiving each epoch and each improvement. Preserve the selected
checkpoint separately when using these overrides.

```bash
.venv/bin/python train.py --config-name train_zen_ibl \
  task="$task" unit_encoder.embs_path="$cache" data_root="$data_root" \
  output_dir="$run_root/$task" ckpt.every_n_epochs=null +ckpt.publish_best=false
```

The frozen-runtime queue accepts `--embedding-cache "$cache" --tasks whisker wheel_speed reward`
and runs batch-512 validation before fitting. It uses the standard checkpoint
retention policy, so budget space for every epoch. Older data files require
`--schema zen` for extraction and validation or the queue, and
`dataset.schema=zen` for direct training.

Use identical decoder settings across encoders. Equal encoder
epoch numbers do not imply equal pretraining updates across differently sized
datasets. New runs log online to `nuclr-scaling/pretraining` by default. Use
`WANDB_MODE=offline` or `wandb.mode=offline` for an explicitly offline run;
validation scripts continue to disable remote logging.
For a one-epoch pilot, use `stop_after_epochs=1`. This preserves `num_epochs=30`
and the original warmup/cosine schedule, then saves and exits after one epoch.
Use `stop_after_epochs=null` when resuming to the full configured horizon.

## Outputs and resumption

Within its working directory, each execution saves:

- `results/<run_id>/config.yaml`: resolved configuration.
- `protocol.json`: exact recording/animal lists, data root, and split hash.
- `embeddings.json`: source collection/cache, consumed-content fingerprint, and
  per-split neuron coverage.
- `val_epoch_XXX.json` and `test_epoch_XXX.json`: per-recording and aggregate scores.
- `best.json`: validation-selected epoch and its corresponding test scores.
- `progress.json` and `timing_epoch_XXX.json`: batch progress and measured
  training/evaluation/checkpoint times.
- `checkpoints/<run_id>/last.pt` and mutable `best.pt`: decoder, EMA, optimizer,
  scheduler, early-stopping state, and source provenance. Retained epochs and
  improved best checkpoints publish into `artifacts/checkpoints/`; select their
  durable locations through `artifacts/catalog/checkpoints.json`.

Completed decoder results publish into `artifacts/analyses/` with their exact
input collection. [W&B](WANDB_WORKFLOW.md) records scalar metrics during
training, including validation and test scores. Standalone evaluation is local.
The `results/` name above is internal to a working execution, not a repository
output directory.

Epoch filenames and result-file labels are one-based. The checkpoint's internal
`epoch` and legacy W&B `best_epoch` fields retain ZEN's zero-based convention.
When EMA is enabled, evaluation uses `ema_decoder_state_dict` from `best.pt`.
The raw `decoder_state_dict` is also saved for continued optimization.
Use `eval_only=true ckpt.load_from=/absolute/path/to/epoch_N.pt` with the same
task, embedding preset, batch size, and schedule to evaluate saved weights
without additional optimizer steps. This writes `evaluation.json` and the
per-recording score files; it does not reselect or overwrite a training checkpoint.

Resume with the same preset/task/hyperparameters and
`ckpt.load_from=/absolute/path/to/last.pt`. Resumption restores optimizer,
scheduler, and patience state; it rejects a changed embedding fingerprint,
recording split, data root, or core optimization setup. It is an epoch-level
resume, not a guarantee of bitwise-identical data-loader randomness. A resumed
invocation receives a new local run ID; its checkpoint retains the historical
best validation/test metrics. The original run's `best.pt` remains the selected
checkpoint until a better epoch is saved in the new run directory.

## Port boundaries and validation status

New files contain the decoder, behavioral trainers, frozen table adapter,
metrics, trial sampler, and stitching/EMA helpers. The IBL loader additionally
supports an explicit release-schema mapping; its legacy default and the split
lists are unchanged. The decoder architecture is copied from ZEN;
it calls this project's existing rotary-attention implementation rather than
requiring ZEN's unused xFormers import. GPU numerical parity with ZEN has not
yet been measured.

Deliberate operational changes are strict collection-ID coverage, local score
files, validation-selected `best.pt`, saving checkpoints after validation,
preserving early-stopping state on resume, handling fully rejected batches,
single-GPU enforcement, and releasing workers between phases. The reference
architecture, loss definitions, split selection, task normalization, unit
dropout, optimizer settings, and EMA ordering are preserved.
The historical pilot explicitly disabled EMA dropout and converted stitched
predictions and targets to float32. The current IBL cache workflow follows
ZEN's stochastic evaluation and native metric precision.

The initial port passed syntax and metadata checks without executing a model.
On November 26, the requested reward pilot additionally passed fourteen numerical
tests and a real-data GPU optimizer step plus validation/test forward passes,
using existing allocation 11210295. Every QC-retained neuron matched the E10
table: 36,530 train, 5,682 validation, and 3,778 test. Reports are under
`runs/zen-ibl/reward/nuclr-ibl-e10-pilot-20261126/`. Full reproduction of the
published scores and numerical validation of the continuous-task adapters
remain separate checks.

The task-size audit found almost equal training sample counts: reward 156,325,
whisker 156,320, and wheel speed 156,325. Reward has one target per window;
the continuous tasks have approximately 50. Reward therefore reduces query
processing, but not the shared spike-encoding workload or number of training
windows. The first complete reward epoch took 95.3 seconds of training and
26.2 seconds of evaluation (122.1 seconds including checkpoint writes), using
batch 512 and 25 loading workers. Initial setup took roughly another 90 seconds.
The saved checkpoint was then re-evaluated with EMA dropout correctly disabled;
that evaluation's files supersede the initial pilot's stochastic evaluation
scores. Training weights were unchanged by the correction.

## 42M deep E5/E10 reward comparison

The `zen_nuclr_42m_deep_e5` and `zen_nuclr_42m_deep_e10` presets use the
256-dimensional mean embeddings from the completed deep encoder checkpoints.
Both collections contain all 452 source IBL recordings; decoder recording and
probe QC remain identical to the previous reward runs.

`scripts/run_zen_deep_reward_queue.py` runs the four E5/E10 × CCF-off/on cases
inside the explicitly authorized allocation 11412939. Run it from a frozen
runtime containing `source.sha256`, the two presets, and the validated CCF
implementation. It checks all four cases at batch size 512 before training,
including identical paired embedding payloads and recording protocols. Each
case completes 30 decoder epochs with seed 42 and early stopping disabled;
the selected checkpoint maximizes validation balanced accuracy.

The queue writes per-case `summary.json`, validation reports, checkpoints, and
per-recording scores. `queue-status.json` tracks the active case. After all four
runs complete, it generates paired metric plots, learning curves, and CSVs.
The plotter accepts `--pairs-json` with explicit labels, presets, summary paths,
and optional figure captions, so encoder epochs are labeled correctly.
