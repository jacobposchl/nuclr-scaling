# ZEN behavioral decoding on IBL

This ports the decoder workflow behind the lab's three reference runs:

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

**Interpretation of our current encoders:** both E10 encoders were pretrained
using all IBL sessions, including the decoder test recordings. Their existing
collections average full-recording neural windows, including evaluation-time
activity. Thus this compares held-out behavioral decoding with unsupervised
exposure to those recordings; it does not establish strict generalization to
animals unseen by the encoder. A strict benchmark would require compatible
encoder-pretraining and embedding-extraction restrictions. The original cache's
extraction domains have not been audited, so its exact provenance should not be
inferred from newer extraction scripts in ZEN.

## Configurable embedding sources

Use `train_zen_ibl` with `task=whisker`, `task=wheel_speed`, or `task=reward`.
Change only the `unit_encoder` preset for the initial comparison:

| Preset | Encoder pretraining | Cache |
| --- | --- | --- |
| `zen_nuclr_ibl_e10` (default) | NuCLR, IBL only, E10 | Collection `6611b70c9da3c6c5cd5bd77e8950d0309f2fcb34544b76293a2585480193678e` |
| `zen_nuclr_scaled_e10` | NuCLR, VB + VC + IBL, E10 | Collection `59658f60a138831d9ae27777b278d8f5557d8caab2e9abf208c41f20f753d914` |
| `zen_reference` | Original ZEN NuCLR encoder | Shared `nwrhk6zp.pt` cache |

Both current collections contain all 357 decoder recordings. Runtime preflight
also checks every QC-retained neuron, not just the recording IDs. Collection
rows are matched by recording and original unit ID, never by row position.
Only the IBL unit means are read from the scaled collection; the much larger
per-window embedding arrays are not loaded or hashed. Metadata hashes and a
fingerprint of the consumed means are recorded. This does not verify the whole
collection's window payloads.

Missing collection embeddings fail before training. The explicit
`zen_reference` preset reproduces the original cache's zero padding for missing
neurons and records/warns about its coverage; a completely unmatched split
always fails. Its compatibility with this particular data release still needs
runtime validation. The cache itself is read-only. Embeddings remain frozen
and are not duplicated in every decoder checkpoint.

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

The existing environment needs `torchmetrics` for reward metrics. Dependency
requirements are in `requirements-zen.txt`; no packages were installed as part
of the initial port. The reward pilot installed torchmetrics 1.9.0 and
lightning-utilities 0.15.3 in `.validation-deps/zen-venv`, leaving `.venv`
unchanged. To use those project-local packages in an existing compute step:

```bash
export PYTHONPATH="$PWD/.validation-deps/zen-venv:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

First run the numeric tests and a bounded real-data check:

```bash
.venv/bin/python -m unittest discover -s tests -p test_zen_decoder.py -v
.venv/bin/python scripts/validate_zen_decoder.py \
  --task whisker --embeddings zen_nuclr_ibl_e10 \
  --batch-size 2 --output runs/zen-validation/ibl-whisker
```

The validation script checks full neuron-ID coverage, takes one optimizer step,
checks gradients, and runs one validation and test batch. It writes
`validation.json`; it does not run a full epoch or save training checkpoints.
Repeat for the other tasks/embedding source before starting comparisons. A
two-sample check establishes functionality, not batch-512 memory fit or speed.

Examples of full runs, once validated:

```bash
.venv/bin/python train.py --config-name train_zen_ibl \
  task=whisker unit_encoder=zen_nuclr_ibl_e10 \
  output_dir=runs/zen-ibl/whisker/nuclr-ibl-e10-seed42

.venv/bin/python train.py --config-name train_zen_ibl \
  task=whisker unit_encoder=zen_nuclr_scaled_e10 \
  output_dir=runs/zen-ibl/whisker/nuclr-scaled-e10-seed42
```

Use identical decoder settings for each pair. E10 refers to the **encoder's**
pretraining checkpoint; the decoder has its own epoch counter. Equal encoder
epoch numbers do not imply equal pretraining updates across differently sized
datasets. W&B defaults to offline; `wandb.mode=online` enables remote logging.
For a one-epoch pilot, use `stop_after_epochs=1`. This preserves `num_epochs=30`
and the original warmup/cosine schedule, then saves and exits after one epoch.
Use `stop_after_epochs=null` when resuming to the full configured horizon.

## Outputs and resumption

Each run saves:

- `results/<run_id>/config.yaml`: resolved configuration.
- `protocol.json`: exact recording/animal lists, data root, and split hash.
- `embeddings.json`: source collection/cache, consumed-content fingerprint, and
  per-split neuron coverage.
- `val_epoch_XXX.json` and `test_epoch_XXX.json`: per-recording and aggregate scores.
- `best.json`: validation-selected epoch and its corresponding test scores.
- `progress.json` and `timing_epoch_XXX.json`: batch progress and measured
  training/evaluation/checkpoint times.
- `checkpoints/<run_id>/epoch_N.pt`, `last.pt`, and `best.pt`: decoder, EMA,
  optimizer, scheduler, early-stopping state, and source provenance.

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
The pilot also exposed and corrected an upstream evaluation-mode issue: the
EMA copy must explicitly enter evaluation mode so dropout is disabled. This
is a deliberate correction to the inherited code, not a claim of identical
scores to runs evaluated with stochastic dropout.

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
