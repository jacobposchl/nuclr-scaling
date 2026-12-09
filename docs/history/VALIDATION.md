> Historical record retained during the 2026-12-07 cleanup. Earlier status
> statements apply to their original dates. See [current guidance](../README.md).

# PARCC setup after importing main — November 22, 2026

The checkout was fast-forwarded from `354b68a` to `224f9de`. Cluster-specific
presets use the shared Allen releases and IBL v0.1.0 `selected_units`, with
verified read-only Coding stimulus sidecars. The launcher detects the partition
of an existing allocation and forwards config/override arguments. Runs snapshot
sidecars as well as the registry/session manifest. A standalone Python 3.12.3
environment was installed in `.venv`; exact installed dependencies and resolved
Git commits are recorded in `requirements-parcc.lock`.

Checks ran inside existing full-B200 job `10766420`, never on the login node:

- Dependency compatibility check passed.
- Regression suite: 94 tests, 91 passed and 3 optional checks skipped. The skipped
  tests were the opt-in Allen real-data extraction smoke test and two Zen-source
  parity checks. This is not a new source-parity validation.
- All five PARCC presets composed and loaded all their selected session headers.
  The combined preset contains 103 Behavior, 58 Coding, and 452 IBL sessions,
  179,540 source-retained neurons and 179,306 available 20-second windows.
- All 58 Coding sidecars matched shared-file session IDs and stimulus hashes.
  New tests check read-only use, mismatch rejection, provenance invalidation,
  native-metadata precedence, and freezing sidecars from both partitions.
- Mocked launcher tests cover all three B200 partitions and reject pending or
  unsupported jobs before `srun`. Shell syntax and whitespace checks passed.

Detailed reports: `.validation-output/parcc-tests-20261122-fixed.log` and
`.validation-output/parcc-preflight-20261122.json`. The project environment uses
PyTorch 2.10.0, xformers 0.0.34, torch-brain 0.2.0, scikit-learn 1.8.0 and
umap-learn 0.5.12. Shared datasets were not modified.

## B200 batch calibration

### Rate-separated 30-epoch launch — November 23, 2026

Pulled `origin/main` to `34af6af` and restored the local PARCC paths and B200
optimizations without merge conflicts. The pre-pull changes remain recoverable
in stash `codex-preserve-parcc-b200-before-rate-variant-20261123`.

`train_nuclr_allen_ibl_parcc_rate_separated_30epochs` inherits the new upstream
rate-separated model/loss, retaining both weights at 0.1 and rate scale 10 Hz.
It matches the completed baseline's 613-session cohort, 30 fresh epochs,
micro-batch 21/effective batch 84, BF16, 28 workers and compiled kernels.
Periodic checkpoints remain every five epochs, with `last.pt` every epoch.
The correlation penalty is computed per micro-batch, not over accumulated 84
window pairs. The completed baseline's artifacts are preserved.

In existing B200 allocation 10766420, 28 targeted checks passed and one optional
compiled-encoder parity test was skipped. These cover the rate branch, target
construction, content-only contrastive loss, correlation gradients, accumulation,
checkpoint reload, scheduling, lifecycle and resource checks. A separate actual
compiled GPU test passed three largest-population forward/backward iterations
at micro-batch 21, including Adam state and accumulated gradients. Both new heads
received nonzero finite gradients. Peak allocation was 140.90 GiB and peak
reservation 151.17 GiB for the 1,307-neuron Behavior population. Diagnostic
weights were discarded before launching the fresh run.

Artifacts: `.validation-output/rate-variant-20261123/validation.json` and
`.validation-output/rate-variant-launch-20261123.log`. The new run is
`runs/allen-ibl-parcc-rate-separated-30epochs-20261123`. Slurm denied an attempted
extension of the current allocation; its cutoff remains November 24 at
08:02:35 EST. The run may need continuation from its last completed checkpoint
if the 30-epoch target exceeds the remaining reservation.

### Optimized 30-epoch run — November 23, 2026

Started `runs/allen-ibl-parcc-30epochs-compiled-20261123` in existing B200
allocation 10766420 using `train_nuclr_allen_ibl_parcc_30epochs_compiled`.
This is a fresh run with a 30-epoch learning-rate schedule, micro-batch 21,
effective batch 84 (four accumulation passes), compiled kernels, BF16 and 28
workers. All 613 sessions and the same non-optotagging window selection remain
included. Periodic checkpoints are saved every five epochs and `last.pt` after
every completed epoch. The resolved configuration was checked and the first
85 optimizer updates completed with finite losses.

The prior 50-epoch run was stopped; its completed epoch-2 checkpoint and saved
configuration remain in `runs/allen-ibl-parcc-50epochs-20261122`. Its unfinished
third epoch is not part of the fresh run. Switch provenance is recorded in
`.validation-output/optimal-30epochs-switch-20261123.json`. The throughput-based
estimate is about 12.3 hours for 30 epochs plus startup and checkpoint overhead.
Early progress estimates include compilation and should not be extrapolated
from the first update.

### Full-memory sweep and longer confirmation — November 22–23, 2026

`scripts/benchmark_b200_full_sweep.py` tested micro-batches 6, 7, 12, 14, 21,
28, 42 and 84 with eager and compiled kernels in existing allocation 10766420.
Every condition kept effective batch 84, BF16, all 28 loader workers, and the
same seeded windows and per-window augmentations. Unlike the earlier cached
experiment, these measurements include real data loading and the production
accumulation loop. Losses, gradients, usable cohorts and optimizer-update counts
were checked. Benchmark weights are discarded.

Each size first underwent three forward/backward passes with both views holding
the largest retained population: 1,307 neurons from Behavior session 1119946360.
The stress check includes initialized Adam state and accumulation with resident
gradients. It is deliberately more demanding than the typical mixed batch;
its memory figures are not average training memory. Both execution modes fit
through micro-batch 21 and ran out of memory at 28, 42 and 84. This does not imply
that every ordinary batch of 28 or 84 would fail, but those sizes did not pass
the fixed-size safety check for these variable populations.

The initial compiled sweep reached Dynamo's default eight-specialization limit,
causing some later shapes to fall back to eager execution. Compiled-kernel
enablement now raises this limit to at least 64. The compiled grid was repeated
without that warning; the earlier affected timings are superseded. The first
1,260-window screening favored 7 and 12. Longer 5,040-window passes covered
611 of the 613 sessions and favored 12: 108.87 pairs/s versus 102.02 for 7 and
85.02 for eager 6. These figures include loader ramp-up on each pass.

Because that ramp-up could bias the short screening against larger batches,
a final comparison tested compiled 21, 14 and 12 plus eager 6 on 5,040 timed
windows, after 420 untimed windows in the same uninterrupted loader iterator.
Each condition has one complete warmup pass and two measured passes. Compilation
and initial loader ramp-up are excluded, while loading throughout the measured
interval is included. Each pass has 65 optimizer updates: five untimed and 60
timed. Epoch estimates use 179,306 window pairs and exclude checkpoint overhead;
they are not measurements of a complete optimized epoch or convergence.

The timed cohort covers 610 sessions, with 5,037 usable pairs (1,242 Behavior,
772 Coding and 3,023 IBL), 2,776,265 neurons across both views and 2,074,986 matched
loss contributions. These counts agree across the final candidates and repeats.
Results from the final comparison:

| Micro-batch / execution | Accumulation passes | Timed pairs/s, both repeats | Median pairs/s | Stress allocated GiB | Stress reserved GiB |
|---|---:|---:|---:|---:|---:|
| 6 / eager | 14 | 86.72, 86.80 | 86.76 | 47.44 | 50.42 |
| 12 / compiled | 7 | 112.91, 114.31 | 113.61 | 80.56 | 86.16 |
| 14 / compiled | 6 | 115.48, 117.14 | 116.31 | 93.97 | 100.53 |
| 21 / compiled | 4 | 121.45, 121.01 | 121.23 | 140.79 | 150.64 |

Micro-batch 21 is fastest among these tested settings, approximately 4.2% faster
than 14. Typical mixed-batch peak allocation in its timed passes was 45.26 GiB;
the larger stress peak reflects the variable population sizes. The B200 reports
178.35 GiB usable memory. Micro-batch 21 therefore leaves about 27.7 GiB beyond
the stress test's peak reserved memory. The opt-in full-B200 compiled 50-epoch
preset now selects micro-batch 21, effective batch 84, 28 workers, BF16 and
checkpoints every five epochs. This does not rewrite the active run's saved
configuration. No convergence comparison or universal batch-size optimum is
claimed.

The fastest tested setting increases throughput by 39.7% over eager micro-6,
reducing projected epoch time by 28.4%: 24.65 minutes versus 34.44 minutes.
Fifty epochs extrapolate to 20.54 hours versus 28.70 hours before compilation,
checkpoint writing and other run-level overhead. The observed original first
epoch took 36.0 minutes. All final candidates passed, with no compiler fallback
warning or nonfinite loss/gradient failures in this comparison.

Artifacts: `.validation-output/b200-full-sweep-20261122/`. `results-v2/` contains
the eager grid, `results-v3/` the corrected compiled grid and first longer
confirmation, and `steady-confirmation/` the final comparison. The controller
preserves the last completed checkpoint and resumes the original run afterward.
Two epochs were checkpointed before this sweep; the interrupted third epoch is
repeated. Resume now preserves the saved five-epoch periodic checkpoint cadence
instead of overriding it to every epoch; `last.pt` still updates every epoch.

### Follow-up kernel optimization

The input-cached profiler showed substantial small-operation and synchronization
overhead. CPU synchronization time includes waiting for real GPU work and is
not a direct estimate of avoidable idle time. A first exact change transfers all
loss slicing lengths to Python once rather than reading GPU scalars repeatedly.
It preserved losses, input gradients and projector gradients exactly on four
real mixed-population batches, but improved throughput by only about 1%.

Opt-in compilation fuses feed-forward and rotary kernels without changing model
parameter names, attention segmentation, loss weighting or dataset selection.
Two bounded experiments reproduced approximately 22% higher throughput at
micro-batch 6. The second comparison used identical 168-pair inputs cached on
the GPU, one warmup and three timed passes. The active experiment was suspended
only during isolated measurements and resumed afterward with its in-memory
state intact. The failed first extended diagnostic was a harness error (a list
conversion applied twice), not a model failure; it resumed training automatically
and was corrected before obtaining the results below.

| Implementation | Micro-batch | Effective batch | Pairs/s |
|---|---:|---:|---:|
| Original | 6 | 84 | 87.09 |
| Host loss slice lengths | 6 | 84 | 87.95 |
| Fused feed-forward/rotary plus host lengths | 6 | 84 | 106.45 |
| Same fused implementation | 12 | 84 | 117.44 |
| Same fused implementation | 14 | 84 | 118.46 |

These timings exclude compilation, input loading, checkpoint writing, and
production progress hooks. They do not establish full-epoch throughput or
worst-case memory safety for larger micro-batches. Isolated feed-forward output
and input/parameter gradient checks passed for FP32 and BF16; maximum measured
BF16 output difference was 0.001953125. Compiled dropout uses a different RNG
sequence, so exact stochastic trajectory parity is not claimed. Diagnostic
scripts, logs and JSON results are in `.validation-output/b200-optimize-20261122/`.

Integrated compiled-encoder forward and gradient tests passed for two different
population shapes, along with checkpoint-key compatibility and idempotent
enablement. Of 96 discovered regression checks, 93 passed and three optional
checks were skipped after rechecking the accumulation tests. The initial custom
test wrapper lacked a multiprocessing entry-point guard, causing the distributed
test to fail; the wrapper was fixed, and all nine accumulation tests passed via
the standard unittest entry point. Logs: `tests.log` and
`accumulation-recheck.log` in the diagnostic directory. Live training resumed
after all isolated GPU tests, with its original implementation still active.

### Earlier batch and input-pipeline measurements

After this calibration, the user selected **micro-batch 6, effective batch 84**
(14 accumulation passes) for all PARCC presets. The tables and configuration
checks below record the earlier calibration settings. At the measured micro-6
rate of 16.37 pairs/s, the full 613-session joint epoch extrapolates to about
183 minutes. This estimate used two loader workers; the later input-pipeline
diagnostic below supersedes it for other worker counts.

A subsequent bounded diagnostic at micro-batch 6/effective batch 84 used the
same 168 pairs for each condition, one warmup and two timed passes. Throughput
averaged 17.4 pairs/s with two workers, 51.6 with eight, and 86.9 with prepared
inputs cached in host memory. The eight-worker result projects to about 58
minutes per joint epoch, but is not a full-epoch measurement. Loader inputs in
this diagnostic used pinned memory. Results and the diagnostic script are in
`.validation-output/b200-profile-20261122/`.

The user subsequently requested all allocated CPU capacity: PARCC presets now
use 28 persistent loader workers, pinned memory, micro-batch 6 and effective
batch 84. The launcher limits OMP, MKL and OpenBLAS to one thread per process.
The initial production epoch subsequently took 2,162 seconds (36.0 minutes).
The full-memory sweep above provides the later comparisons with 28 workers;
the earlier two- and eight-worker estimates do not describe this setup.

After the setup checks passed, `scripts/benchmark_pretraining_batches.py` ran on
the same existing B200 allocation using the project environment and the production
training loop. Each candidate used fresh weights, the same 384 seeded window pairs
(98 Behavior, 55 Coding, 231 IBL), fixed per-window augmentations, two loader
workers, BF16, a complete warmup pass, and two measured passes. All 384 pairs
contributed in every pass, losses/gradients were finite, and optimizer update
counts matched accumulation settings. No checkpoints or final embeddings were
saved; all calibration weights were discarded.

At effective batch 96:

| Micro-batch | Median window pairs/s | Stress peak GiB |
| --- | ---: | ---: |
| 3 | 16.21 | 23.90 |
| 6 | 16.37 | 47.44 |
| 8 | 14.31 | 63.14 |
| 12 | 13.66 | 94.62 |
| 16 | 14.00 | 126.08 |
| 24 | Not timed | Out of memory in stress test |

The stress test repeats a 20-second window from the largest retained population,
Behavior session `1119946360` with 1,307 units, retaining all units in both views.
It includes Adam states and already-accumulated gradients. This is deliberately
conservative, not a typical mixed batch. The GPU reported 178.35 GiB total.
Micro-batch 3 peaked at 12.43 GiB during ordinary mixed-data training. The failure
at 24 establishes a stress-case failure, not a measured ordinary-batch failure.

With micro-batch 3, effective batches 48, 96 and 192 measured 14.44, 16.21 and
13.32 pairs/s respectively. These are short sequential warm-cache measurements
with two repeats; shared-system and timing variability limit causal comparisons.
They do not identify the best effective batch for convergence or downstream probes.

The practical starting choice is **micro-batch 3, effective batch 96**, now in the
PARCC base preset and inherited by its dataset variants. Micro-batch 3 was within
1% of the fastest tested micro-batch while using about half its stress memory.
The automatic selection rule chooses the smallest micro-batch within 5% of the
fastest rate and with at least 15% stress headroom. Effective batch 96 is the
measured reference setting, not a new claim about learning quality. The imported
non-PARCC presets retain their original settings. Individual dataset variants
may have different throughput optima.

After applying the recommendation, all five PARCC presets were recomposed and
checked for micro-batch 3, effective batch 96, 32 accumulation steps, 10 epochs,
and checkpoint-every-epoch settings. That final check is recorded in
`.validation-output/parcc-final-configs-20261122.log`.

At the selected measured rate, 179,306 joint windows extrapolate to roughly
3.1 hours per epoch before additional full-run I/O/checkpoint overhead. This is
an estimate from a bounded sample, not a measured full epoch. A full pretraining
experiment was not launched.

Raw results, sampled windows, inventory, resolved configuration, package/source
provenance, and candidate logs are under
`.validation-output/b200-calibration-20261122/`; `summary.json` records the
micro-batch selection and all candidate results.

# CPU validation — November 12, 2026

This section records the November 12 CPU stage. Later GPU results are recorded
below; the limitations in this section describe what the CPU checks alone establish.

All Python execution, package preparation, and data inspection for this stage
ran in the user-provided Slurm allocation **10497173**, on **epyc-6-4**. Steps used
two CPUs with `CUDA_VISIBLE_DEVICES` empty and numerical-library thread limits of
two. No new allocation was created, no GPU workload was run, and no pretraining
experiment was launched. Login-node actions were limited to file inspection,
editing, and scheduler interaction.

## Results

The initial scaffold run discovered **20 tests: 19 passed and 1 was skipped**.
The skip was the original encoder's CUDA forward/backward parity check.

After adding grouped visualization, the full suite discovered **23 tests:
21 passed and 2 were skipped**. This run included the Zen source comparisons;
GPU parity and the opt-in real-data extraction were skipped. The earlier real-data
results below were not repeated. The new checks covered:

- PCA and optional scaling fitted exclusively on the selected fit subjects,
  despite large outliers in display-only subjects.
- Recoloring and changing displayed subjects reusing the projection artifact;
  changing fit subjects producing a different projection.
- Actual UMAP fitting and transformation of display-only units, finite coordinates,
  and preservation of fitted units' original coordinates.
- Grouped PCA/UMAP figures with categorical, unknown, and continuous metadata;
  invalid fields/selections and row limits applied after cohort selection.
- Firing rates matching independent spike counts over extraction windows and
  following the selected windows when deriving new unit averages.
- The existing linear classification probe and all prior CPU regressions.

Checks that passed include:

- Cache identity, reuse, payload integrity, checkpoint mutation detection,
  exclusive writers, and non-publication after a failed write.
- Namespaced neuron/probe IDs, spike-index remapping, sparse window reads,
  sampling domains with gaps, and mixed-dataset subject-split rejection.
- A synthetic mixed-Allen batch through tokenization, the encoder, contrastive
  loss, and backward, with finite gradients.
- CPU segmented attention outputs and gradients against independent block-masked
  scaled dot-product attention.
- Checkpoint registration → window/mean extraction → cached reuse → derived
  means → PCA → grouped linear probe, using synthetic data and a small untrained
  diagnostic checkpoint.
- Agreement between directly accumulated unit means and means derived from
  saved windows; explicit analysis row limits; rejection of duplicate units.
- Probe group separation and agreement between its stored scaler mean and the
  training rows alone.
- The original port's CPU loss, binning, collation, configuration, and checkpoint
  format checks. Its loss and projector gradients also matched the original
  Zen source on the tested ordinary input.

The real-data smoke test extracted one two-second window from session
`1044385384` (Visual Behavior) and session `715093703` (Visual Coding), with the
full retained population in each. It produced finite 16-dimensional vectors for
**1,451 units** in total: 567 Behavior and 884 Coding units. The model was a small
**untrained diagnostic model**, not a pretrained scientific baseline. Temporary
checkpoints, collections, and analyses created by tests were removed afterward.

The inventory command read unit metadata, subject IDs, probe grouping, and
sampling domains from **all 103 selected Behavior files and all 58 Coding files**.
It did not read all spike arrays or extract full-recording embeddings. Its local
report is `.validation-output/allen_inventory.json` (ignored output).

## Environment

The existing Zen environment contained torch-brain
`0.1.1.dev39+g6dcb06dda`, which lacks the API required by the port. Validation used
its Python 3.10 interpreter and installed packages, with **torch-brain v0.2.0**
(`bd46a574237e6618b8091d722c434ea8e6aef66a`) installed in the project-local
`.validation-deps` directory and placed first on `PYTHONPATH`. The existing Zen
environment was not modified.

Other observed versions were PyTorch 2.10.0, NumPy 2.2.6, h5py 3.16.0,
scikit-learn 1.7.2, and torchfoo `0.0.4.dev7+g03045994e`. This is a validation
environment, **not a lock or clean installation of the full requirements file**;
the requirements retain Zen's scikit-learn 1.8.0 pin. Before production runs,
create and validate a dedicated environment in an allocated compute job.
The grouped visualization checks used umap-learn 0.5.12, numba 0.67.0, and
pynndescent 0.6.0 from that existing environment, with two Numba threads permitted
and UMAP itself configured with `n_jobs=1` and a fixed seed.

The initial scaffold suite ran with `NUCLR_REAL_DATA_SMOKE=1` and
`ZEN_SOURCE_ROOT=/vast/projects/dyer1/lab/user/jacob/zen/repo`. A representative
invocation, while allocation 10497173 remains available, is:

```bash
srun --jobid=10497173 --overlap --exact --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --immediate=30 \
  /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$PWD/.validation-deps:$PWD" \
  MPLCONFIGDIR="$PWD/.validation-output/matplotlib" \
  NUCLR_REAL_DATA_SMOKE=1 \
  ZEN_SOURCE_ROOT=/vast/projects/dyer1/lab/user/jacob/zen/repo \
  /vast/projects/dyer1/lab/user/jacob/zen/repo/.venv/bin/python \
  -m unittest discover -s tests -v
```

This attaches a step to the existing allocation. Do not omit `--jobid` or create
a replacement allocation without user authorization.
For the later visualization run, `NUCLR_REAL_DATA_SMOKE` was omitted, and
`NUMBA_NUM_THREADS=2` plus
`NUMBA_CACHE_DIR="$PWD/.validation-output/numba"` were added to the environment.

## Not established by these checks

- GPU numerical parity, GPU/DDP training, or full optimizer/scheduler resume.
- Scientific quality of pretrained embeddings or improvements from combining
  datasets. No trained-model evaluation or full dataset extraction was performed.
- Identical preprocessing/QC between Allen releases, or agreement between all
  Behavior derivatives. The derivative choice is explicit in the registry.
- A final training/evaluation cohort or sampling balance. Neither is selected
  automatically by the scaffold.
- A bitwise-reproducible environment or protection against changes that preserve
  source size/mtime when the fast `stat` fingerprint mode is used.

The prototype is a validated CPU workflow scaffold, not a completed scaling study.

## GPU diagnostic — November 15, 2026

The user explicitly authorized connecting to existing GPU allocation **10494778**
and running one epoch. All execution ran on **dgx028**, with one visible NVIDIA
B200 MIG 2g.45gb device (45,312 MiB), six allocated CPU threads, and numerical
thread limits of two. No new GPU allocation was requested. The existing Zen
Python environment and project-local torch-brain 0.2.0 overlay were reused:
PyTorch 2.10.0+cu128 and xformers 0.0.34.

The reusable setup is `configs/train_nuclr_allen_smoke.yaml`,
`configs/splits/allen_gpu_smoke.json`, and `scripts/validate_allen_gpu.py`.
It uses the original 10,534,656-parameter encoder, 256 dimensions, 20-second
windows, bf16, batch size 2, two loader workers, and a one-epoch learning-rate
schedule with 10% warmup. The fractional warmup budget is rounded to whole
optimizer steps so the warmup/cosine transition reaches the intended peak.
`tests/test_schedule.py` checks both the peak and final learning rate on a
nonintegral warmup budget; it passed in the allocation.

| Partition | Source | Session | Subject |
| --- | --- | --- | --- |
| Training | Behavior 2022 | 1044385384 | 524761 |
| Training | Coding 2019 | 715093703 | 699733581 |
| Held out | Behavior 2022 | 1047969464 | 509808 |
| Held out | Coding 2019 | 719161530 | 703279284 |

Training includes all valid fixed windows from these two sessions, with 1,451
retained source units and unit dropout during training. The held-out check uses
one fixed two-view example per held-out session, with no unit dropout. It is a
small diagnostic of finite outputs, not a held-out dataset-wide score or probe.
Both training datasets contribute under the existing recording-time-based
sampling policy. No balanced-dataset sampling or multi-GPU/DDP check was added.

The runner compares the original Zen encoder's CUDA outputs and parameter
gradients, plus loss/projector gradients; both parity tests passed. It then
checks every training loss and gradient, verifies parameter updates, saves a
checkpoint with data provenance, and restores it through the production resume
path. Restoration compares model, loss, optimizer moments, scheduler state,
epoch/step counters, and held-out embeddings exactly. It does not perform an
additional optimizer step after resuming. WandB uploads and automatic full
embedding extraction are disabled for this diagnostic.

Final run: `.validation-output/allen-gpu-20261115-run3/report.json` (**passed**).
Its log is `.validation-output/allen-gpu-20261115-run3.log`; its resolved config
and per-step losses are beside the report. Results:

- 319 optimizer steps; 55.26 seconds training, 71.63 seconds for the diagnostic
  runner including parity/setup/reload (excluding Python startup).
- Behavior appeared in 150 batches and Coding in 289; mixed batches count in both.
- All training losses, gradients, parameter updates and held-out outputs finite.
- Mean first/last 20 training losses: **4.862 → 3.830**.
- Fixed held-out window loss: **5.443 → 4.178**.
- Peak allocated GPU memory: **9.934 GiB**.
- Learning rate reached **5e-4** at the warmup transition and **5e-6** at epoch end.
- Exact checkpoint/model/loss/optimizer/scheduler restoration passed.
- Final checkpoint:
  `.validation-output/allen-gpu-20261115-run3/checkpoints/kcpzykkt/last.pt`.

This establishes that the mixed-data pipeline can train the standard model on
one GPU at batch size 2. It does not establish improvement over single-dataset
pretraining, full-release throughput, the default batch size 16, DDP correctness,
or downstream probing quality. No embedding collection was extracted in this run.

## All-session batch benchmark — November 15, 2026

The user selected all sessions with no subject holdouts. The recorded inventory
contains 103 Behavior 2022 sessions and 58 Coding 2019 sessions, giving 46,810
available 20-second windows per epoch. The explicit full-run manifest has an empty
evaluation partition. This does not alter the separate diagnostic fixture above.

`scripts/benchmark_allen_batches.py` ran inside existing allocation 10494778 on
the B200 MIG 45 GB slice. Each candidate first performed a complete forward,
backward, and AdamW step with all 1,307 neurons from the largest retained
population (Behavior session 1119946360), repeated across the batch with no unit
dropout. Successful candidates then trained a fresh model for one complete epoch
on the two diagnostic training sessions. Benchmark weights are discarded.

| Batch | Diagnostic epoch | Windows/second | Largest-population peak | Result |
| --- | --- | --- | --- | --- |
| 2 | 54.95 s | 11.61 | 15.84 GiB | Passed |
| 4 | 52.67 s | 12.08 | 31.55 GiB | Selected |
| 6 | Not run | — | Exhausted memory | Rejected |

Larger candidates were skipped after memory exhaustion. Batch 4 is the fastest
tested size with at least 15% headroom in the population stress test (28.7%
measured). This is a two-session throughput comparison, not a guarantee of
optimality over the full cohort. Different batches also change contrastive
negatives and optimizer updates; loss values are not a quality comparison.
Raw results: `.validation-output/batch-sweep-20261115/summary.json`.

Extrapolation gives approximately 64.6 minutes per full epoch and 53.8 hours for
50 epochs. Full-data I/O and population sizes can change that estimate. The
current allocation expires November 15 at 20:27 EST, so completion requires
resuming in a later allocation. No additional allocation was requested.

The full preset retains snapshots at completed epochs 10/20/30/40/50 and replaces
`last.pt` after every completed epoch using an atomic rename. The previous file
survives a failed save. The run directory records configuration, manifest,
registry, per-step losses, epoch timing, and the last completed checkpoint.
No partial-epoch checkpoint or automatic requeue is implemented.

Before launch, 11 tests passed and one opt-in real-data test was skipped using
`test_training_lifecycle`, `test_artifacts`, and `test_schedule` inside the existing
allocation. These cover all-session pretraining with an empty evaluation split,
continued rejection of subject leakage, completed-epoch checkpoint numbering,
preservation of the old checkpoint on write failure, and the learning-rate
schedule. The live run uses `scripts/run_allen_pretraining.py`; its current state
is recorded in `runs/allen-full-20261115/status.json`.

The full run started at 14:44 EST as Slurm step `10494778.7`, run ID `5ncqtv72`.
Initialization confirmed 161 sessions, 112,380 retained unit rows, and 11,702
batches per epoch. The first 100 steps completed with finite losses; their early
timing suggests roughly 56 minutes per epoch (still preliminary). No full epoch
or checkpoint from this run had completed at this check. The detached controller
continues inside the existing allocation; finishing 50 epochs remains pending.

## Local RTX 5090 validation — November 16, 2026

The user authorized a local batch-size benchmark and one validation epoch on
`nerdslab-ws02`, using its otherwise idle RTX 5090. No Slurm allocation was opened.
The runners now accept explicit `--local` execution, while retaining the allocation
requirement otherwise. Python 3.12.3 in this repository's `.venv` supplies the
installed requirements, including PyTorch 2.10.0, torch-brain 0.2.0, xformers
0.0.34, and scikit-learn 1.8.0. The runs used bf16, two loader workers, two numerical
threads, 20-second views, and the unchanged 10,534,656-parameter encoder.

The local files are visual-area derivatives under `/home/jposchl/data/processed`:
103 Behavior sessions with 29,122 units and 58 Coding sessions with 17,784 units.
Both datasets provide explicit probe IDs. These populations differ from the
earlier full-population cluster validation. There are 44,263 complete available
20-second windows; the sampler reports 52.69 seconds in shorter intervals that
cannot supply a full window.

Startup exposed a configuration-logging bug: shell `${...}` expressions in a
Git diff were parsed as OmegaConf interpolation. Git metadata now remains a plain
dictionary. Both focused regression tests passed, covering literal shell expressions
and unavailable Git metadata.

### Batch-size comparison

Each candidate ran a forward/backward/AdamW stress step with all 580 retained
neurons from the largest local population, Behavior session `1119946360`, in
both views with no unit dropout. A fresh model then trained for one epoch on
the two diagnostic sessions. Candidate weights were discarded. GPU memory below
is peak tensor allocation during the stress step, not allocator reservation.

| Batch | Stress peak GiB | Diagnostic window pairs/second | Result |
| --- | --- | --- | --- |
| 2 | 7.16 | 75.6 | Passed |
| 4 | 14.16 | 81.5 | Passed |
| 6 | 21.09 | 85.7 | Selected |
| 7 | 24.60 | 84.4 | Passed |
| 8 | 28.08 | 85.2 | Passed, below the 15% headroom criterion |
| 12 | — | — | Out of memory |

Batch 6 retained 32.7% of the CUDA-reported 31.32 GiB capacity in the stress
test, with 22.40 GiB peak allocator reservation. Throughput differences among
6/7/8 were small in this short benchmark; 6 provides greater memory headroom.
Sizes 9–11 were not tested, so this does not establish an exact maximum batch.
The mixed and full Allen presets now default to 6. Results are in
`.validation-output/rtx5090-batch-sweep-20261116-run2/summary.json`.

### Full one-epoch result

`runs/allen-rtx5090-one-epoch-20261116` completed one epoch across all 161 sessions
at batch 6, with 0.1 epoch of warmup. It did not start the normal 50-epoch run.

- 7,377 optimizer steps and 44,262 sampled window pairs; the final incomplete
  batch dropped one window.
- Epoch time, including the rolling checkpoint save: **623.86 seconds (10m 24s)**.
- Mean first/last 100 training losses: **3.6581 → 2.0835**; all losses finite.
- Peak allocated GPU memory: **12.46 GiB**; peak reserved memory: **28.15 GiB**.
  Variable population sizes increased allocator reservation beyond the stress
  test's reservation. No out-of-memory error occurred during the full epoch.
- Peak/final learning rates: **5e-4 / 5e-6**.
- Saved model and optimizer tensors were finite. All 112 model state tensors
  differed from the seeded initialization.
- Production resume restored model, projector, optimizer, scheduler, and progress
  exactly. No additional optimizer step was taken after restoring.

The report is `runs/allen-rtx5090-one-epoch-20261116/validation.json`; the checkpoint
is `runs/allen-rtx5090-one-epoch-20261116/checkpoints/cxn358x8/last.pt`.
This validates local training, memory capacity, and checkpoint restoration. All
sessions participated in pretraining; no held-out scientific score was measured.
