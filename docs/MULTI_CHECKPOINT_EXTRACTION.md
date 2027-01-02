# Multi-checkpoint embedding extraction

For selected Eden inputs see [host selection](WORKFLOW.md#finding-and-registering-versions).
`scripts/extract_all_checkpoints.py`, `scripts/extract_checkpoints_multigpu.py`
and `scripts/extract_allen_cross_cpu.py` accept `--host` and `--eden-inputs`.
With a handoff, every requested entry needs an explicit `checkpoint_id`.
Pass only exceptional versions in the JSON. Other IDs use the chosen local
store. Omit redundant paths or require them to match the verified location.
Workers and the final merge use the same selection. An unselected legacy
configuration may still specify only the local path.

New extractions run without W&B. Progress and execution records remain on
the host. Use the collection ID and local manifest to trace the checkpoint.


The standard CUDA extraction path uses fused feed-forward and rotary-position
kernels, bf16 inference, parallel input preparation, and streaming neuron means.
Both the multi-checkpoint runner and the single-checkpoint collection API use
these kernels. Training kernel settings are separate and unchanged.

Every retained neuron and complete context window is evaluated. Probe attention
boundaries, chronological order, recording gaps and optotagging exclusions are
preserved. Each window contributes to a float64 running sum for each neuron;
only the final float32 mean and observation count are stored by default, along
with unit metadata, mean firing rates and window bounds. Memory is bounded by
the input/output batches, rather than all window embeddings in a recording.
Explicit `"output": "both"` additionally exports window vectors and firing rates.

Run inside an existing, user-authorized allocation. For a six-CPU MIG45:

```bash
srun --jobid=JOB_ID --partition=b200-mig45 --exact \
  --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 \
  env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TORCHINDUCTOR_COMPILE_THREADS=4 \
  .venv/bin/python -u scripts/extract_all_checkpoints.py \
  --config configs/extraction/nuclr_95m_probe_balanced_e5_e10_e15.json \
  --workers 4 --batch-windows 32 --max-batch-units 24000
```

The CLI defaults to allocated CPUs minus two input workers (capped at 12),
16 windows and 12,000 neuron-windows per batch. The main process uses two Torch
threads and a background writer overlaps accumulation with GPU execution.
Input batches are prepared once and reused across compatible checkpoints.
CUDA out-of-memory recovery splits only between windows; a single probe
population is never split. `--smoke` selects two windows per dataset.

Compilation specializes the fixed head/context/feature dimensions while keeping
population size dynamic. Fused bf16 operations have small rounding differences
from eager inference: validation on 95M epochs 5/10/15 across VB, VC and IBL
found at most 0.061% relative L2 difference in pooled vectors, with cosine
similarity at least 0.9999995. In a representative 700-neuron, 32-window batch,
forward time fell from 1.47 to 0.79 seconds on MIG45. A separate complete-pipeline
benchmark projected about 2h50m for all 613 sessions at all three checkpoints;
this estimate depends on the workload and excludes initial compilation.

`plan.json` records checkpoints, numerical policy, source fingerprints and
output mode. `progress.json` tracks extraction; `collections.json` and
`completed.json` identify published artifact collections. Only completed,
checksum-verified session shards can resume under an identical recipe. Use a
new work directory after changing source, numerical policy or output mode.
Run from a frozen source snapshot so concurrent development cannot invalidate
publication. The 95M production run uses
`artifacts/.working/extraction/nuclr-95m-probe-balanced-e5-e10-e15-fused-means/`.
Historical benchmark and extraction artifacts retain their original provenance.

Inside an allocated compute step, validate the pipeline with
`PYTHONPATH=.:tests .venv/bin/python -m unittest test_multi_extract test_artifacts`.
This checks metadata, observation counts, pooling, optional window export,
resumability and corruption detection. No tests or extraction run on a login node.

## Multiple GPUs and held-out sessions

`scripts/extract_checkpoints_multigpu.py` uses one worker process per allocated
GPU. A shared queue assigns complete sessions dynamically; each GPU keeps all
requested encoders resident and reuses each prepared input batch across them.
The evaluation partition runs first. Session numbering, probe boundaries,
chronological means, and collection identities match the serial extractor.
Only the coordinator publishes collections, after checking every session appears
exactly once, worker recipes agree, and all shard checksums pass. Completed
session shards can resume under the same frozen source and extraction settings.

Within an explicitly authorized existing four-GPU allocation (112 CPU threads):

```bash
.venv/bin/python -u scripts/extract_checkpoints_multigpu.py \
  --config configs/extraction/pretrain_three_variants_all_epochs.json \
  --gpus 4 --workers 12 --batch-windows 64 --max-batch-units 48000
```

The December 2 config covers the joint 42M, VB-only 10.5M, and IBL-only 10.5M
pretraining runs at epochs 5, 10, 15, 20, 25, and 30. Every checkpoint extracts
the same 581-session cohort: VB 88 pretrain + 15 eval, VC 58, and IBL 391
pretrain + 29 eval. IBL failed-probe units are excluded. The saved split labels
refer to the dataset partitions; the single-dataset encoders did not train on
the other datasets. Outputs are neuron means over all eligible complete windows,
with firing rates, observation counts, metadata, and window boundaries.

The launch and frozen runtime used the historical path
`runs/pretrain-three-variants-extraction-20261202/`. Verify the archived execution on the original host. The work directory is
`artifacts/.working/extraction/pretrain-three-variants-all-epochs-20261202/`;
`status.json` tracks the coordinator and `workers/0` through `workers/3` hold
individual progress and logs. Final `collections.json` maps all 18 checkpoints
to their complete, published collections. Parallel regression coverage is
`PYTHONPATH=.:tests .venv/bin/python -m unittest test_parallel_extract test_multi_extract`.

The December 2 execution used extraction step `11412941.17`. A lightweight monitor in
step `11412941.18` recorded online W&B progress, throughput, GPU usage, input
references, and final collection metadata in
[`nuclr-scaling/analysis`](https://forge.coreweave.com/wandb/nuclr-scaling/analysis/runs/extract3-20261202-11412941).
Its status is `wandb_run.json` in the launch directory. Tensor payloads remain
on PARCC; artifact references describe their cluster locations. The monitor
was attached after extraction started and does not alter the frozen runtime.

## Downstream analysis records

The accumulated methods, results, and interpretations are retained in
[Recorded downstream analyses](history/ANALYSES.md). Use [the workflow](WORKFLOW.md)
for host selection and execution records; extraction normally runs on the workstation.
