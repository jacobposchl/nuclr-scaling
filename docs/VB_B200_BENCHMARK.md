# VB-only B200 benchmark

Compare micro-batches 21, 28 and 42 with the seed-42 VB 50k preset. Each
optimizer update draws 84 window pairs of 20 seconds each. The comparison uses
the production loader, compiled kernels, BF16, AdamW and the original learning
rate schedule. Each candidate starts fresh. The benchmark saves no weights,
does not contact W&B and never starts the seed-43 or seed-44 runs.

## Run on Betty

Use an existing, running allocation with a free full B200 and 28 CPUs. The
following commands are for the owner of the allocation. They prepare a separate
Git worktree, leave the regular checkout untouched and use the installed
environment from the regular checkout. Run them from Betty once the allocation
is ready. The repository wrapper uses an overlapping Slurm step for interactive
allocations, so check that no other compute step is using the resources.

```bash
(
  set -eu
  cd /vast/projects/dyer1/lab/user/jacob/nuclr-scaling
  job=12465247
  base="$PWD/artifacts/.working/vb-b200-$job-$(date -u +%Y%m%dT%H%M%SZ)"
  git fetch origin codex/vb-b200-benchmark-12465247
  git worktree add --detach "$base/code" FETCH_HEAD
  git -C "$base/code" rev-parse HEAD
  echo "Results in $base/results"
  bash "$base/code/scripts/run_existing_gpu.sh" "$job" "$PWD/.venv/bin/python" \
    -u -m scripts.benchmark_vb_b200 --output "$base/results" --workers 28
)
```

The Python entry point must run on a compute node. It requires a fresh output
directory. The shell commands neither request nor release an allocation.
The `--check-inputs` mode is for workstation CPU validation. It uses the
workstation registry and compares the identities, sizes, probe labels and
binned spikes of both views after dropout for two complete updates.

## Reading the result

`summary.json` is updated after each size. Check for `complete: true` before
interpreting the ranking. The file records the median sampled window pairs
per second from three blocks of ten updates after four warmups, the peak live
and reserved GiB including warmup, allocator retries, and a separate stress
test repeating the largest training recording at full retention. Keep the
per-size YAML and JSON files alongside it.

- `fastest_sampled` compares candidates that completed ordinary training steps.
- `fastest_stress_pass` also requires passing the maximum-population check.
- `fastest_same_exposure_stress_pass` additionally matches the seed-42 pair
  count per epoch. A null result means no candidate qualified.

All candidates give 448 updates per epoch and 50,176 over 112 epochs. The
loader drops an incomplete final micro-batch. Sizes 21 and 42 retain 37,590
pairs per epoch. Size 28 retains 37,576. All timed updates are full. Compare
the individual block rates before deciding whether a small lead is meaningful.
The benchmark reports the comparison and leaves the training preset unchanged.
