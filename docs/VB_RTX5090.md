# VB pretraining on the RTX 5090

The benchmark uses the production NuCLR trainer with disposable weights. It keeps the
10M encoder, 88 training sessions, 15 held-out sessions, 20-second windows, unit
dropout, 84 sampled pairs per full update and the seed-42 112-epoch learning
rate schedule. The scripts disable checkpoint publication, embedding export and
W&B. They leave training defaults unchanged.

## Configurations

| Goal | Live script arguments | Passes per full update | Final passes |
| --- | --- | ---: | ---: |
| Lower peak memory | `--trial compiled_lean 3` | 28 | 14 |
| Higher throughput | `--trial compiled_lean 6` | 14 | 7 |

Both use the same kernels. In the feed-forward comparison, `compiled_fast` was
the candidate that saved dropout masks. Regenerating masks in `compiled_lean`
was competitive on time and used less memory. Increasing the micro-batch
amortizes launch overhead at higher activation memory cost.

Use [the normal execution workflow](WORKFLOW.md) and check host availability.
Run with Eden Compute as a Python module on one idle RTX 5090. The examples
below are argument lists for the indicated script, using a fresh output
directory for each job. The default data root is `/home/jposchl/data/processed`.
If the workstation lacks system development headers, add
`--python-include <existing-CPython-include-directory>`. The script checks for
Python.h and matching major and minor version numbers and passes the directory
to the compiler in that process. Use the Job record for the exact directory.

### Compare and profile existing attention

[scripts/benchmark_vb_5090.py](../scripts/benchmark_vb_5090.py)

```text
--output {output_dir}/vb --micro 4 --rounds 4 --steps 4
--modes stock recompute save_p --profile stock recompute
```

The driver replays pinned CPU inputs. Each round restores weights, AdamW,
schedule and random states. The order reverses on successive rounds. The
full-gradient check runs just before the optimizer step, after normalizing
the accumulated gradients. The two numerical gates on the first matched
update are relative gradient L2 below 1% and absolute loss change below 0.005.
These are short benchmark checks only.

`results.json` records full-update wall time, views retained, input digests,
gradient comparisons, loss trajectories and a separate CUDA event profile.
Profile intervals include exposed waits on the stream. Use the uninstrumented
blocks for speed. The optional `--trace` collects a separate one-pass encoder
diagnostic whose ranges may overlap. Do not sum it into the event budget.

### Benchmark both complete epochs

[scripts/benchmark_vb_live.py](../scripts/benchmark_vb_live.py)

```text
--output {output_dir}/vb --trial compiled_lean 6 --trial compiled_lean 3
--epoch --steps 32 --stress
```

Each trial initializes a fresh trainer. The iterator takes exactly 37,590
window pairs, truncating the sampler before balancing. This matches the
original 21-pair preset's tail. All 447 full updates and the final 42-pair
update count toward elapsed time. It includes DataLoader startup and any
compilation in the training loop. The second trial may reuse compiled code.
`rate` excludes the first three updates. Times exclude model setup, final
parameter checks, the separate stress check and checkpoint writes. For a short
screen, omit `--epoch` and use `--steps 12` for 12 timed updates after warmup.

Compare per-update unit counts and positive weights in `results.json`.
Changing the grouping changes dropout assignment and gradient summation order.
Equal counts cannot establish equal representations or identical trajectories.
Peak allocated memory is the tensor allocation high-water mark. Peak reserved
memory includes the allocator pool. Neither measures all memory on the device.
The stress check fills every slot with the largest eligible training session
(1,088 units in both views) for three backward passes. A stress OOM does not
invalidate a completed sampled timing. It rules out that setting for unrestricted
full retention on this device.

### Validate the two micro-batch sizes

[scripts/validate_vb_5090.py](../scripts/validate_vb_5090.py)

```text
--output {output_dir}/vb
```

This checks FP32 grouped loss and gradients on mixed and empty cases, the gate
against compiled PyTorch with matched dropout, and optimizer updates from
warmed states. The partial test uses 42 pairs from an early update. A second
comparison replays four full updates twice in opposite order at each size.
Compare across implementations within a micro-batch size first.

## Implementation limits

- [Temporal attention](../scripts/vb_temporal_kernel.py) assumes six temporal
  layers with four 64-channel heads, frozen 20-position rotations and BF16.
- [Within-probe loss](../scripts/vb_fast.py) requires single-device DCL with
  positive-match weighting. A worker groups the two views by pair and insertion.
  A padded batched matrix product computes similarities. Exclude the diagonal
  and matching units from the denominator. Average across all valid rows in
  the original window pair, including unmatched anchors. Weight each pair by
  its directed positive count. The native attention normalization uses BF16
  affine inputs, so small rounding changes are expected.
- [GEGLU](../scripts/vb_geglu.py) assumes the 2,048-wide input projection, exact
  GELU, training mode and dropout probability 0.3. One Triton program processes
  one row. The backward pass computes both partial derivatives together. The
  regenerated mask uses the same seed and element indices as the forward pass.
  Recheck the dropout comparison when changing PyTorch or Triton versions.
- The optimization context is scoped to the benchmark in one process. It
  temporarily replaces module forwards and the spatial segment helper.
  It is unsuitable for concurrent trainers in the same Python process.
