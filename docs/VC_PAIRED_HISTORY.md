# Does recent stimulus coverage justify trusting a student more?

Run `scripts.analyze_vc_paired_history` as a module with Eden Compute on the
workstation, using `--config configs/analyses/vc_paired_history.json --store {artifact_root} --work {output_dir}`.
Local fixtures use `python -m unittest discover -s tests -p test_vc_paired_history.py`.

## Design fixed before scoring

Use the [raw VC decoder](VC_UNIQUE_EMA.md) with seed 42 and one training
trajectory per recording. Only training and validation trials enter binning.
Compute channel normalization on training trials. Decode temporal frequency
from visual cortical spike counts with plain SGD and no feedback from the teacher.

Take 1,824 reference steps. Each batch samples two distinct trials per frequency
and direction combination, without replacement within a step. Copy the reference
student into the teacher for the first 32 steps, then track with fixed retention
0.995, close to the matched fixed control in the earlier experiment. Take
17 snapshots starting at 32 steps and then every 112 steps through 1,824.

At each snapshot hold the reference teacher fixed. Draw 16 batches from A
(0, 90, 180, 270 degrees) and 16 from B (45, 135, 225, 315 degrees).
Draw four distinct training trials per direction and frequency in every batch,
giving 80 trials per step. From the same student run four 32-step continuations
using the same batch bank, with no change to the reference path.

| Final group | Alternating | Blocked |
| --- | --- | --- |
| B | AB repeated 16 times | A × 16 then B × 16 |
| A | BA repeated 16 times | B × 16 then A × 16 |

Within each pair the final batch is identical, as is the within-group order.
The gradients at the final step can differ because the models have different
histories. Score recent coverage as one minus total variation distance between
the last 16 steps' stimulus histogram and a uniform target over 40 cells.
These schedules give 1.0 and 0.5. Recent repeat counts and order can also differ.

## Outcomes

For each endpoint student S evaluate a single interpolation mT + (1 − m)S
from the common frozen teacher T at each of 0.999, 0.995, 0.99, 0.95 and
0.90. Also evaluate T and S alone. Use mean cross-entropy on the source
validation trials with no resampling or reweighting. Test data do not enter
the comparison. This probes one teacher move after 32 steps.

The primary result is the difference between the two histories in how much
validation loss falls when increasing the student share from 0.1% to 10%.

- Gain within a history = loss at m 0.999 minus loss at m 0.90.
- Interaction = alternating gain minus blocked gain. Positive supports the hypothesis.
- Average equally over the two final groups, snapshots and recordings. Show
  each recording and both final groups. The snapshots share data and a common
  path, so they are repeated measurements. Inspect medians and the time course.
- Student advantage = blocked student loss minus alternating student loss.
  Check fixed teacher loss and the entire grid alongside the interaction.
  A positive interaction alone does not establish different optimal retentions.

## Files

`scores.csv` has one row per endpoint ordered by recording, snapshot, final
group B then A, and alternating then blocked. `pairs.csv` and `summary.csv`
have the paired differences and recording means. Each recording archive stores
the reference batches, per-snapshot batch banks, order indices, stimulus
metadata, source row IDs and split positions. Its validation logits follow the
recording's score rows with candidate axis given by `retentions`, including
the frozen teacher (1) and student (0). Indices reference the retained arrays.
No adaptive EMA is trained.
