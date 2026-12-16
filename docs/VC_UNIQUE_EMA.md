# Trial redundancy and EMA on Visual Coding spikes

Run the [config](../configs/analyses/vc_unique_ema.json) with Eden Compute on the
workstation. Use `scripts/analyze_vc_unique_ema.py` as a module and pass
`--config configs/analyses/vc_unique_ema.json --store {artifact_root} --work {output_dir}`.
Use `python -m unittest discover -s tests -p test_vc_unique_ema.py` for fixtures.

## Decoding problem

Fit a separate temporal CNN on each recording and sampling regime. Use the
source trial masks and positive, complete drifting-grating presentations
inside the recording domain. Classify temporal frequency from 98 bins of
20 ms from stimulus onset. Select the six configured cortical areas and
exclude units silent across training trials. Square-root transform counts and
standardize each channel over training trials and time with a 0.25 SD floor.
No encoder is used. The first convolution projects units to 16 channels.
Two temporal convolutions, ReLU, pooling and a linear head predict five classes.
Training is plain SGD, constant learning rate, mean cross-entropy, gradient
norm clipping and no teacher feedback. No W&B tracking is used for this analysis.

## Paired exposure

Use one seed, 32 common warmup steps and eight 224-step cycles. Each cycle
samples eight pools of 32 training trials per frequency, without replacement
inside each pool. In the constant schedule, each pool gets seven passes with
40 unique trials per batch. In each variable schedule, the same pool gets six
passes of 80 and one of 10. Repeat every example equally to fill 80 slots.
This matches per-trial exposure in both unique presentations and total slots.
Repeated slots give the same mean gradient as their unique subset. Different
trial IDs may still carry correlated signals.

Blocked training places all 96 high-count steps first, then 128 low-count
steps. Random training permutes the identical batches within each cycle.
The order inside both blocked phases is randomized. All three schedules have
40 distinct trials per step on average. Samples can recur across steps.

## Controllers and interpretation

At every warmup step copy the updated student. Subsequently, retention is
`0.99 ** (n / 80)` with n distinct trials, or a constant `sqrt(0.99)` for
the matched control. The shuffle randomizes retention within each cycle.
The inverted rule replaces n with 90 − n, rescaled to mean 40 per cycle.
These controls have identical cumulative log retention. The seven fixed
settings in the config compete on final validation cross-entropy per run.
One random step per eight also compares candidate teacher updates from
the same pre-step matched EMA toward the same updated student. Positive
fast_gain means less validation loss at 0.99 than 0.99875.

Use final trial-mean test cross-entropy as primary and balanced accuracy as
secondary. Report equal-weight session means and the three paired differences.
Positive gains in contrasts.csv favor adaptation. Check sensitivity to the
last low-count phase using late_ce and late_ba, averages at steps 96 and 224
within each of the final four cycles. Test outputs never control the selection
of a model, an averaging time scale or a stopping time.

The artifact contains split counts, input metadata, exact schedules, step
logs, validation forks, endpoint logits, final classifier weights, paired
scores, source and input hashes. Index arrays in batches.npz refer to the
retained trials in inputs.npz. The trial_ids array maps back to source rows.
