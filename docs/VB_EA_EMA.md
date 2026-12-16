# Evidence-adaptive EMA on visual-area probes

This CPU analysis uses the two frozen VB unit-mean collections pinned in
[the pilot config](../configs/analyses/vb_ea_ema.json). Each has a 256-dimensional
vector per neuron. The analysis verifies both collections and checks that
metadata, activity windows and the six-area cohort match.

Run `python -m unittest discover -s tests -p test_ea_ema.py` for synthetic tests.
Use Eden Compute with the entry point `scripts/analyze_vb_ea_ema.py` as a module,
passing `--config configs/analyses/vb_ea_ema.json --store {artifact_root} --work {output_dir}`.
The analysis publishes locally in the artifact store. No W&B logging.

## Cohort and sampling

Use positive-rate units from six visual areas. The mouse is the unit of
generalization. Pool sessions within mice. Of the 46 development mice, 43
have at least 16 cells per area. Seed 42 assigns 32 to classifier fitting,
5 to choosing the fixed decay and 6 to diagnostic measurements. These mice
belong to the encoder development cohort. Reserve all 8 original evaluation
mice for final metrics. Standardize each feature using fitting neurons alone.

Each 32-step round draws 16 cells without replacement per mouse and area.
Draws can recur across rounds. Reshape the same draws into batches from one
mouse or 16 mice, with 8 neurons per area in each half. In the mixed condition
half the steps take each form in random order. Every two rounds each mouse
participates equally in both forms. The diverse halves use disjoint mice.
The three conditions and both encoders share the sampling plan and initialization.

## Estimators and controls

Train a 256 → 64 ReLU → 6 classifier for 30 epochs of 128 updates with plain
SGD at 0.03. Score the two half gradients of all classifier parameters at the
same weights using clipped twice their dot product divided by the sum of their
squared norms plus 1e-12. Smooth with retention 0.9 and linearly map the
score from [0, 1] to decay [0.9975, 0.99]. The diversity rule uses 0 for
one mouse and 1 for 16 mice directly. Copy the student for epoch one.
Afterward apply each EMA to post-update student states without feedback.

For each adaptive rule compare against its geometric-mean decay after warmup
and a within-epoch permutation of its decay sequence. Both controls preserve
the total product of retentions. Shuffling also changes serial correlation.
Select the best fixed grid value per trajectory by final validation loss.
Primary comparison is mixed sampling at each checkpoint.

## Reading the artifact

- `metrics.csv` and `per_mouse.csv` give final cross-entropy in nats and balanced
  accuracy as a fraction. Average cell losses within each mouse, then weight
  mice equally. Average class recalls within each mouse for balanced accuracy.
- `paired.csv` gives gains, positive favoring adaptation, with paired 95%
  percentile intervals from 10,000 resamples of the eight test mice conditional
  on these fits. They do not estimate between-seed uncertainty.
- `steps.csv` per trajectory records every update. One random step per eight
  after warmup compares reference loss before and after SGD, and slow versus
  fast teacher loss starting at the same fixed 0.995 EMA. Positive gains
  favor the update or faster averaging. `diagnostics.csv` groups probes by
  diversity. `correlations.csv` centers scores and gains within epoch first.
- `cohort.csv` maps indices in `batches.npz` and test predictions to units.
  Normalization, final parameters, logits, source and the verification summary
  are saved. Parameter order follows the two linear layers, weight then bias.
