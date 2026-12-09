# Recorded downstream analyses

Preserved from MULTI_CHECKPOINT_EXTRACTION.md on 2026-12-07. These are historical
methods, results, and interpretations; copying them here does not rerun or
revalidate them. See [extraction guidance](../MULTI_CHECKPOINT_EXTRACTION.md) and
[the workflow](../WORKFLOW.md) for current operating instructions.

## Cell-type decoding on the dedicated evaluation animals

`scripts/decode_pretrain_eval_cell_types.py` consumes the 18 collections from
`pretrain-three-variants-all-epochs-20261202`. It fits a fresh shrinkage-LDA
decoder for each encoder checkpoint using only VB's `pretrain` partition,
then evaluates on the fixed `eval` animals. It checks animal separation across
all VB neurons before restricting to positive-rate, verified optotagged SST/VIP
neurons. Equal class priors, automatic covariance shrinkage and the evaluation
protocol are fixed; evaluation labels do not tune decoders or select epochs.

The primary cohort includes all labeled regions; a secondary cohort includes
raw VIS-prefixed regions, excluding VISC. Both retain the same neurons across
all 18 checkpoints. Firing-rate-only controls use the identical splits. Output
includes class recalls, balanced accuracy, macro F1, decoder coefficients,
evaluation predictions, cohort tables, paired animal-bootstrap intervals and
PNG/PDF/SVG epoch plots. Bootstrap resampling is within cell type over the
evaluation animals, with fixed fitted decoders. There are only three labeled
SST and two labeled VIP evaluation animals. VC has no dedicated evaluation
partition and IBL has no cell-type labels, so neither is a supervised target
for this protocol; all three encoder variants are evaluated on VB.

The frozen runner and validation logs are in
`runs/pretrain-eval-cell-types-20261202/`. The analysis work directory is
`artifacts/analysis_runs/pretrain-eval-cell-types-20261202/`; `completed.json`
identifies the published analysis. Run only within an authorized compute
allocation. Regression tests in `tests/test_pretrain_eval_cell_types.py`
check animal leakage, missing class support, optotagging evidence and invariance
of fitted decoder parameters to evaluation features.

## Fixed pretrain-to-eval brain-region decoding

`scripts/decode_pretrain_eval_regions.py` uses the 18 December 2 collections.
For each encoder checkpoint it fits four separate linear decoders on VB-only,
VC-only, IBL-only, and pooled VB+VC+IBL **pretrain** neurons, then evaluates each
decoder separately on the fixed VB and IBL **eval** partitions. The joint
decoder pools features from one encoder checkpoint at a time. It does not mix
different encoders' coordinate spaces. All pretrain/eval animal identities are
checked for overlap across the three datasets before filtering neurons.

The requested region scope is all supported regions for each training cohort.
Beryl gray-matter classes require at least 50 positive-rate training neurons
across five training animals. Eval data never determines class eligibility.
The classifier is LDA with automatic covariance shrinkage and equal class
priors, without tuning. Four matched firing-rate-only controls use the same
training classes. Region sets differ between decoder training cohorts.

Primary balanced accuracy uses the eval neurons whose regions are supported
by that decoder's training cohort. Coverage tables identify excluded regions.
An additional all-gray-eval score includes unsupported eval regions at zero
recall. Saved outputs include decoder coefficients, unit-level predictions,
probabilities, confusion counts, per-region recall, and separate VB/IBL epoch
plots. Confidence intervals use 2,000 paired eval-animal bootstrap draws and
condition on the fixed fitted encoders and decoders. There is no eval-based
epoch selection. Joint pooling does not equalize dataset sizes within regions.

The December 2 run uses existing CPU allocation `11533249`, eight single-thread
workers within ten allocated CPUs, and a frozen runtime under
`runs/pretrain-eval-region-decoding-20261202-job11533249/`. Its status and
preflight are under
`artifacts/analysis_runs/pretrain-eval-regions-four-training-cohorts-20261202/`.
`completed.json` identifies the final immutable analysis. Regression tests are
`tests/test_pretrain_eval_regions.py` and must run in an authorized allocation.

### Region decoding with the original paper's broad classes

The paper-taxonomy counterpart to the VB/IBL region panels is produced by
`scripts/decode_pretrain_eval_cosmos.py`. It maps each original Allen anatomical
label through the cached structure-tree ancestry to CB, CNU, CTXsp, HB, HPF, HY,
Isocortex, MB, OLF, or TH. Labels without one of these ancestors, including
root/void and fiber tracts, are excluded. This aggregates fine labels into broad
classes; it does not simply filter rows whose original acronym equals a broad
class. Positive-rate neurons are retained and the original pretrain/eval animal
partitions are checked for leakage across all datasets.

The comparison preserves the original figure's three encoders, E5–E30 cadence,
and equal-prior automatic-shrinkage LDA. It refits only the VB-to-VB and
IBL-to-IBL decoders. The ten classes are fixed in advance, with at least two
training neurons needed for fitting; the previous Beryl-specific 50-neuron and
five-animal eligibility cutoffs are not applied to the coarse task. All ten
IBL training classes are required. VB uses its represented classes, and both
panels report the number of evaluated classes. This can recover neurons from
fine regions previously omitted due to limited training support.

Outputs include balanced accuracy and macro-F1 figures, original-to-broad
mapping, per-class coverage, excluded counts, coefficients, predictions, and
2,000 paired evaluation-animal bootstrap intervals for balanced accuracy.
Macro-F1 in the figure averages over supported classes present in evaluation;
`macro_f1_fixed_10` additionally includes absent classes as zero in the CSV.
The run matches the paper's anatomical taxonomy, not its full classifier or
split protocol. It uses user-authorized CPU job `11640200`; the frozen runtime
and tests are under `runs/paper-cosmos-decoding-20261204/`, completion is in
`artifacts/analysis_runs/paper-cosmos-decoding-20261204/`, and review exports are
in `figures/paper-cosmos-decoding-20261204/`.

The user subsequently corrected the decoder choice to regular logistic
regression. Run the same script with `--decoder logreg` for the corrected
figures. This matches the local NuCLR evaluator's `StandardScaler` followed by
`LogisticRegression(max_iter=1000, solver="newton-cg", class_weight="balanced")`:
default L2 regularization with C=1, default tolerance, no tuning, no threshold
adjustment, and no oversampling. Both scaler and classifier fit training neurons
only. The benchmark evaluator explicitly enables balanced class weights.
Tests extract the original evaluator function without its Ray decorator and
verify identical parameters, probabilities, and predictions on synthetic data;
they also check that evaluation features cannot change the scaler. Real-data
predictions are reconstructed from saved raw-coordinate coefficients.

The logistic run preserves the coarse-region cohorts, animal splits, and all
18 encoder checkpoints from the preceding LDA run, including firing-rate-only
controls. It records scaler statistics, standardized and raw coefficients,
effective classifier parameters, training class weights, convergence counts,
and both macro-F1 and balanced accuracy. Nonconvergence fails the run.
The corrected runtime is `runs/paper-cosmos-logreg-20261204/`, completion is in
`artifacts/analysis_runs/paper-cosmos-logreg-20261204/`, and the figures are in
`figures/paper-cosmos-logreg-20261204/`. The earlier LDA artifacts remain labeled
as LDA and are preserved separately. The corrected analysis still uses our
encoders and animal partitions rather than replicating the paper's complete
experiment.

### Four encoders with fixed and tuned Cosmos logistic readouts

`scripts/decode_cosmos_tuned.py` adds Joint 10.5M at E5, E10, E15, E20, E25,
and E30 from `joint10m-pretrain537-all-epochs-20261203/collections.json` to
Joint 42M, VB-only 10.5M, and IBL-only 10.5M. It preserves the preceding
coarse-region cohort and its strict pretrain/evaluation animal partitions.
The figure has VB and IBL columns, a regular-logistic-regression top row,
and a tuned-logistic-regression bottom row. Matching vertical axes within
each column make the two rows directly comparable. Both macro-F1 and balanced
accuracy figures are exported; macro-F1 is the tuning objective.

Regular readouts use StandardScaler and class-balanced logistic regression
with C=1. Existing heads are copied from the verified parent analysis and
their predictions reconstructed on the current embeddings; the six new
Joint 10.5M heads per dataset use the identical estimator. Tuned readouts
select raw versus standardized features and C in {0.001, 0.01, 0.1, 1, 10}
using three StratifiedGroupKFold folds of pretraining animals (seed 42).
Each fold fits its scaler and class-balanced classifier on its training
animals only. All eligible neurons are used; there is no subsampling.
The classifier uses L2 logistic regression, newton-cg, tolerance 1e-4,
and a 1,000-iteration limit. Ascending C values warm-start within each fold;
the final full-training fit starts fresh. Nonconvergence is an error.

For multiclass decoding, threshold tuning means adding one learned offset
to each class logit before argmax. For every scaling/C candidate, offsets
are selected on its pooled out-of-fold predictions to maximize macro-F1.
The bounded search starts at zero, permits offsets in [-4, 4], and uses
up to three deterministic coordinate sweeps; each coordinate evaluates
every distinct classification change inside its bounds. This is an
approximate joint search, not a guarantee of the global optimum. The best
scaling/C/offset combination is selected by OOF macro-F1, with ties resolved
by smaller C and then raw scaling. The classifier is refit on all pretraining
neurons, and the selected offsets are frozen before held-out evaluation.
No eval feature statistics, labels, or scores enter tuning. The selected
OOF score is a tuning statistic, not an unbiased generalization estimate.

Artifacts include all 24 checkpoint identities, fixed and tuned heads,
CV grids, selected OOF logits, training-animal fold assignments, offsets,
eval predictions, class confusion matrices, and original taxonomy/cohort
files. Saved softmax outputs for tuned readouts are adjusted scores, not
calibrated probabilities. Synthetic tests compare the offset search against
brute-force coordinate optimization, check animal isolation and class
coverage, and reconstruct saved heads. The existing taxonomy and original
classifier equivalence tests run as well. This remains an inductive
comparison of our encoders and splits, not an exact paper replication.

The authorized CPU allocation is `11640200`. Frozen source and logs are in
`runs/cosmos-four-variants-tuned-20261205/`; progress and completion records
are in `artifacts/analysis_runs/cosmos-four-variants-tuned-20261205/`;
figures and review data export to `figures/cosmos-four-variants-tuned-20261205/`.
The completed analysis is
`2027698ec1c4a2aa587750918ffce7fe0b12b371a02d9f275a165045d5e29942`:
all 24 checkpoints, 100 scored readouts including the four rate controls,
eight passing validation tests, and 656 verified artifact files. The run
completed in 2,314.8 seconds. The main figure is
`cosmos_four_variants_macro_f1.png`, with PDF/SVG and balanced-accuracy
counterparts alongside it. At E30, Joint 10.5M achieves VB/IBL macro-F1 of
80.4%/63.0% with regular logreg and 78.6%/63.7% with tuning; Joint 42M gives
82.4%/59.9% and 80.5%/64.8%, respectively. These are held-out point estimates
from the existing single encoder runs, not evidence of a significant ranking.

### Few-shot adaptation using evaluation labels

`scripts/adapt_eval_cell_types_fewshot.py` extends the published fixed-split
decoders with user-requested target-label adaptation. It first reproduces each
original decoder and prediction exactly, then adapts its class means using
0, 1, 2 or 4 labeled evaluation neurons per cell type. The covariance remains
the shrinkage covariance fitted on pretrain neurons; class priors remain equal.
The updated mean is `(4 * source_mean + support_sum) / (4 + shots)`. Prior
strength four is fixed in advance without query-label tuning.

Each of 50 repeats reserves four evaluation neurons per type as a support pool.
The 1/2/4-shot subsets are nested and the remaining query neurons are fixed
within that repeat, including for the zero-shot baseline. All models and epochs
share the same draws. Every evaluation animal retains query neurons. This gives
204 all-regions or 111 visual-cortex query neurons per repeat. Evaluation
animals provide support labels, so this measures adaptation to those animals
with separate query neurons, rather than wholly label-unseen-animal decoding.

Outputs include support/query identities, adapted heads, query predictions,
mean balanced accuracy and gains over the matched zero-shot baseline. Figure
bands show the central 80% of support-draw scores. Separate table intervals
jointly resample a support draw and query animals within cell type, paired
across shot counts. These intervals condition on the original encoders and the
fixed adaptation rule. The original full-evaluation baseline differs slightly
from the matched-query zero-shot scores because support-pool neurons are
excluded even at zero shots.

The frozen run and review copies are under
`runs/eval-cell-types-fewshot-20261202/`, with published analysis identity in
`artifacts/analysis_runs/eval-cell-types-fewshot-20261202/completed.json`.
`tests/test_eval_cell_type_adaptation.py` checks nested disjoint sampling,
zero-shot identity, source-covariance preservation and paired uncertainty.

### Shared VB-only and joint embedding spaces

`scripts/compare_vb_joint_spaces.py` compares the matched VB-only 256D and joint
512D VB embeddings at all six saved epochs, using all VB regions. Centered
linear CKA measures matched-neuron geometry without requiring equal widths.
Evaluation controls subtract a pretrain-fitted linear log-firing-rate component
or center each evaluation animal separately; a single within-animal shuffled
pairing is a descriptive control, not a permutation significance test.

Bidirectional ridge maps fit only paired pretrain embeddings, without cell-type
labels. The fixed ridge penalty is 0.001 times mean source-coordinate variance.
Evaluation reconstruction R-squared reports total embedding variance explained,
relative to the evaluation mean. The original all-regions SST/VIP heads then
score native or mapped evaluation embeddings. Native predictions must reproduce
the published fixed-split analysis exactly. No evaluation support labels or
few-shot adaptation enter this comparison. The saved output also includes
decoder-score correlations, training spectra, mapping coefficients, prediction
arrays and animal-bootstrap intervals for readout accuracy.

CKA is a similarity index, not a fraction of shared dimensions. Linear variance
reconstruction and readout transfer describe information recoverable by the
specified maps; poor transfer alone does not prove that information is absent.
The model-size and pretraining-data differences remain confounded.

The frozen run, logs and review outputs are in
`runs/vb-joint-shared-space-20261202/`; the published identity is recorded in
`artifacts/analysis_runs/vb-joint-shared-space-20261202/completed.json`.

## VC representation similarity across encoders

`scripts/compare_vc_embedding_similarity.py` compares the same VC neurons across
the fresh VB-only 10.5M, IBL-only 10.5M, and joint 42M encoders at all six saved
epochs. Metadata and averaging-window identities must match exactly. Zero-spike
units are excluded identically from all checkpoints and metrics; `coverage.json`
records them. No PCA or coordinate alignment is applied. Full-cohort centered
linear CKA compares geometry despite the different feature dimensions; its
definition follows [Kornblith et al. (2019)](https://proceedings.mlr.press/v97/kornblith19a.html).

Two complementary measurements compare cosine geometry: Pearson/Spearman
correlations over 200,000 fixed random distinct-neuron pairs, and shared exact
cosine nearest-neighbor fractions at k=10 and 50. The latter uses 1,024 fixed
queries against all VC neurons, excluding self. Sampling uses seed 42 and is
shared by every checkpoint. These measurements are repeated after subtracting
session means, and after additionally projecting out the session-centered
log1p firing-rate vector. This is descriptive residualization on the VC cohort.

CKA controls shuffle neuron identities globally or within sessions; one fixed
permutation of each kind is used, without permutation p-values or confidence
intervals. Results describe these saved encoders and neurons. VC participated
in the joint encoder's pretraining but was unseen by the single-dataset
encoders, and the joint model is larger. Comparisons cannot isolate those two
effects. Similarity metrics weight neurons equally, so larger recordings
contribute more.

The December 2 run uses CPU allocation `11533249` and a frozen runtime under
`runs/vc-embedding-similarity-20261202-job11533249/`. Results are indexed by
`artifacts/analysis_runs/vc-embedding-similarity-20261202/completed.json`.
Metric invariance, residualization and exact-neighbor tests are in
`tests/test_vc_embedding_similarity.py` and run only inside an authorized allocation.

### Global versus local VC changes

`scripts/analyze_vc_global_local.py` reuses the verified positive-rate cohort and
saved neighborhood queries. At all six epochs it reports covariance spectra,
participation ratios, and matched-rank PCA comparisons (8–256 directions), both
variance-weighted and with equal variance per direction. Equal-weight overlap
is the sum of squared cosines of principal angles divided by rank. These are
descriptive fits to the full cohort, not held-out predictive mappings. It also
computes per-recording CKA at epochs 5 and 30 and recording-level summaries of
saved neighborhood overlap. Full-cohort CKA must reproduce the source analysis.

`scripts/analyze_vc_neighbor_context.py` follows up the observed increase in
same-recording shared neighbors. It repeats exact top-50 cosine searches at
epochs 5 and 30 using either only the query's recording or only other
recordings. Self-neighbors are always excluded. It separately reports the
contribution of same-probe neighbors and other probes in the same recording.
Candidate pool sizes differ, so epoch changes within a pool are the intended
comparison. Both scripts use original and session/log-rate-adjusted embeddings.

Endpoint intervals use 10,000 paired bootstrap resamples of equally weighted
recording means (57 recordings from 57 animals, seed 42). They condition on the
trained encoders, fixed sampled queries, and candidate neuron pool; they do not
measure training-seed uncertainty. In the December 2 results, cross-recording
top-50 agreement increases for all three pairs despite declining global CKA
and matched-rank subspace overlap. The unrestricted local gain also contains a
large increase in same-probe neighbors. Neither finding establishes biological
utility or separates probe-local biology from recording/context effects.

The frozen runtime, six numerical checks, and artifact verifier are under
`runs/vc-global-local-20261202-job11533249/`. Completed artifacts are indexed by
`artifacts/analysis_runs/vc-global-local-20261202/completed.json` and
`artifacts/analysis_runs/vc-neighbor-context-20261202/completed.json`. The latter
directory also contains `verified_summary.json`. These analyses used existing
CPU allocation `11533249`; no encoder training or external upload was performed.

### Joint VC residuals after separate single-dataset subtraction

`scripts/residualize_joint_vc_embeddings.py` analyzes E5, E15, and E30 only.
For each epoch it independently predicts the joint 42M embeddings from the
matched VB-only or IBL-only embeddings on the same 39,376 positive-rate VC
neurons. VC-only was explicitly excluded. Five outer animal folds provide
cross-fitted predictions; three inner animal folds select isotropic ridge
regularization from 0, 1e-5, 1e-4, .001, .01, .1, 1, and 10, scaled by mean
source-feature variance. Means/intercepts and mappings use training animals
only. Selection minimizes neuron-weighted squared prediction error, with
stronger regularization breaking numerical ties. No biological labels are used.

Residuals equal the original joint vectors minus their held-out predictions.
The primary statistic is centered residual variance divided by original
centered variance; its complement is variance removed. Ordinary pooled
cross-fitted SSE/SST R2 and a training-mean baseline R2 are also saved. Because
cross-fitted predictions and residuals need not be orthogonal, variance removed
is not the predicted component's energy. Residual-to-original CKA is reported
for the pooled cohort, each outer fold, and each animal. Bootstrap intervals
resample animals 10,000 times without refitting the mappings and therefore
condition on the fitted models. Joint pretraining already included VC; the
animal holdout applies to these mappings, not to the encoder.

Outputs include six float32 residual matrices, neuron identities, fold
assignments, all 30 fitted maps, inner validation losses, variance/geometry
tables, and PNG/PDF/SVG figures. Saved maps reconstruct every residual in the
post-run verifier. The frozen runtime and six numerical tests are under
`runs/joint-vc-residuals-20261202-job11533249/`; completion and verification
records are in `artifacts/analysis_runs/joint-vc-residuals-20261202/`.
Residual variance may contain nonlinear shared structure, mapping error, noise,
and distinct information; it is not a measurement of unique biological content.

The source-matched follow-up is implemented in
`scripts/residualize_joint_dataset_embeddings.py`: VB-only predicts joint
embeddings of VB neurons, and IBL-only predicts joint embeddings of IBL neurons.
It reuses the same tested nested animal-fold ridge procedure at E5/E15/E30,
with positive-rate filtering and exact neuron/window matching within each
dataset. All available pretrain and eval sessions participate in this
descriptive cross-fitting analysis; it is not an external eval-only analysis.
Each animal stays in one outer fold even when it has multiple sessions.
Coverage, six residual matrices, thirty fitted maps, and inner validation
scores are published together. Completion and full reconstruction verification
are indexed under
`artifacts/analysis_runs/joint-source-matched-residuals-20261202/`.
The runtime is under `runs/joint-source-matched-residuals-20261202-job11533249/`.
`scripts/plot_joint_residual_remaining.py` renders the requested two panels,
with only remaining-variance bars and animal-bootstrap intervals. Dataset
labels are explicit so this figure cannot be confused with the VC analysis.

### Shared and complementary E30 residuals with Joint 10.5M

`scripts/analyze_shared_complementary_residuals.py` tests whether the Joint
10.5M residual can be reconstructed from complementary VB-only and IBL-only
10.5M residual representations. All three encoders have 256-dimensional
embeddings. It uses E30, exact paired neuron/window identities, and all
positive-rate neurons regardless of anatomical label. VB and IBL are separate
analyses, each fitted on its pretraining animals and evaluated on its original
held-out animals. This removes shared structure, not the union of everything
either single-dataset model can explain; it does not test dataset clustering.

Shared structure is operationally defined by regularized CCA between the two
single-dataset encoders. Covariance regularization is 0.001 times mean feature
variance, without coordinatewise standardization. Paired canonical scores
are normalized to unit training variance. The shared rank is the leading
component prefix whose mean correlation across three validation-animal folds
stays above 0.9. Cutoffs 0.8 and 0.95 provide sensitivity analyses. This is an
approximate definition of linearly shared structure, not an information-theory
intersection. Final shared ranks use training data only, never eval correlations.

Each single-model embedding loses its OLS reconstruction from its own selected
canonical scores. Joint embeddings lose their OLS prediction from the average
of the two paired score vectors. All intercepts and maps fit training neurons.
Using each single view's own scores avoids the algebraically forced
anticorrelation that can arise if both views are residualized against their
average. Joint subtraction can still leave disagreements within approximately
shared components, so unexplained signal need not be novel joint information.

Ridge maps predict the joint residual from the VB-only residual, the IBL-only
residual, or their concatenation. Additional maps predict each single-model
residual from the other, and predict original joint embeddings from the raw
concatenated single-model embeddings. Ridge penalties are selected from
0, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1, and 10, relative to source-feature variance.
Three outer training-animal folds minimize squared validation error; all CCA
maps, subtraction maps, and shared-rank selection are refit inside each fold,
with three inner animal folds selecting that fold's shared rank. Stronger
penalties break numerical ties. Final maps use all pretraining animals.

Reported outcomes include eval R2 for each predictor, the incremental R2 of
adding either residual to the other, centered joint variance remaining,
bidirectional residual predictability, residual CKA, and similarity between
the two fitted contributions in joint coordinates. R2 uses total held-out
centered variance and is not clipped at zero. Paired bootstrap intervals use
2,000 eval-animal resamples conditional on the fitted maps. Within-animal
centered scores and 30 within-animal paired-input shuffles assess whether
reconstruction reflects neuron identity rather than only animal-level means.
These controls do not eliminate every session, firing-rate, or biological
confound. Joint pretraining also includes VC, and no unique causal or biological
decomposition is asserted.

The figure has VB/IBL rows and columns for reconstruction, incremental
contributions, and threshold sensitivity. Exports include all maps, rank and
ridge validation results, paired eval predictions, cohort identities, bootstrap
draws, and full train/eval residual matrices at the primary 0.9 cutoff.
The frozen runner and synthetic recovery, rotation-invariance, and animal-fold
tests are in `runs/shared-complementary-e30-20261205/`. The authorized CPU job
is `11672357`; completion records are in
`artifacts/analysis_runs/shared-complementary-e30-20261205/`, and exports are in
`figures/shared-complementary-e30-20261205/`.

The completed numerical analysis is
`87330ac73f5fe9ddca1656da47903502852911cf3e614a4ca3df28b6b6e37b0e`
(76 verified files; 210.2 seconds; three synthetic tests passed). At the primary
0.9 cutoff, the shared ranks are 18 for VB and 17 for IBL. Evaluation contains
12,009 VB neurons from eight animals and 3,778 IBL neurons from 13 animals;
training contains 60,361/46 and 50,639/122 neurons/animals, respectively.
VB-only, IBL-only, and combined residuals explain 73.3%, 37.4%, and 76.4% of
joint residual variance on VB, versus 48.9%, 65.1%, and 72.2% on IBL.
Adding IBL residuals to VB residuals improves VB reconstruction by 3.16 pp
(conditional 95% animal-bootstrap interval 2.92–3.41 pp); adding VB residuals
to IBL residuals improves IBL reconstruction by 7.07 pp (6.35–7.92 pp).
After removing animal means, combined R2 remains 76.49%/72.09%. Residual CKA
between the single-model views remains 0.384/0.515, and bidirectional residual
prediction explains approximately 38–45% of the other view's residual variance.
Thus this operational decomposition supports complementary, dataset-weighted
contributions, without establishing independent residual components.

`scripts/verify_shared_complementary_residuals.py` reconstructs all six
dataset/cutoff cases from saved maps, checks neuron identities and held-out R2,
and verifies the primary full residual matrices. It creates a separate
presentation artifact with fixed comparative axes and explicitly annotated
negative shuffle controls, preserving the original numerical artifact.
The verification record is `verified.json` beside `completed.json`; the
presentation figures are under the export directory's `presentation/` folder.

## Layerwise rate analysis

`scripts/extract_layerwise_embeddings.py` extracts the final NuCLR E30 and
NuCLR-RD E29 checkpoints from an existing multi-checkpoint plan. It reuses every
session, neuron and window in those published collections. It records the input
projection, both temporal blocks, the spatial and temporal residual stages of
each spatiotemporal block, and the output. Each stage is averaged over temporal
latents within a window, then over all windows per neuron. RD's output includes
only its 255 content coordinates; its intermediate stages have 256 dimensions.
The dedicated rate head is never included in this comparison.

```bash
bash scripts/run_existing_gpu.sh JOB_ID .venv/bin/python -u scripts/extract_layerwise_embeddings.py \
  --reference artifacts/extraction_runs/nuclr-and-rd-all-checkpoints \
  --work artifacts/extraction_runs/layerwise-final-checkpoints --workers 12
```

Run only when the GPU is free within the allocation. This runner saves session
means, metadata and checksums as separate artifact collections, avoiding the
storage cost of window activations at every stage. It checks forward parity
against the original model and compares final means with the existing output
collection for every session. Completed session shards can be reused after an
interruption with the same extraction recipe. Use only one writer per work directory.

Inside an existing compute step, run `scripts/analyze_layerwise_rates.py` with
`--extraction` pointing to the layer extraction work directory, `--source`
identifying the original `per_dataset_rate_encoding_trajectories_v1` analysis,
and `--workers 6`. It fits intercept-bearing linear regressions for raw Hz and
log1p Hz separately within VB, VC and IBL. All layers use the original five
animal folds, neurons and targets. Final-layer out-of-fold predictions must
match the earlier analysis. Probe weights, predictions, folds, metrics and
PNG/PDF/SVG figures publish under `artifacts/analyses/<analysis_id>/`;
`rate_analysis.json` in the work directory points to that artifact.

These scores measure linearly recoverable **neuron-average** rate. They do not
measure window-level decorrelation, nonlinear information, or generalization
to animals absent from encoder pretraining. Figures include the full R² scale
and an enlarged view of the same curves.

When explicitly authorized to interrupt training,
`scripts/interleave_layer_analysis.py` can run inside the same existing GPU
allocation. It waits for the next epoch checkpoint before terminating the old
training step, waits for that step to release its resources, then runs the argv
lists from its work directory's `commands.json`. Its `finally` block resumes
the existing six-run queue from the completed checkpoint even if analysis
fails. It requests no allocation. `training_pause.json` records the checkpoint;
`controller.log` records analysis and resumption. This controller is specific
to the existing single-dataset queue and its completed 12-collection prerequisite.

## Matched E10 visual-region comparison

`configs/extraction/nuclr_vb_only_e10_all_datasets.json` extracts the completed
VB-only NuCLR E10 encoder on all VB, VC and IBL recordings with the original
window selection and bf16 inference settings. Extraction preserves complete
probe populations; visual-region filtering happens only when fitting probes.

`scripts/compare_e10_visual_regions.py` compares that collection with the
published multi-dataset NuCLR E10 and NuCLR-RD E10 collections. Pass `--single`
and `--reference` extraction work directories and a separate `--work` analysis
directory inside an existing CPU allocation. It validates the requested
cohorts before waiting for the single-dataset extraction to publish. With
`--preflight-only`, it performs just that validation.

All three models use the same positive-rate neurons, window means, and five
stratified animal folds within each dataset. The exact six classes are VISal,
VISam, VISl, VISp, VISpm and VISrl. Unlike the previous five-animal eligibility
rule, this explicitly requested comparison includes IBL VISal (86 neurons
from three animals). Every training fold must contain all six classes; some
test folds can omit a class. Primary scores pool all held-out predictions and
report six-class balanced accuracy (chance 1/6). RD uses content coordinates.
The classifier is the existing shrinkage LDA with equal class priors.

Saved outputs include overall/fold scores, per-area recalls, predictions,
confusion counts, cohort identities, consumed payload digests, paired model
differences and figures. Confidence intervals resample animals 2,000 times
with fixed out-of-fold predictions; they do not capture encoder seed or probe
refit variability. E10 matches epoch count but does not match optimizer steps,
data exposure or learning-rate schedule: the VB-only run used a ten-epoch
schedule and the multi-dataset runs used thirty-epoch schedules. VC and IBL
were absent from the VB-only encoder's pretraining, although their labeled
training-fold neurons are used to fit their respective downstream probes.

### Single-dataset versus scaled E10 models

`scripts/run_e10_single_scaled_comparison.sh` extends the comparison to four
models per dataset: NuCLR single, NuCLR scaled, NuCLR-RD single, NuCLR-RD scaled.
"Single" means pretraining on the evaluated dataset only; "scaled" means
pretraining on VB+VC+IBL. Both RD probes exclude the dedicated rate coordinate.
The six-region task, animals, folds, and uncertainty calculation remain the same.

Run through `bash scripts/run_existing_gpu.sh JOB_ID bash
scripts/run_e10_single_scaled_comparison.sh` only on an idle existing allocation.
The runner validates the probe code, extracts missing single-dataset E10
embeddings (VB RD, VC both, IBL both), and then runs three parallel CPU probes
using that allocation's CPUs. VC/IBL checkpoints share loaded input batches.
The already published VB-only NuCLR and scaled collections are reused.
No allocation is requested. Extraction is resumable; outputs include all window
embeddings and unit means from full recordings, retaining optotagging exclusions.

`scripts/compare_e10_single_scaled.py` also runs separately when all inputs are
published. It compares source fingerprints and inference settings within each
dataset, validates E10/model identities, and checks exact metadata and window
agreement before probing. All previously evaluated scaled-model scores and the
VB-only NuCLR score must reproduce the earlier analysis before publication.
Overall scores, six pairwise differences per dataset, per-region recalls,
predictions, and PNG/PDF/SVG figures are saved in a new immutable analysis.
`artifacts/analysis_runs/e10-single-scaled-four-models/completed.json` points to it.
The E10 schedule/update-count caveat and limited IBL VISal animal support still
apply; this is not a matched-compute estimate of the effect of scaling.

The active four-model run was resumed from an isolated code snapshot after
unrelated training changes in the shared checkout triggered the source-integrity
guard. `artifacts/analysis_runs/e10-single-scaled-four-models/recovery.json`
records the active runtime and Slurm step, plus a separately verified fallback
snapshot at `runtime/`. Both reproduce the original source and package
fingerprint; all extraction integrity checks remain enabled. Use the recorded
active runtime and its `PYTHONPATH` when resuming this comparison, and first
check the active step to avoid starting duplicate recovery work.

### VB-only principal-component ablation

`scripts/ablate_vb_cell_type_pcs.py` uses the six VB-only checkpoints and the
original all-region SST/VIP pretrain/eval cohort. It removes 0, 1, 2, 4, 8, 16,
32, 64, 96, 128, or 192 leading PCs, then refits a probe. PCA centers unscaled
embeddings and fits all pretrain neurons without labels. The original automatic
shrinkage LDA is fitted to residuals in the original coordinates; k=0 must
exactly reproduce the published predictions. This preserves its covariance
estimator's coordinate dependence instead of conflating a PCA rotation with
component removal.

A separate numeric-shrinkage LDA uses retained PC coordinates, equal class
priors, and shrinkage strengths 0.0001, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5,
0.75, and 1. Four stratified folds of pretrain animals select shrinkage for each
k using pooled out-of-fold balanced accuracy. PCA is refit within each fold,
excluding every neuron from validation animals, including unlabeled neurons.
Strongest shrinkage breaks score ties; smallest k breaks ties when selecting
k. Removing the lowest-variance PCs provides a matched-dimensionality control.
An additional top-PC sweep holds the pretrain-selected k=0 numeric shrinkage
fixed, separating PC removal from changes in the selected shrinkage strength.
The fixed external eval animals are outside this inner tuning procedure.
Encoders remain frozen and were pretrained on the inner validation animals
without cell-type labels; this validates the probe, not encoder pretraining.

Outputs include complete sweeps, inner validation scores/predictions, selected
k markers, fitted heads, PCA axes/eigenvalues, eval predictions, and paired
animal-bootstrap intervals. The eval set was already inspected in previous
analyses, so this is an exploratory diagnostic rather than a new untouched
confirmation. No few-shot eval labels are used. The runtime and review copy
are in `runs/vb-cell-type-pc-ablation-20261202/`; execution uses an existing
CPU allocation and writes no external W&B data.

### Fixed balanced logistic-regression comparison

`scripts/decode_pretrain_eval_logistic.py` applies scikit-learn
`LogisticRegression(solver="newton-cg", C=1.0, max_iter=1000,
class_weight="balanced")`, with the default L2 regularization, to all eighteen
checkpoints. It uses raw full-dimensional embeddings and the exact all-region
VB SST/VIP cohort from the original pretrain-to-eval LDA analysis. No scaling,
PC removal, hyperparameter tuning, oversampling, or eval-label adaptation is
applied. Class weights derive only from pretrain label counts. A convergence
warning or reaching the iteration limit fails the run rather than silently
publishing an unconverged fit.

Original LDA predictions must reproduce from saved heads on the matched input
neurons. Outputs include logistic coefficients, predictions and probabilities,
class recalls, balanced accuracy, ROC AUC, iteration counts, effective model
parameters and sklearn version, paired differences from LDA, and figures.
Intervals use the same 2,000 paired animal-bootstrap draws within cell type.
Fixed C is sensitive to feature scale; this comparison does not tune away
scale differences between encoders. The existing eval set has already been
inspected and has only fourteen labeled VIP neurons across two VIP animals.
Runtime and review outputs are in `runs/pretrain-eval-logistic-20261202/`.

### Tuned logistic refitting versus retaining earlier VB-only decoders

`scripts/compare_logistic_refit_retained.py` compares fresh and retained logistic
decoders for the inductive VB-only 10.5M encoder at E5/E10/E15/E20/E25/E30.
The task uses the same all-region optotagged SST/VIP cohort: 1,190 pretrain
neurons from 27 animals and 212 eval neurons from five disjoint animals.
No LDA decoder is fitted or scored in this analysis.

Four genotype-stratified pretrain-animal folds (seed 42) select raw versus
coordinate-standardized features and C from 1e-5 through 1e3 in decade steps.
Each fold fits its scaler only on its training neurons. Both panels use
class-balanced L2 logistic regression with newton-cg, tolerance 1e-6, and at
most 1,000 iterations; nonconvergence fails the run. The left panel maximizes
pooled out-of-fold balanced accuracy at score threshold zero. The right jointly
selects scaling, C, and a score threshold maximizing the same training-only
out-of-fold objective. Threshold ties prefer the value closest to zero;
configuration ties prefer smaller C, then raw features. These selection scores
are not independent estimates of generalization performance.

After fitting each selected model on all pretrain labeled neurons, a retained
curve freezes that source epoch's scaler, coefficients, intercept, and threshold
and applies them directly to each later checkpoint. No later-epoch adaptation,
alignment, eval labels, or eval feature statistics enter model selection or
fitting. A retained curve's starting point is exactly the refit result. E30
therefore contributes one point. This comparison includes coordinate and scale
drift as part of frozen-head transfer.

Outputs include each candidate's training out-of-fold scores, fixed animal
folds, selected settings, fitted pipelines and equivalent raw-coordinate heads,
all evaluation predictions, class recalls, ROC AUC, paired retained-minus-refit
differences, and PNG/PDF/SVG figures. CSV intervals use 2,000 paired eval-animal
bootstrap draws within cell type and condition on fitted models. The eval set
has been inspected previously and contains only fourteen VIP neurons from two
animals, so this remains exploratory. The frozen runtime and tests are under
`runs/vb-logistic-refit-retained-20261203/`; completion is recorded in
`artifacts/analysis_runs/vb-logistic-refit-retained-20261203/`, and review copies
are in `figures/vb-logistic-refit-retained-20261203/`. The user authorized CPU
allocation `11579600` for this analysis.

## Residual representation decoding at E5, E15, and E30

`scripts/decode_residual_representations.py` compares single-dataset embeddings
(256D), joint residual embeddings (512D), concatenated residual plus single
embeddings (768D), and regular joint embeddings (512D). Cell type uses the
all-region optotagged VB SST/VIP cohort with VB-only subtraction. Region uses
VB-only subtraction on VB neurons and IBL-only subtraction on IBL neurons,
with each dataset's previously selected training-supported Beryl regions.
All four representations use identical labeled neurons and fixed pretrain/eval
splits. The single and joint predictions must exactly reproduce the preceding
cell-type and region analyses.

The earlier residual matrices cross-fitted over both pretrain and eval animals
are not reused. For each dataset and checkpoint, three animal folds within
pretrain select the ridge penalty for the single-to-joint map by embedding MSE.
The map is then fitted on all positive-rate pretrain neurons and applied
unchanged to pretrain and eval embeddings. No eval embeddings or labels enter
fitting. Training residuals are in-sample for this unsupervised map, like other
training-fitted feature transforms; downstream generalization is evaluated
on the separate eval animals. No firing-rate subtraction is applied here.

Probes use equal-prior LDA with automatic covariance shrinkage, preserving
the previous decoder settings. The primary score is balanced accuracy.
All six pairwise differences have 2,000 paired animal-bootstrap intervals,
stratified by cell type for SST/VIP and using the previous region-bootstrap
protocol for region. Intervals condition on fitted maps and decoders.

For a frozen map `joint = residual + single @ weights + intercept`, the
concatenated representation retains the entire joint representation and
the single embedding. Its comparison with joint therefore measures decoder
accessibility and regularization as well as feature content. Shrinkage LDA
is sensitive to these coordinate changes; concatenation need not improve
finite-sample decoding. Residual decoding does not establish uniquely
biological information or exclude nonlinear shared signal. Cell-type eval
contains only five animals and fourteen VIP neurons across two animals.

The frozen runtime, tests, and reconstruction verifier are in
`runs/residual-representation-decoding-20261202-job11533249/`. Completion
and verification records are under
`artifacts/analysis_runs/residual-representation-decoding-20261202/`.
Outputs include all six maps and residual matrices, 36 decoder heads,
predictions, class recalls, paired differences, and cell-type/region figures.

### E30 residual UMAPs

`scripts/plot_joint_residual_umaps.py` visualizes the E30 residuals on exactly
the supported-region eval cohorts above: 11,430 VB neurons and 2,836 IBL
neurons. Separate unsupervised UMAP fits use the raw 512D residuals, Euclidean
distance, 15 neighbors, min_dist 0.1, and seed 42. No subsampling, feature
scaling, PCA, or firing-rate subtraction is applied. Beryl labels enter only
the coloring step, with consistent colors for regions present in both panels.
The two coordinate systems are not aligned; distances and cluster sizes are
not calibrated information measures. Session/animal structure can contribute
to clustering. CSV coordinates retain neuron identities, animals, and regions.

The frozen runtime is `runs/residual-umaps-e30-20261202/`; completion records
are in `artifacts/analysis_runs/residual-umaps-e30-20261202/`. Execution uses
two explicitly authorized CPU cores in allocation 11531012, with no GPU.

`scripts/recolor_joint_residual_umaps.py` preserves those coordinates and neuron
identities while coloring separately by animal, recording session, and original
firing rate. The rate scale is logarithmic and shared across both panels over
the full observed range. Metadata are joined by unit_uid and checked against
the original region-decoding cohort.

`scripts/analyze_residual_recording_structure.py` quantifies recording structure
on those exact E30 eval neurons in the original 512D residual space. A nested,
neuron-weighted sum-of-squares decomposition separates between-animal,
between-session-within-animal, and within-session variance. Session totals
already include animal effects. The exact permutation-null expectation for
each group-mean fraction is (number_groups - 1)/(number_neurons - 1).
Additive region-plus-animal/session OLS models report incremental fractions
relative to region means alone, using the original total variance denominator.
This adjustment is descriptive and does not establish a causal recording effect.

Five within-session neuron folds test predictions from training-only group
centroids; this evaluates new neurons in known animals/sessions, not unseen
animals. A separate neighborhood analysis uses 1,024 fixed random query neurons
and 15 exact Euclidean neighbors in the full cohort, excluding self, in both
512D and the saved 2D UMAP. Random-neighbor expectations preserve query group
frequencies. Group means explain only a subset of possible identity information;
local clustering can remain strong despite low group-mean variance fractions.
Four synthetic tests cover nesting, the exact shuffle expectation, anatomical
confounding, centroid prediction, and self-exclusion. Runtime and logs are in
`runs/residual-recording-structure-20261202/`; completion records are under
`artifacts/analysis_runs/residual-recording-structure-20261202/`.

## Frozen VC cell-type decoder transfer between single-dataset encoders

`scripts/transfer_vc_cell_type_decoder.py` reuses the frozen LDA heads from
VC three-class decoding analysis
`dfa23fb819e0a71451eabea3727bd7b19a958333f519ff25b70f3aa421c271e8`.
These heads were trained on VC Pvalb/SST/VIP labels using VB-only encoder
embeddings; this is not a decoder trained on VB neurons. Evaluation preserves
the exact 655 labeled VC neurons, 16 animals, five held-out-animal folds, and
six epochs. Native VB-only and IBL-only predictions must reproduce exactly.

The frozen VB head is applied to raw IBL-only embeddings, to IBL-only
embeddings aligned by translation plus orthogonal Procrustes and an isotropic
scale, and to IBL-only embeddings mapped by ridge regression with intercept.
Each mapping uses all positive-rate paired VC neurons from that fold's
decoder-training animals, including their unlabeled neurons. All neurons from
test animals and other nontraining animals are excluded. Alignment receives
no cell-type labels. Three inner training-animal folds select ridge strength
by embedding MSE; test classification accuracy does not select mappings.

All methods use the same frozen VB head without refitting. The mappings and
composed readouts are checked algebraically; saved maps, predictions, baseline
reproduction, bootstrap intervals, and leakage audits are verified. Paired
5,000-draw animal bootstraps resample within the three cell types and condition
on fixed out-of-fold predictions; they do not refit the mapping or decoder.
Alignment uses auxiliary paired training neurons, so gains over native IBL
LDA can reflect representation-informed regularization as well as shared signal.
Failure of a specific alignment/readout does not establish absent information.

Runtime and verification are in `runs/vc-decoder-transfer-20261202/`; completed
analysis and verification IDs are recorded in
`artifacts/analysis_runs/vc-decoder-transfer-20261202/`. Both original and
labeled-subset CKA, fold-level held-out embedding R-squared, class recalls,
confusion matrices, all pairwise accuracy differences, and figures are saved.

## Three-source shared structure on VC at E10 (December 5)

`scripts/analyze_vc_three_view_shared.py` compares existing E10 neuron-mean
embeddings from VB-pretrain88 10.5M, IBL-pretrain391 10.5M, VC-only 10.5M,
and joint-pretrain537 10.5M. All four collections match on neuron metadata
(ignoring partition labels only) and averaging-window hashes. There are
39,376 positive-rate VC neurons from 57 animals/sessions. VC-only and joint
pretrained on VC; VB-only and IBL-only did not. This is transductive encoder
evaluation on VC for the former two, with animal-held-out downstream mappings.

The shared space excludes joint. A variance-relative regularized three-view
SUMCOR block covariance eigenproblem supplies paired source directions.
Per-view scores have unit training variance; their equal-weight mean is the
shared predictor. Each retained leading direction must meet the correlation
threshold for all three source pairs in three-fold training-animal validation.
Five outer animal folds fit and evaluate the entire procedure. The shared-space
covariance penalty is 0.001 and the joint ridge mapping penalty is 0.01, both
relative to mean feature variance and fixed in advance. No biological labels
or joint embeddings select the shared axes. A separate concatenated-full-view
ridge control measures the predictive union rather than the common space.

At the primary 0.9 threshold, folds retain 35–39 axes and 42.66% of centered
joint variance remains (conditional 95% animal-bootstrap interval 41.90–43.45%).
Thresholds 0.8 and 0.95 leave 32.31% and 53.92%, respectively. Uncentered
residual energy fractions are also saved and are nearly identical. Using all
three full views together leaves 10.29% residual variance (held-out R2 89.71%).
Thus the shared-space remainder is not synonymous with information unique to
joint: it can include source-specific/pairwise signal, imperfect alignment,
nonlinear shared structure and noise. Pairwise raw linear CKA ranges 0.7847–0.9286.

The numerical artifact is
`34e0b297fc9f54fdea398c4e886daf37c83e717e0534c0cb88f5e479f0333706`;
the polished presentation artifact is
`7f28ae096491cbcea5c7d00b56961bb871f4e32b238e764c8d5e84d732906dde`.
Export: `figures/vc-three-view-shared-e10-20261205/presentation/`.
Runtime: `runs/vc-three-view-shared-e10-20261205/`; results and verification:
`artifacts/analysis_runs/vc-three-view-shared-e10-20261205/`.
Job 11673690 used six CPUs for the analysis (39.7 seconds after imports),
then one CPU for verification/presentation. Synthetic tests check recovery of
three-way common axes, exclusion of two-view-only axes, rotation invariance,
and zero-rank handling. The verifier reconstructs all held-out predictions
from saved maps, verifies animal separation and all reported point estimates,
and validates artifact checksums. All 43 numerical files passed verification.

## Characterizing the three-source VC residual (December 5)

`scripts/examine_vc_shared_residual.py` examines the primary rho=0.9 residual
from the preceding E10 analysis, comparing original joint embeddings, the
removed shared prediction, and residual. All 39,376 VC neurons/57 animals are
used for rate and geometry. Region decoding uses 33,907 neurons from 26 Beryl
gray regions with at least 50 neurons and five animals. Each animal has one
session, so these identities are inseparable; dataset identity is constant VC.

Region and rate probes reuse the five outer animal folds. Decoder-training
shared predictions/residuals are rebuilt with three-fold cross-fitting strictly
inside each outer training cohort; each inner subtraction selects its rank
using three further training-animal folds. This avoids the indirect leakage
that would result from splitting the pooled out-of-fold residual matrix again.
Outer-test features reproduce the parent maps. Region heads are scaled,
class-balanced logistic regression, C=1; rate heads use standardized ridge,
alpha=10, predicting log(1+Hz). Reverse rate-to-representation probes use a
five-knot cubic spline and ridge alpha=1. No biological labels tune subtraction.

Region macro F1 is 49.07% joint, 32.71% shared, 41.31% residual, and 2.74%
rate-only. Rate prediction R2 is 97.76%, 97.66%, and 2.42%, respectively.
Conversely, rate explains 0.1768% of residual variance beyond the training-mean
baseline (95% animal-bootstrap interval 0.1459–0.2067%). Region/rate intervals
condition on fixed models and use 2,000 animal resamples.

Identity decoding uses the 8,694 neurons/12 animals of outer fold zero only,
so one fixed subtraction map is applied to every neuron and was fitted on
different animals. Three neuron folds preserve every identity in training:
this measures known-recording identity, not generalization to unseen animals.
Balanced accuracy is 97.53% joint, 76.65% shared, 93.41% residual, 9.56%
rate-only, and 23.16% region-only; chance is 8.33%. **Use the final report's
identity intervals**, which resample neurons within each fixed identity.
The initial numerical artifact's identity-class-resampled macro-F1 intervals
drop target classes while retaining their prediction vocabulary and are
superseded. Point estimates and all fitted heads are unchanged.

PCA uses unstandardized pooled residuals: PC1/PC2 explain 5.21%/4.14%; 21 PCs
explain 50%, and 96 explain 90%. Descriptive animal/session mean differences
account for 3.67% of total residual variance, or 2.93% within the single-map
identity cohort; outer subtraction-fold means account for 0.341%. Clustering
uses 96 PCs. An exploratory MiniBatch sweep over k=2,4,8,12,20 selected k=4;
full KMeans refinement with ten starts and three seeds gives seed ARI >0.997,
but silhouette only 0.0093 versus 0.0237 for a matched-covariance Gaussian
reference. This provides no convincing evidence for discrete biological
clusters. Final cluster-region AMI is 0.0937, animal AMI 0.0143, fold AMI 0.0016.

Numerical artifact:
`75fa629c3a42e2e783f70317a1a4ba54d92f5e26b8d4823cb222c92e6ed64381`.
Final diagnostics artifact (corrected identity intervals, full KMeans, plots):
`f67e82f1623e6ebf8a8d5a147fdef2c42a92168cbeaed122453ddc03e60de7f4`.
Figures and final results: `figures/vc-residual-characterization-e10-20261205/final/`.
Runtime/tests: `runs/vc-residual-characterization-e10-20261205/`; completion,
verification and finalization records:
`artifacts/analysis_runs/vc-residual-characterization-e10-20261205/`.
Job 11673690 used six CPUs for initial fitting (72.9 seconds after imports),
one for independent prediction/split/PCA checks and three for final cluster
checks. All 101 numerical and 22 final files were checksum-verified; three
synthetic tests cover nested separation, known-signal recovery and fixed-class
identity bootstrap behavior. No GPU or new allocation was used.

## Cell-type probe of the three-source VC residual (December 5)

`scripts/decode_vc_shared_residual_celltype.py` adds Pvalb/SST/VIP decoding to
the E10 residual characterization. The source-verified optotagging annotations
yield 655 positive-rate neurons: Pvalb 167/5 animals, SST 293/6, VIP 195/5.
Unlabeled neurons are not negative examples. The same five outer animal folds
and previously saved nested subtraction maps are reused; labeled training
features are reconstructed from inner out-of-fold maps, excluding all outer
test animals. Heads are scaled class-balanced logistic regression, C=1, with
no tuning. All 20 saved heads reproduce their predictions algebraically.

Balanced accuracy / macro F1: joint 46.27/47.16%, shared 42.93/43.05%, residual
37.51/38.48%, rate-only 40.18/33.20%. Residual balanced accuracy's conditional
95% interval is 30.28–46.59%, including 33.33% chance. Residual minus joint
balanced accuracy is -8.77 pp (paired interval -14.55 to -2.80 pp); macro F1
difference is -8.68 pp (-14.17 to -2.45 pp). Residual per-class recall is
41.32% Pvalb, 49.15% SST, 22.05% VIP. The 5,000 paired bootstrap draws resample
animals within each verified cell type and condition on fitted models. There
are only 5–6 animals per type; this does not establish absent nonlinear signal.
VC-only and joint encoders saw VC during pretraining; holdout applies downstream.

Artifact: `c678283ed9c2dfb355359b69f725773a51b78bdaf6ea48321413ce684f32c92c`.
Figures: `figures/vc-residual-celltype-e10-20261205/`.
Runtime: `runs/vc-residual-celltype-e10-20261205/`; completion and verification:
`artifacts/analysis_runs/vc-residual-celltype-e10-20261205/`.
Job 11673690 used two CPUs for fitting (7.2 seconds after imports). Verification
checks artifact hashes, all point estimates and intervals, animal isolation,
and synthetic exact paired-bootstrap differences. No new extraction was needed.

## VB-only / IBL-only / joint shared structure beyond spiking (December 5)

User authorized CPU allocation 11683113 and selected VC neurons at E10.
The three encoders here are VB-pretrain88, IBL-pretrain391, and joint-pretrain537,
all 10.5M parameters. **VC-only is not an input to this analysis.** The matched
cohort is the preceding 39,376 positive-rate VC neurons from 57 animals/sessions.
Joint saw VC during pretraining; VB-only and IBL-only did not. Animal holdout
below applies to downstream fitting, not joint encoder pretraining.

`scripts/extract_vc_spike_statistics.py` reads source HDF5 spikes only over the
exact union of the embedding extraction windows. It merges contiguous windows
and never forms ISIs, CV2 pairs, or count autocorrelations across recording gaps.
Recomputed firing rates agree with stored rates for every source-retained unit.
Sixteen summaries are measured: rate; mean and median ISI; ISI CV; CV2; local
variation; fractions of ISIs below 10 ms and 2 ms; 1-second count Fano factor,
silence fraction and lag-one correlation; session population mean rate, temporal
standard deviation and neuron/population correlation; same-probe population
mean rate and correlation. Every population measure excludes the target neuron
and includes the other source-retained units, including zero-rate units. All
16 values are available for every neuron in the selected positive-rate cohort.

`scripts/analyze_vc_shared_beyond_spiking.py` fits regularized three-view SUMCOR
on outer-training animals. The retained leading prefix must achieve >=0.9
correlation for all three pairs, averaged over three inner animal folds.
The primary shared representation is the mean of the three normalized view
scores. The .8/.95 thresholds are recorded as rank sensitivity only.

Adjustment is performed **after finding the raw shared axes**. A nuisance ridge
predicts all three view-score vectors using transformed spike summaries,
five-knot cubic splines and all pairwise interactions. Nonnegative statistics
use log1p; correlations retain their sign. Median imputation, .5/99.5 percentile
clipping and feature scaling use outer-training neurons only. The fixed ridge
penalty is .001 times the training sample size. The mean of adjusted view scores
is the adjusted shared representation. Residual agreement between the three
views is explicitly checked; the shared axes are not reselected after adjustment.
Shared and adjusted scores are also mapped into original joint coordinates
using an outer-training ridge map, to quantify remaining shared variance in a
common embedding coordinate system rather than arbitrary canonical-score units.

Seven feature sets are compared: full VB-only, full IBL-only, full joint, raw
shared, adjusted shared, statistics alone, and statistics plus adjusted shared.
Region and verified Pvalb/SST/VIP probes use scaled, balanced logistic regression
C=1 and the same five outer animal folds. All transforms and heads exclude the
outer-test animals; biological labels never select shared axes or adjustment.
Paired animal bootstrap intervals condition on fitted models; cell-type draws
are stratified by genotype. Region bootstrap metrics average over classes with
true support in each resample. The combined-statistics comparison tests added
linear predictive utility, not statistical independence or causal uniqueness.

Independent ridge and extra-trees probes attempt to recover each statistic from
raw/adjusted shared features on held-out animals. Known animal/session identity
uses neuron splits within the 12 animals of outer fold zero, with the shared map
and nuisance model fitted exclusively on other animals. Animal and session are
one-to-one in this cohort, and dataset decoding is impossible with VC alone.
Retained statistical predictability must be reported; adjustment does not
establish complete removal of spiking information, and spike summaries may
themselves encode biological differences.

Runtime snapshot: `runs/vc-vb-ibl-joint-shared-stats-e10-20261205/runtime/`.
Work/results/verification records:
`artifacts/analysis_runs/vc-vb-ibl-joint-shared-stats-e10-20261205/`.
Figure export: `figures/vc-vb-ibl-joint-shared-stats-e10-20261205/`.

Completed artifact:
`a40d53f135fc8f99642d6bfa8de329fd7d188398f50ce3415a1797e373e912a7`.
Shared ranks are 33,34,33,32,33. Mean held-out pair correlations are about
.951–.963 before adjustment and .902–.925 afterwards (means across retained
axes, not a claim every adjusted axis exceeds .9). In joint coordinates,
38.54% of shared variance remains (95% animal-bootstrap CI 37.48–39.55%).

Macro F1 (region / cell type): shared 33.33 / 46.26%; adjusted shared
23.40 / 29.85%; statistics 13.69 / 36.65%; statistics + adjusted
27.42 / 41.68%. The combined representation improves region macro F1 over
statistics alone by 13.73 pp (95% paired CI 11.66–15.89 pp). The cell-type
increment is 5.03 pp, with CI -2.28–14.75 pp, so it is not clearly established.
Adjusted cell-type balanced accuracy is 31.34% (CI 18.38–45.25%), including
33.33% chance. There are 655 labeled neurons from 16 animals, and region
decoding covers 33,907 neurons in 26 Beryl regions. Known animal/session
balanced accuracy is 76.35% shared, 67.83% adjusted, and 99.89% statistics
alone (12 known identities, chance 8.33%). These identities can be recognized
from recording-level spike summaries; this is not unseen-animal identification.

All measured-statistic linear R2 values after adjustment are approximately zero
or negative (largest 0.0000093). Nonlinear extra-trees probes still recover
log1p firing rate at R2=.4698, CV2 at .2862, local variation at .2808 and silence
fraction at .3538. Thus the analysis supports loss of linearly accessible
spiking information, not independence from spike statistics. Region information
adds predictive utility over the tested statistics baseline; the biological
content cannot be labeled purely non-spiking or animal-invariant.

Analysis fitting took 189.1 seconds on six allocated CPUs (five workers), after
matched-window statistics extraction on four allocated CPUs (three workers).
Two synthetic tests validate gap handling, CV2/LV definitions, and subtraction
of a known nuisance while preserving independent signal. The independent
verifier checks all 192 artifact files, reloads all three original collections
to confirm the cached neuron/embedding alignment, reproduces all 70 biological
heads and 20 nuisance prediction arrays, rechecks train-only preprocessing and
animal separation, and recomputes metrics/paired intervals. Shared reconstruction
error is exactly zero. The allocation remains active for further work.

## Two-view VB/IBL shared structure and sequential rate removal (December 5)

The user narrowed the comparison to VB-only and IBL-only 10.5M encoders applied
to the same VC neurons at E10, explicitly correcting terminology:
**“non-unique” means shared/common information, not the remainder.** Joint and
VC-only are excluded. CPU allocation 11683113 was reused.

`scripts/analyze_vc_pair_shared_rate.py` fits regularized two-view CCA on each
outer-training cohort, selecting the leading prefix with >=.9 mean correlation
across three training-animal folds. Each view's paired canonical scores are
mapped back to its own original coordinates by training-only OLS. The shared
reconstruction and the remainder sum to the original embedding; independently
regressing both on their averaged scores is avoided. The shared (“non-unique”)
component, expressed separately in each encoder's original geometry, receives
PCA and sequential rate removal. Five outer animal folds cover all 39,376
positive-rate VC neurons from 57 animals. Both encoders were pretrained without VC.

Full-cloud linear CKA is .880303. Separate full-view ridge maps give held-out
R2 .8270 for IBL→VB and .8633 for VB→IBL; this full-view predictability is not
the definition of the selected shared component. Shared ranks are 42,41,40,42,41.
After removing that shared component, 25.08% of original VB variance remains
(95% animal-bootstrap CI 24.30–25.91%), and 19.71% of IBL variance remains
(19.04–20.42%). The remainder is not guaranteed to contain only unique information:
it also depends on the sharing threshold, estimation error and linearity.
Shared reconstruction variances are 75.20% and 80.60% of original variance;
shared and remainder need not be exactly orthogonal on held-out animals, so
their variances need not add to exactly 100% (cross-terms are saved).

PCA is unscaled and fitted only on training animals. Test-set variance captured
by these PCs is pooled across outer folds. Both shared clouds require 25 PCs
for 90% and 31 for 95%; 50% requires 6 VB PCs and 5 IBL PCs. Training participation
ratios average 14.90 and 14.25, respectively. This distinguishes selected shared
rank from the number of PCs needed to capture most of its variance.

Sequential removal fits OLS rate decoding in the current orthogonal complement,
removes its normalized coefficient direction, and refits. An initial orthogonal
PCA basis restricts fitting to the numerically supported shared subspace without
whitening or changing its Euclidean geometry. Each training fold stops once
its best remaining linear rate R2 is <=.01. Stopped folds remain unchanged in
the aggregate iteration-budget curve. Primary target is raw Hz; log1p Hz is a
sensitivity analysis. A random-direction line shows expected retained variance
for uniformly random directions in the same supported shared subspace.

For raw Hz, VB takes 10 directions and retains 71.39% of shared variance
(CI 70.84–71.90%), with held-out rate R2 falling .97099→.00949. IBL takes
10–11 directions and retains 69.61% (68.96–70.23%), with R2 .97263→.00792.
Log1p Hz takes 8–9 directions, retains 74.59/74.51%, and yields final held-out
R2 .00386/.00434. Thus most shared variance survives removing linear rate
readouts. Removed variance is not exclusively rate information; other signals
along those directions are also discarded, and nonlinear rate information
may remain. No other spike-statistic adjustment is applied in this analysis.

Artifact: `58fc1997f065c2771a98948575f68a5c03d8d3faf6b05194a5b7f0d2b71a85f6`.
Figure export: `figures/vc-pair-shared-rate-e10-20261205/`.
Runtime: `runs/vc-pair-shared-rate-e10-20261205/runtime/`.
Work and verification: `artifacts/analysis_runs/vc-pair-shared-rate-e10-20261205/`.
Numerical fitting took 21.9 seconds on six allocated CPUs (five workers).
Two synthetic tests cover recovery of a known rotated shared subspace and
single-direction removal of a known linear rate signal while retaining the
orthogonal structure. Independent verification checks all 67 artifact files,
original collection/cache alignment, animal separation, common/remainder
reconstruction, PCA eigensystems and test energies, and 206 sequential states.
Every saved rate prediction reconstructs exactly; direct projections reproduce
all retained-variance states and final bootstrap intervals. The allocation
remains active for subsequent work.
