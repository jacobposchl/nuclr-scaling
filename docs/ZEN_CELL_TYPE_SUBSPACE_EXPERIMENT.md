# Future experiment Cell type subspaces in ZEN

Status: planned. Recorded 2026-12-02.

Can we identify the embedding subspace that decodes cell type, follow how ZEN
transforms that information, and determine whether it is used to predict
particular behaviors?

The motivation is the 42M-wide epoch analysis: an early cell-type readout can be
partly recovered from later embeddings, with especially strong recovery for VB.
The next question is whether these directions matter for behavioral decoding.

## Starting point

Choose a trained ZEN decoder and fit the cell-type probe on the exact NuCLR
checkpoint that supplies its embeddings. Validate the probe on held-out animals.
Use continuous class-contrast scores and their linear span. The current binary
VB task gives one readout direction; the three-class VC task gives two. These
directions need not contain all cell-type information in the embedding.

Current ZEN experiments use IBL, while the available cell-type labels are in
VB and VC. A transferred direction should initially be described as associated
with cell type in Allen data. Confirming its biological meaning in IBL requires
independent evidence; region and firing rate are relevant transfer controls.

## First experiment

Hold the trained decoder and spike inputs fixed. Progressively attenuate the
cell-type projection of each neuron embedding:

`z_modified = z - alpha * U @ U.T @ (z - mean)`

Here U is an orthonormal basis for the selected readout span, mean is fitted on
training data, and alpha ranges from zero to one. Compare behavioral predictions
and held-out performance with the unmodified input.

Use random subspaces matched for dimension and perturbation size, region and
firing-rate controls, and small perturbations or matched swaps to assess whether
effects arise from unusual inputs. Evaluate reward, wheel speed, and whisker
motion separately using their existing task metrics. Aggregate by recording and
estimate uncertainty by animal. Select intervention settings on validation data.

## Trace the effect through ZEN

If the input intervention has a reproducible effect, inspect the embedding MLP,
neuron-by-time tokens, transformer layers, and behavior-query representations.
Measure recovery of the original cell-type scores from neuron-token activations
and trace activation changes induced by the intervention. ZEN is nonlinear, so
the transformed direction may depend on the neuron and surrounding activity.

Behavior-query tokens no longer correspond to individual neurons. At that stage,
trace the effect on the behavioral representation rather than assigning a cell
type to each query. Restore selected clean activations in an intervened run to
test where the behavioral effect passes through the network.

## Interpretation

A useful result would identify a cell-type-associated contrast whose disruption
selectively changes a behavioral prediction, together with the layers, regions,
or behavioral periods involved. This establishes dependence within ZEN, rather
than a causal role for that cell type in the animal's behavior.

A null intervention result does not establish that ZEN ignores cell type:
redundant information can remain in other embedding directions or in the spikes.
Probe decodability alone also does not establish use by the behavioral decoder.

If the identified directions contribute to behavioral prediction, test whether
preserving them during NuCLR pretraining improves downstream behavior decoding
as well as cell-type decoding with a fresh probe.

## Related project records

- [ZEN architecture and evaluation](ZEN_DECODING.md)
- [42M-wide epoch subspace analysis](../results/wide42m_epoch_subspaces/index.json)
- [Cell-type readout transport and class geometry](../results/wide42m_cell_geometry/index.json)
- [Concept activation vectors](https://proceedings.mlr.press/v80/kim18d.html)
- [Activation patching methods and controls](https://arxiv.org/abs/2309.16042)
