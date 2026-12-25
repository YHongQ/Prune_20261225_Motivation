# Experiment Plan

## Research questions

### RQ1 — Cross-model importance consistency

Given independently initialized and independently trained AlexCifarNet models on the same CIFAR-10 training split, do highly ranked filters/neurons have stronger functional correspondence than low-ranked filters/neurons?

Hypotheses:

- H1: after activation-based one-to-one matching, importance rankings are positively correlated across model pairs.
- H2: high-importance matched branches have greater activation similarity than low-importance matched branches.
- H3: these patterns are detectable across more than one importance estimator and become more stable with additional scoring examples.

### RQ2 — Intra-model redundancy and mergeability

Can a low-importance output branch be removed with less accuracy loss by transferring its downstream contribution to similar surviving branches?

Hypotheses:

- H4: some low-importance branches are well reconstructed by a small number of surviving branches.
- H5: activation-reconstruction merging retains more accuracy than direct pruning at the same structured pruning ratio.
- H6: reconstruction R-squared is positively associated with retained test accuracy, although the relationship may depend on the layer and scoring method.

## Shared model and data

The model is AlexCifarNet, with 64/64 convolutional output channels and hidden FC widths 384/192. CIFAR-10 images are 32 x 32 RGB. CIFAR-10 training preprocessing follows the original project: random horizontal flip, random crop with padding 4, tensor conversion, and channel normalization by the standard CIFAR-10 mean and standard deviation. Evaluation data uses deterministic tensor conversion and normalization.

The default class-stratified split reserves 45,000 training images, 2,500 scoring images, and 2,500 matching/reconstruction images. The official 10,000-image test set is used only for final evaluation. The score pool and matching pool are disjoint to reduce leakage between importance estimation and correspondence analysis.

## Experiment 1 — Cross-model consistency

1. Train one model per configured seed, independently, using the same architecture, training subset, and hyperparameters.
2. Estimate Taylor, HRank, and Group Fisher gate importance on nested balanced subsets (default sizes 10, 50, 100, 250, 500).
3. Extract activations on the separate matching subset. Conv maps are pooled to a configurable small spatial grid before vectorization; FC activations are compared across examples.
4. For each model pair and layer, calculate the channel-by-channel cosine-similarity matrix and use the Hungarian algorithm to obtain a one-to-one maximum-similarity assignment.
5. Under that assignment, calculate matched importance Spearman correlation, Top-k overlap, Bottom-k overlap, mean activation cosine, and similarity averages for high-, middle-, and low-importance matched pairs.
6. Compare with a random-permutation mapping control and aggregate across all model pairs.

Primary outputs: pair_metrics.csv, aggregate_metrics.csv, per-pair similarity heatmaps, matched score scatter plots, and sample-size stability curves.

## Experiment 2 — Pruning versus merging

1. Load the configured checkpoint or train it independently if it is missing.
2. Estimate channel/neuron importance on the score pool.
3. Extract activation vectors from the disjoint matching pool.
4. For each configured layer, scoring estimator, and pruning ratio, remove the lowest-scoring output branches.
5. Compare direct structural pruning with importance-weighted parameter merging, activation-reconstruction merging, and a random-merge control.
6. Evaluate immediately after pruning and optionally after equal-duration fine-tuning.
7. Record test accuracy/loss, per-class accuracy, parameter count, approximate MACs, and reconstruction quality.
8. Visualize removed convolutional feature maps, recipient maps before merging, and recipient maps after merging.

The target dimensions are changed structurally. The corresponding consumer dimensions are sliced and updated: Conv1 to Conv2 inputs, Conv2 to FC1 flattened channel blocks, FC1 to FC2 inputs, and FC2 to FC3 inputs.

## Interpretation and controls

- HRank is convolution-only; vector FC activations do not have the same spatial matrix-rank interpretation.
- Taylor and Group Fisher are estimated with explicit per-channel/per-neuron multiplicative gates.
- The implementation's Group Fisher estimator is a per-branch gate Fisher specialization for this sequential architecture; it does not reproduce every graph-group selection detail of the paper.
- The one-to-one Hungarian assignment is a functional matching aid, not proof of semantic identity.
- LRN couples neighboring convolution channels. Structural removal changes the normalization context; Conv1/Conv2 pruning results should therefore be interpreted with this caveat.
- Parameter averaging is a heuristic baseline. Activation reconstruction uses a local ridge-regression approximation and consumer-weight transfer, but does not guarantee exact functional equivalence.
- MACs are a topology-specific analytical estimate, not measured device latency.
