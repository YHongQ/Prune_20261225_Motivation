# Prune_20261225_Motivation

CIFAR-10 + AlexCifarNet experiments for:

1. **Cross-model importance consistency** — whether independently trained models assign similar importance to functionally matched channels/neurons.
2. **Redundancy-aware structured pruning** — whether merging low-importance branches into similar surviving branches preserves accuracy better than directly removing them.

This is a small, standalone research codebase. It reuses the AlexCifarNet architecture and CIFAR-10 preprocessing from the original Permutation-DFL project, without copying the DFL simulator, communication stack, or unrelated experiments.

## 1. Environment

Recommended: Python 3.10/3.11, PyTorch 2.x, and a CUDA-capable GPU for full runs.

    git clone https://github.com/YHongQ/Prune_20261225_Motivation.git
    cd Prune_20261225_Motivation
    python -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

On Windows, activate the environment with:

    .venv\Scripts\activate

CIFAR-10 is downloaded by torchvision into the configured data root on first run. The dataset and generated results are ignored by Git.

## 2. Independent entry points

Experiment 1 and Experiment 2 have separate entry points and YAML files. Either experiment can be started without running the other first. If the required checkpoint is missing, the runner trains it automatically when train_if_missing is true.

### Experiment 1 — cross-model importance consistency

    python scripts/run_experiment1.py --config configs/experiment1.yaml

Default training uses five independent seeds: 11, 22, 33, 44, and 55. Each model is trained independently from a different initialization. Model checkpoints are saved to outputs/checkpoints and reused by Experiment 2 when seed 11 is selected there.

The experiment:

- Estimates Taylor, HRank, and channel-gate Group Fisher importance on balanced held-out calibration examples.
- Uses a separate balanced matching subset to extract post-LRN/post-pooling conv activations and hidden FC activations.
- Matches channels/neurons between each pair of models with cosine similarity and the Hungarian algorithm.
- Compares matched importance rankings with Spearman correlation, Top-k overlap, Bottom-k overlap, and matched activation cosine similarity.
- Compares high-, middle-, and low-importance matched channels and includes a random-permutation matching control.
- Repeats the score analysis across configurable calibration sample counts.

HRank is only reported for Conv1 and Conv2. It is not defined as a spatial feature-map rank score for FC layers.

### Experiment 2 — direct pruning versus merging

    python scripts/run_experiment2.py --config configs/experiment2.yaml

The default experiment loads or trains seed 11, scores Conv2, FC1, and FC2, and evaluates pruning ratios 10%, 20%, 30%, and 40%. The default target-layer list intentionally excludes Conv1; Conv1 can be included in the YAML when needed.

Four strategies are compared:

- direct_prune — physically removes the lowest-scoring output channels/neurons.
- parameter_weighted — finds the most activation-similar survivor, importance-weights the producer filter/neuron parameters, and accumulates its consumer weights.
- activation_reconstruction — fits a ridge-regression reconstruction of each removed activation from the top-k most similar surviving activations, transfers the corresponding consumer weights, and physically removes the donor branch.
- random_merge — uses a randomly selected survivor basis with the same reconstruction procedure as a control.

The experiment records test accuracy before optional fine-tuning and after fine-tuning, loss, parameter count, approximate MACs, per-class accuracy, and reconstruction R-squared. Feature-map comparisons are generated for convolutional layers.

### Quick pipeline checks

The quick YAML files are intended to exercise the entire entry point with short training and small calibration pools (they still download the official CIFAR-10 data on first run).

    python scripts/run_experiment1.py --config configs/quick_experiment1.yaml
    python scripts/run_experiment2.py --config configs/quick_experiment2.yaml

### Optional: train checkpoints explicitly

    python scripts/train_models.py --config configs/experiment1.yaml
    python scripts/train_models.py --config configs/experiment1.yaml --seeds 11,22,33

Both experiment runners can also train missing checkpoints automatically. Explicit pretraining is useful when you want to inspect or share checkpoints before running the analysis.

## 3. Configuration

The two YAML files are independent and can be copied to create additional experiment variants.

### Common data settings

- root — CIFAR-10 download/cache path.
- train_samples — training examples used to fit each model.
- score_samples — disjoint calibration pool used to estimate importance.
- match_samples — disjoint pool used for cross-model matching or activation reconstruction.
- batch_size, score_batch_size, match_batch_size, test_batch_size — independent batch sizes.
- split_seed — controls the class-stratified train/score/match split.

The default split is 45,000 training examples, 2,500 score-calibration examples, and 2,500 matching/reconstruction examples. Each pool is class-balanced. The official CIFAR-10 test set is only used for final evaluation.

### Training settings

- seeds — independent random seeds used by Experiment 1.
- epochs — training epochs.
- lr, momentum, weight_decay, nesterov — SGD hyperparameters.
- device — auto, cpu, cuda, or a specific CUDA device such as cuda:0.
- experiment1.force_retrain / experiment2.force_retrain — retrain the corresponding seed checkpoints even when they already exist. Otherwise, existing checkpoints are reused.

### Experiment 1 settings

- scoring.methods — taylor, hrank, group_fisher.
- scoring.sample_sizes — nested calibration subset sizes for sample-size sensitivity.
- scoring.main_sample_count — sample count used for the main scatter plots.
- experiment1.match_max_samples — matching subset size.
- experiment1.spatial_pool — adaptive spatial pooling size before channel matching.
- experiment1.top_fraction — fraction of channels used for Top-k/Bottom-k overlap.

### Experiment 2 settings

- experiment2.model_seeds — checkpoint seeds to evaluate.
- experiment2.scoring_methods — importance estimators.
- experiment2.target_layers — conv1, conv2, fc1, fc2.
- experiment2.prune_ratios — fraction of output channels/neurons physically removed.
- experiment2.strategies — subset of the four strategies above.
- experiment2.score_samples — number of images used for scoring.
- experiment2.merge_samples — number of images used for activation reconstruction.
- experiment2.merge_top_k — number of surviving channels/neurons in the reconstruction basis.
- experiment2.ridge — Ridge regularization coefficient.
- experiment2.finetune_epochs — zero disables fine-tuning; positive values enable it.
- experiment2.save_pruned_models — optionally save every pruned model checkpoint.
- experiment2.max_visualizations — limit on the number of feature-map figures.

For a quick smoke run, reduce the training epochs, train_samples, calibration sample counts, model seeds, target layers, and pruning ratios in a copied YAML file. Keep the train/score/match split sizes within the 50,000 CIFAR-10 training examples.

## 4. Output layout

Results are written under outputs/experiment1 and outputs/experiment2.

Experiment 1:

    outputs/
      checkpoints/
      experiment1/
        baseline_metrics.csv
        pair_metrics.csv
        aggregate_metrics.csv
        scores/
        matching/
        plots/

Each matching pair/layer contains an activation-similarity heatmap. Importance scatter plots use the Hungarian-matched channel mapping. Sample-size stability plots show how matched importance Spearman correlation changes with the number of calibration examples.

Experiment 2:

    outputs/
      experiment2/
        baseline_seed_*.json
        pruning_results.csv
        metadata/
        plots/
        visualizations/
        pruned_models/   # only when save_pruned_models=true

The CSV is the main result table. Metadata JSON files contain removed indices, surviving indices, donor-to-recipient mappings, reconstruction coefficients, and fit diagnostics.

## 5. Implementation definitions and interpretation notes

### Taylor gate importance

A multiplicative gate m_c is conceptually applied to the post-ReLU channel/neuron activation a_c. For one example:

    dL/dm_c = sum_spatial(a_c * dL/da_c)

This implementation uses the mean absolute gate derivative as the Taylor score. The sum is over spatial positions for convolutional maps; for FC layers each neuron is scored independently.

### Group Fisher gate importance

This implementation uses the empirical channel-gate Fisher estimate:

    I_c = mean_n[(dL_n/dm_c)^2]

For the sequential AlexCifarNet used here, the group is one output filter/neuron. This is a channel-gate specialization suitable for this experiment; it is not a full reimplementation of every graph-group construction and resource-normalization detail in the original Group Fisher paper.

### HRank

For each convolutional output channel, the matrix rank of its H x W feature map is computed per image and averaged over the calibration subset. FC layers are intentionally omitted because the spatial feature-map rank definition does not directly apply to a vector neuron.

### Cross-model matching

Activation matching uses the same held-out images for each model, and channel vectors are formed by concatenating sample and pooled spatial observations. The cosine-similarity matrix is matched one-to-one by the Hungarian algorithm. The matching subset is separate from the importance-scoring subset to reduce selection leakage.

The Hungarian solution is an assignment that maximizes total pair similarity. It does not mean every channel has a unique semantic concept, so report the full similarity matrix and similarity distributions rather than only the assignment accuracy.

### Structured pruning and merging

The output dimensions of the producer layer and the matching input dimensions of its consumer are sliced together:

- Conv1 output → Conv2 input channels.
- Conv2 output → FC1 flattened spatial input blocks.
- FC1 output → FC2 input neurons.
- FC2 output → FC3 input neurons.

AlexCifarNet uses Local Response Normalization (LRN) after both convolutional stages. LRN normalizes across neighboring channels, so physically removing convolutional channels changes the normalization context of surviving channels. This is a real architectural side effect and can affect the measured accuracy independently of the merge rule. It is documented rather than hidden. For cleaner initial comparisons, the default Experiment 2 targets Conv2, FC1, and FC2; add Conv1 as a separate ablation.

The reconstruction coefficients are fitted on held-out matching examples. For a removed branch j and surviving basis channels R:

    h_j ~= sum_r alpha[j,r] * h_r

The downstream consumer weights are updated as:

    W_consumer[:, r] += alpha[j,r] * W_consumer[:, j]

The donor input dimension is then removed. This is a local linear approximation; it is not guaranteed to preserve the network function exactly, especially when pruning changes LRN behavior.

The parameter_weighted baseline uses importance-weighted averaging of producer parameters and sums the donor consumer contribution into the most similar surviving branch. It is a direct experimental baseline for the proposed parameter-averaging idea, not an exact function-preserving identity.

MACs are analytical estimates for this fixed AlexCifarNet topology. They exclude non-convolutional operations such as LRN, pooling, and activation functions; treat them as a consistent comparison proxy rather than a hardware latency measurement.

## 6. Tests

Run the CPU smoke tests:

    pytest -q

The smoke tests cover original forward shape, structural pruning dimension consistency for all supported layers, both merge operations, Taylor/Group Fisher vector dimensions, and convolution-only HRank outputs. GitHub Actions runs this suite on pushes and pull requests.

## 7. References

- Molchanov et al., Importance Estimation for Neural Network Pruning, CVPR 2019.
  https://openaccess.thecvf.com/content_CVPR_2019/papers/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.pdf
- Lin et al., HRank: Filter Pruning Using High-Rank Feature Map, CVPR 2020.
  https://openaccess.thecvf.com/content_CVPR_2020/papers/Lin_HRank_Filter_Pruning_Using_High-Rank_Feature_Map_CVPR_2020_paper.pdf
- Liu et al., Group Fisher Pruning for Practical Network Compression, ICML 2021.
  https://proceedings.mlr.press/v139/liu21ab.html
