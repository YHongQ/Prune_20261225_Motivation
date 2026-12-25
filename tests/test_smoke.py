import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from prune_motivation.merging import structurally_prune
from prune_motivation.model import AlexCifarNet, SUPPORTED_LAYERS, count_parameters
from prune_motivation.scoring import estimate_importance


def test_original_model_forward():
    model = AlexCifarNet().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 32, 32))
    assert tuple(logits.shape) == (2, 10)


def test_structural_pruning_all_supported_layers():
    model = AlexCifarNet().eval()
    channels_by_layer = {"conv1": 64, "conv2": 64, "fc1": 384, "fc2": 192}
    x = torch.randn(2, 3, 32, 32)
    original_parameters = count_parameters(model)
    for layer in SUPPORTED_LAYERS:
        count = channels_by_layer[layer]
        scores = np.linspace(0.0, 1.0, count)
        features = np.random.default_rng(7).normal(size=(count, 128))
        pruned, metadata = structurally_prune(
            model, layer, scores, 0.10, "direct_prune", features
        )
        with torch.no_grad():
            logits = pruned(x)
        assert tuple(logits.shape) == (2, 10)
        assert len(metadata["removed_indices"]) >= 1
        assert count_parameters(pruned) < original_parameters


def test_activation_reconstruction_merge():
    model = AlexCifarNet().eval()
    scores = np.linspace(0.0, 1.0, 192)
    features = np.random.default_rng(19).normal(size=(192, 96))
    pruned, metadata = structurally_prune(
        model, "fc2", scores, 0.10, "activation_reconstruction",
        features, top_k=3, ridge=1e-3, seed=3,
    )
    with torch.no_grad():
        logits = pruned(torch.randn(2, 3, 32, 32))
    assert tuple(logits.shape) == (2, 10)
    assert len(metadata["merge_plan"]) == len(metadata["removed_indices"])
    assert np.isfinite(metadata["mean_reconstruction_r2"])


def test_parameter_weighted_merge():
    model = AlexCifarNet().eval()
    scores = np.linspace(0.0, 1.0, 384)
    features = np.random.default_rng(21).normal(size=(384, 80))
    pruned, metadata = structurally_prune(
        model, "fc1", scores, 0.10, "parameter_weighted",
        features, seed=5,
    )
    with torch.no_grad():
        logits = pruned(torch.randn(2, 3, 32, 32))
    assert tuple(logits.shape) == (2, 10)
    assert metadata["strategy"] == "parameter_weighted"


def test_gate_scores_have_expected_dimensions():
    images = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([1, 7])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    model = AlexCifarNet()
    taylor = estimate_importance(model, loader, "taylor", torch.device("cpu"), 2)
    fisher = estimate_importance(model, loader, "group_fisher", torch.device("cpu"), 2)
    assert taylor["conv1"].shape == (64,)
    assert taylor["conv2"].shape == (64,)
    assert taylor["fc1"].shape == (384,)
    assert taylor["fc2"].shape == (192,)
    assert fisher["fc1"].shape == (384,)


def test_hrank_conv_only():
    images = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([0, 3])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    model = AlexCifarNet()
    result = estimate_importance(model, loader, "hrank", torch.device("cpu"), 2)
    assert result["conv1"].shape == (64,)
    assert result["conv2"].shape == (64,)
    assert "fc1" not in result
