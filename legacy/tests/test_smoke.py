from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from prune_motivation.channel_atlas import draw_per_sample_atlases
from prune_motivation.experiment1 import _build_masks, _select_visualization_samples
from prune_motivation.matching import cosine_similarity_matrix
from prune_motivation.merging import structurally_prune
from prune_motivation.model import AlexCifarNet, SUPPORTED_LAYERS, count_parameters
from prune_motivation.plotting import (
    plot_channel_atlas,
    plot_multi_layer_channel_atlas,
    plot_ordered_similarity,
)
from prune_motivation.rank_alignment import (
    compare_rankings,
    rank_channels_descending,
    write_reports,
)
from prune_motivation.scoring import estimate_importance
from prune_motivation.utils import RunMonitor, resolve_device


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



def test_gpu_device_policy_rejects_cpu_and_checks_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _index: None)

    assert str(resolve_device("cuda:1")) == "cuda:1"
    assert str(resolve_device("cuda:0")) == "cuda:0"
    with pytest.raises(ValueError):
        resolve_device("cpu")
    with pytest.raises(RuntimeError):
        resolve_device("cuda:2")


def test_gpu_device_policy_fails_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="要求使用 NVIDIA GPU"):
        resolve_device("cuda:1")


def test_run_monitor_persists_status_and_log(tmp_path):
    monitor = RunMonitor(str(tmp_path), "unit-test")
    monitor.start(device="cuda:1")
    monitor.update(stage="training", epoch=3)
    monitor.log("checkpoint saved")
    monitor.complete(result_dir="outputs")

    import json
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    log = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert status["status"] == "completed"
    assert status["device"] == "cuda:1"
    assert "checkpoint saved" in log


def test_rank_channels_descending_with_ties():
    scores = np.array([0.2, 0.9, 0.9, 0.1])
    order, ranks, sorted_scores = rank_channels_descending(scores)
    assert order.tolist() == [1, 2, 0, 3]
    assert ranks.tolist() == [2, 0, 1, 3]
    assert sorted_scores.tolist() == [0.9, 0.9, 0.2, 0.1]


def test_compare_rankings_and_report_files(tmp_path):
    rng = np.random.default_rng(123)
    n = 12
    # 两个模型的评分顺序相同，但通道编号被独立置换；同排名通道共享特征向量。
    shared = rng.normal(size=(n, 8))
    perm_a = rng.permutation(n)
    perm_b = rng.permutation(n)
    vectors_a = np.empty_like(shared)
    vectors_b = np.empty_like(shared)
    vectors_a[perm_a] = shared
    vectors_b[perm_b] = shared
    scores_a = np.empty(n)
    scores_b = np.empty(n)
    scores_a[perm_a] = np.linspace(0.1, 1.0, n)[::-1]
    scores_b[perm_b] = np.linspace(0.1, 1.0, n)[::-1]
    similarity = cosine_similarity_matrix(vectors_a, vectors_b)

    comparison = compare_rankings(similarity, scores_a, scores_b)
    assert comparison["order_a"].tolist() == perm_a.tolist()
    assert comparison["order_b"].tolist() == perm_b.tolist()
    assert np.allclose(comparison["sorted_cosines"], 1.0, atol=1e-10)
    assert comparison["sorted"]["mean_cosine"] > comparison["unsorted"]["mean_cosine"]

    record = {"seed_a": 11, "seed_b": 22, "layer": "conv1",
              "method": "taylor", "comparison": comparison}
    paths = write_reports(str(tmp_path), [record], ["测试上下文"])
    report = open(paths["report"], encoding="utf-8").read()
    assert "未排序" in report and "按剪枝评分独立排序" in report
    assert (tmp_path / "details" / "11_vs_22_conv1_taylor.txt").is_file()
    assert (tmp_path / "rank_similarity_summary.csv").is_file()


def test_channel_atlas_and_ordered_similarity_plots(tmp_path):
    scores = np.linspace(0.0, 1.0, 8)
    order, _, _ = rank_channels_descending(scores)
    features = np.arange(8 * 4 * 4, dtype=float).reshape(8, 4, 4)
    atlas_path = tmp_path / "atlas.png"
    plot_channel_atlas(features, order, scores, str(atlas_path), "test atlas")
    assert atlas_path.is_file() and atlas_path.stat().st_size > 0

    similarity = np.eye(8)
    sim_path = tmp_path / "similarity.png"
    plot_ordered_similarity(
        similarity, order, scores, order, scores, str(sim_path),
        "test similarity", "B", "A",
    )
    assert sim_path.is_file() and sim_path.stat().st_size > 0


def test_build_masks_orders_and_keep_mask():
    scores = {"conv1": np.array([0.1, 0.9, 0.5, 0.7])}
    masks = _build_masks({"taylor": scores}, keep_ratio=0.5)["taylor"]
    assert masks["conv1_order"].tolist() == [1, 3, 2, 0]
    assert masks["conv1_ranks"].tolist() == [3, 0, 2, 1]
    assert masks["conv1_keep_mask"].tolist() == [False, True, False, True]
    assert np.allclose(masks["conv1_scores"], scores["conv1"])


def test_select_visualization_samples_by_class():
    class DummyDataset:
        targets = [0, 1, 0, 1, 2, 3, 2, 3] * 10

        def __len__(self):
            return len(self.targets)

    bundle = {
        "score_dataset": DummyDataset(),
        "match_indices": list(range(len(DummyDataset.targets))),
    }
    indices, classes = _select_visualization_samples(
        bundle, {"split_seed": 7},
        {"classes": [0, 2], "samples_per_class": 2, "class_sample_seed": 7},
    )
    assert len(indices) == 4 and len(set(indices)) == 4
    assert classes == [0, 0, 2, 2]
    assert all(DummyDataset.targets[i] == c for i, c in zip(indices, classes))


def test_multi_layer_channel_atlas_plot(tmp_path):
    scores = np.linspace(0.0, 1.0, 8)
    order, _, _ = rank_channels_descending(scores)
    specs = [
        {"layer": "conv1", "features": np.arange(8 * 4 * 4).reshape(8, 4, 4),
         "order": order, "scores": scores, "channels_per_row": 4},
        {"layer": "fc1", "features": np.arange(8 * 2).reshape(8, 2),
         "order": order, "scores": scores, "channels_per_row": 4},
    ]
    path = tmp_path / "seed_11_taylor.png"
    plot_multi_layer_channel_atlas(specs, str(path), "seed 11 | taylor")
    assert path.is_file() and path.stat().st_size > 0


def test_per_sample_atlas_redraw(tmp_path):
    model = AlexCifarNet().eval()
    exp_dir = tmp_path / "experiment1"
    (exp_dir / "models").mkdir(parents=True)
    (exp_dir / "masks").mkdir(parents=True)
    (exp_dir / "visualization" / "samples").mkdir(parents=True)
    scores = np.linspace(0.0, 1.0, 64)
    order, ranks, _ = rank_channels_descending(scores)
    for method in ("taylor", "hrank", "group_fisher"):
        torch.save({
            "model_state": model.state_dict(),
            "seed": 11, "scoring_method": method,
            "model_config": {"name": "alexcifarnet", "num_classes": 10},
        }, str(exp_dir / "models" / f"seed_11_{method}.pt"))
        np.savez_compressed(
            str(exp_dir / "masks" / f"seed_11_{method}.npz"),
            conv1_order=order, conv1_ranks=ranks, conv1_scores=scores,
        )
    torch.save({
        "indices": torch.tensor([10, 20], dtype=torch.int64),
        "classes": torch.tensor([0, 1], dtype=torch.int64),
        "images_uint8": torch.zeros((2, 32, 32, 3), dtype=torch.uint8),
        "tensors": torch.randn(2, 3, 32, 32),
    }, str(exp_dir / "visualization" / "samples" / "samples.pt"))

    paths = draw_per_sample_atlases(
        exp_dir=str(exp_dir),
        config={"visualization": {"channels_per_row": 8}, "device": "cpu"},
        layers=["conv1"], dpi=60, device="cpu", workers=1,
    )
    assert len(paths) == 6  # 2 个样本 × 3 种评分算法
    assert all(Path(p).is_file() for p in paths)


def test_l1_l2_weight_norm_scoring():
    model = AlexCifarNet().eval()
    with torch.no_grad():
        model.features[0].weight.copy_(torch.ones(64, 3, 5, 5))
        model.features[0].bias.fill_(999.0)  # 偏置不参与范数评分
    scores_l1 = estimate_importance(model, None, "l1", torch.device("cpu"))
    scores_l2 = estimate_importance(model, None, "l2", torch.device("cpu"))
    assert set(scores_l1) == set(SUPPORTED_LAYERS)
    assert np.allclose(scores_l1["conv1"], 75.0)
    assert np.allclose(scores_l2["conv1"], np.sqrt(75.0))
    assert np.array_equal(
        scores_l1["conv1"], scores_l1["conv1"][np.argsort(-scores_l1["conv1"])]
    )


def test_taylor_weight_matches_source_formula():
    torch.manual_seed(5)
    model = AlexCifarNet().eval()
    x = torch.randn(1, 3, 32, 32)
    y = torch.tensor([3])
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    expected = (
        model.features[0].weight.detach() * model.features[0].weight.grad.detach()
    ).pow(2).flatten(start_dim=1).sum(dim=1).numpy()
    scores = estimate_importance(model, [(x, y)], "taylor",
                                 torch.device("cpu"), max_samples=1)
    assert np.allclose(scores["conv1"], expected, rtol=1e-5, atol=1e-8)


def test_group_fisher_matches_sum_squared_gate_gradient():
    torch.manual_seed(6)
    model = AlexCifarNet().eval()
    x = torch.randn(1, 3, 32, 32)
    y = torch.tensor([4])
    captured = {}
    handle = model.features[1].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("conv1", out)
    )
    try:
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        act = captured["conv1"]
        grad, = torch.autograd.grad(loss, act)
        expected = (act.detach() * grad.detach()).flatten(start_dim=2).sum(dim=2).pow(2).sum(dim=0).numpy()
    finally:
        handle.remove()
    scores = estimate_importance(model, [(x, y)], "group_fisher",
                                 torch.device("cpu"), max_samples=1)
    assert np.allclose(scores["conv1"], expected, rtol=1e-5, atol=1e-8)
