"""三阶段重构核心逻辑单元测试（不依赖 GPU 与完整数据）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch

from prune_motivation.config import load_config, run_dirs, score_methods, validate_config
from prune_motivation.data import stratified_split
from prune_motivation.metrics import (
    alpha_grid, barrier_value, build_pair_record, condition_variant,
    seed_pairs, summarize_condition,
)
from prune_motivation.model import AlexCifarNet
from prune_motivation.pruning import (
    build_masks, build_pruned_state, channel_keep_mask,
    extract_probe_vectors, mask_overlap_stats, union_interpolate_state_dicts,
)
from prune_motivation.registry import build_model, build_topology, infer_topology
from prune_motivation.scoring import estimate_importance
from prune_motivation.reporting import build_excel_report
from prune_motivation.utils import StageLock, StageLockSet

CONFIG = "configs/cifar10_alexcifarnet.yaml"


@pytest.fixture(scope="module")
def topology():
    return infer_topology(AlexCifarNet(num_classes=10), "alexcifarnet")


def test_config_inheritance_and_dirs():
    config = load_config(CONFIG)
    validate_config(config)
    dirs = run_dirs(config)
    assert dirs["train"].parent == dirs["prune"].parent == dirs["barrier"].parent
    assert dirs["root"].name == "alexcifarnet"
    assert dirs["root"].parent.name == "cifar10"
    assert dirs["train"].name == "train"
    assert dirs["prune"].name == "prune_taylor"
    assert dirs["barrier"].name == "barrier_taylor"
    hrank = dict(config, pruning=dict(config["pruning"], score_method="hrank"))
    hrank_dirs = run_dirs(hrank)
    assert hrank_dirs["train"] == dirs["train"]
    assert hrank_dirs["prune"].name == "prune_hrank"
    assert hrank_dirs["barrier"].name == "barrier_hrank"
    assert 0.0 in config["pruning"]["prune_ratios"]


def test_stratified_split_imbalanced_classes():
    # SVHN 实际每类样本数（最少类仅 4659），均匀配额无法支持 72000 训练样本
    counts = [4948, 13861, 10585, 8497, 7458, 6882, 5727, 5595, 5045, 4659]
    labels = np.repeat(np.arange(10), counts).tolist()
    split = stratified_split(labels, 72000, 500, 500, seed=20261225)
    assert {key: len(value) for key, value in split.items()} == {
        "train": 72000, "score": 500, "match": 500,
    }
    all_indices = split["train"] + split["score"] + split["match"]
    assert len(set(all_indices)) == len(all_indices)
    y = np.asarray(labels)
    for key, indices in split.items():
        assert set(np.unique(y[indices])) == set(range(10))
    for cls, capacity in enumerate(counts):
        assert sum(int(np.count_nonzero(y[indices] == cls))
                   for indices in split.values()) <= capacity
    with pytest.raises(ValueError, match="超过可用训练样本数"):
        stratified_split(labels, 73000, 500, 500, seed=20261225)


def test_alpha_grid_and_barrier():
    grid = alpha_grid(15)
    assert len(grid) == 17
    assert grid[0] == 0.0 and grid[-1] == 1.0
    assert all(0.0 < a < 1.0 for a in grid[1:-1])
    assert all(a < b for a, b in zip(grid, grid[1:]))
    assert barrier_value(0.5, 0.5, 0.8, 0.8) == pytest.approx(0.375)
    assert barrier_value(0.9, 0.5, 0.8, 0.8) == 0.0


def test_channel_keep_mask():
    scores = np.array([1.0, 5.0, 3.0, 2.0, 4.0])
    keep, order = channel_keep_mask(scores, 0.4)
    assert order.tolist() == [1, 4, 2, 3, 0]
    assert keep.tolist() == [False, True, True, False, True]
    assert channel_keep_mask(scores, 0.0)[0].all()


def test_topology_probe_modules_are_leaf_modules(topology):
    assert [spec.probe_module for spec in topology.layers] == [
        "features.3", "features.7", "classifier.1", "classifier.3",
    ]
    model = AlexCifarNet(num_classes=10).eval()
    vectors = extract_probe_vectors(model, torch.randn(2, 3, 32, 32),
                                    topology, torch.device("cpu"), batch_size=2)
    for spec in topology.layers:
        assert vectors[spec.name].shape[0] == spec.channels


def test_pruned_state_shapes_and_zeros(topology):
    model = AlexCifarNet(num_classes=10)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    scores = {name: np.arange(1, spec.channels + 1, dtype=np.float64)
              for name, spec in zip(topology.layer_names, topology.layers)}
    keep = build_masks(scores, [0.5], topology)[0.5]
    discarded, _ = build_pruned_state(state, scores, keep, topology, merge=False)
    assert set(discarded) == set(state)
    for key, value in state.items():
        assert discarded[key].shape == value.shape
    c1 = keep["conv1"]
    assert torch.count_nonzero(discarded["features.0.weight"][~torch.as_tensor(c1)]) == 0
    # conv2 消费层输入中 conv1 被剪通道的展平输入块也必须全为 0
    consumer = discarded["features.4.weight"].reshape(64, 64, -1)
    assert torch.count_nonzero(consumer[:, ~torch.as_tensor(c1), :]) == 0

    vectors = {name: np.ones((spec.channels, 8), dtype=np.float64)
               for name, spec in zip(topology.layer_names, topology.layers)}
    merged, info = build_pruned_state(state, scores, keep, topology,
                                      vectors=vectors, merge=True)
    assert info["merge_plan"]["conv1"]
    assert merged["features.0.weight"].shape == state["features.0.weight"].shape
    # 所有被剪通道在合并后同样置零，保持原形状以便跨模型插值
    assert torch.count_nonzero(merged["features.0.weight"][~torch.as_tensor(c1)]) == 0


def test_union_interpolate_and_double_zero(topology):
    names = topology.layer_names
    keep_a = {name: np.ones(spec.channels, dtype=bool)
              for name, spec in zip(names, topology.layers)}
    keep_b = {name: np.array([i % 2 == 0 for i in range(spec.channels)])
              for name, spec in zip(names, topology.layers)}
    keep_a["conv1"][0] = False
    keep_b["conv1"][1] = False
    keep_b["conv1"][0] = False      # 槽位 0 二者皆无；槽位 1 仅 A 有；槽位 2 二者皆有
    keep_a["fc2"][0] = False
    keep_b["fc2"][0] = False
    sd_a = {k: torch.ones_like(v) * 2.0 for k, v in AlexCifarNet().state_dict().items()}
    sd_b = {k: torch.ones_like(v) * 4.0 for k, v in AlexCifarNet().state_dict().items()}
    out = union_interpolate_state_dicts(sd_a, sd_b, keep_a, keep_b, 0.25, topology)
    assert out["features.0.weight"][0].eq(0).all()    # 二者皆无 → 全补 0
    assert out["features.0.weight"][1].eq(2.0).all()  # 仅 A 有 → 取 A
    assert out["features.0.weight"][2].eq(3.5).all()  # 二者皆有 → 0.25×2 + 0.75×4
    assert out["classifier.4.weight"][:, 0].eq(0).all()  # FC 输入块双空缺 → 0
    stats = mask_overlap_stats(keep_a, keep_b, topology)["total"]
    assert stats["none"] > 0 and stats["xor"] > 0 and stats["both"] > 0


def test_hrank_and_group_fisher_scoring(topology):
    model = AlexCifarNet(num_classes=10).eval()
    calibration = {"X": torch.randn(2, 3, 32, 32), "Y": torch.tensor([1, 7])}
    for method in ("hrank", "group_fisher"):
        scores = estimate_importance(model, calibration, method,
                                     torch.device("cpu"), topology, max_samples=2)
        assert set(scores) == set(topology.layer_names)
        for name, spec in zip(topology.layer_names, topology.layers):
            assert scores[name].shape == (spec.channels,)
            assert np.all(np.isfinite(scores[name]))


def test_stage_lock_prevents_duplicate_launch(tmp_path):
    with StageLock(str(tmp_path), "stage1_train").acquire():
        with pytest.raises(RuntimeError, match="同一任务阶段已在运行"):
            StageLock(str(tmp_path), "stage1_train").acquire()
    with StageLock(str(tmp_path), "stage1_train").acquire():
        pass


def test_summary_and_excel(tmp_path):
    records = [
        build_pair_record(11, 22, 0.85, 0.84, alpha_grid(2),
                          {"0.333333": 0.30, "0.666667": 0.20}),
        build_pair_record(11, 33, 0.85, 0.83, alpha_grid(2),
                          {"0.333333": 0.32, "0.666667": 0.22}),
    ]
    summary = summarize_condition(0.3, "discard", records,
                                  {"endpoint_mean": 0.84,
                                   "min_interior_acc_mean": 0.21,
                                   "max_barrier_mean": 0.75})
    assert summary["num_pairs"] == 2
    assert summary["max_barrier_mean"] > 0.0
    assert condition_variant(0.0, "discard") == "r000_baseline"
    assert condition_variant(0.3, "merge") == "r300_merge"
    assert len(seed_pairs([11, 22, 33])) == 3

    excel_path = tmp_path / "summary.xlsx"
    build_excel_report(str(excel_path), [summary], [], [], [],
                       {"task": "test", "config": "none", "seeds": [11, 22, 33],
                        "pairs": [[11, 22]], "ratios": [0.3], "alphas": alpha_grid(2)})
    assert excel_path.is_file()
    from openpyxl import load_workbook
    ws = load_workbook(excel_path)["汇总表"]
    assert ws["L2"].value == "=D2-D2"
    assert ws["M2"].value == "=F2-F2"
    assert ws["N2"].value == "=I2-I2"


@pytest.mark.parametrize("config_path", [
    "configs/cifar10_alexcifarnet.yaml",
    "configs/cifar100_vgg11.yaml",
    "configs/cifar100_resnet50.yaml",
    "configs/tinyimagenet_vgg16.yaml",
    "configs/fashionmnist_lenet.yaml",
    "configs/svhn_alexnet.yaml",
    "configs/svhn_cnn.yaml",
    "configs/svhn_cnn_post.yaml",
    "configs/tinyimagenet_vgg16_post.yaml",
])
def test_registered_tasks_forward_and_topology(config_path):
    config = load_config(config_path)
    validate_config(config)
    dataset = config["dataset"]["name"]
    image_shape = {
        "cifar10": (3, 32, 32), "cifar100": (3, 32, 32),
        "tinyimagenet": (3, 64, 64), "fashionmnist": (1, 28, 28),
        "svhn": (3, 32, 32),
    }[dataset]
    model = build_model(config).eval()
    with torch.no_grad():
        logits = model(torch.randn(1, *image_shape))
    assert logits.shape == (1, config["model"]["num_classes"])
    topo = build_topology(model, config["model"]["name"])
    assert len(topo.layers) >= 3
    state_keys = set(model.state_dict())
    for spec in topo.layers:
        assert spec.importance_module in dict(model.named_modules())
        assert spec.probe_module in dict(model.named_modules())
        for key in spec.dim0_keys(state_keys) + tuple(k for k, _ in spec.consumer_entries):
            assert key in state_keys


def test_vgg11_serial_topology():
    config = load_config("configs/cifar100_vgg11.yaml")
    model = build_model(config).eval()
    topo = build_topology(model, "vgg11")
    assert len(topo.layers) == 10               # 8 conv + 2 fc，classifier.6 为分类头
    assert topo.head_module == "classifier.6"
    for spec in topo.layers:
        assert spec.extra_producers == ()
        assert spec.extra_consumers == ()
        assert spec.affine_keys == ()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 32, 32)).shape == (1, 100)


def test_resnet50_residual_stage_pruning_and_union():
    config = load_config("configs/cifar100_resnet50.yaml")
    model = build_model(config).eval()
    topo = build_topology(model, "resnet50")
    assert topo.layer_names == ("stem", "stage1", "stage2", "stage3", "stage4")
    stage2 = topo.layer("stage2")
    assert len(stage2.extra_producers) == 4          # 4 个 conv3 + 首块 downsample.0
    assert "layer2.0.downsample.0.weight" in stage2.extra_producers
    assert len(stage2.affine_keys) == 10             # 4 组 bn3 affine + downsample.1 affine
    assert len(stage2.extra_consumers) == 4          # 同 stage conv1 + 下一 stage conv1/downsample
    assert ("layer3.0.downsample.0.weight", 1) in stage2.extra_consumers

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    scores = {name: np.arange(1, spec.channels + 1, dtype=np.float64)
              for name, spec in zip(topo.layer_names, topo.layers)}
    keep = build_masks(scores, [0.4], topo)[0.4]
    vectors = {name: np.ones((spec.channels, 4), dtype=np.float64)
               for name, spec in zip(topo.layer_names, topo.layers)}
    discard, _ = build_pruned_state(state, scores, keep, topo, merge=False)
    merged, _ = build_pruned_state(state, scores, keep, topo, vectors=vectors, merge=True)
    for key, value in state.items():
        assert discard[key].shape == value.shape
        assert merged[key].shape == value.shape
    for spec in topo.layers:
        mask = torch.as_tensor(keep[spec.name], dtype=torch.bool)
        for key in spec.dim0_keys(set(state)):
            assert torch.count_nonzero(discard[key][~mask]) == 0
            assert torch.count_nonzero(merged[key][~mask]) == 0
        for ckey, _ in spec.consumer_entries:
            cw = discard[ckey].reshape(discard[ckey].shape[0], spec.channels, -1)
            assert torch.count_nonzero(cw[:, ~mask, :]) == 0
    # downsample.0.weight 同时消费 stage1 并生产 stage2，两个方向均须受掩码约束
    ds_key = "layer2.0.downsample.0.weight"
    assert topo.availability_mask(keep, ds_key, tuple(state[ds_key].shape),
                                  state[ds_key].device).shape == state[ds_key].shape
    keep_b = {name: np.roll(value, 1) for name, value in keep.items()}
    interp = union_interpolate_state_dicts(discard, merged, keep, keep_b, 0.5, topo)
    model.load_state_dict(interp)
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32))
    assert torch.isfinite(out).all()


def test_svhncnn_bn_topology_and_stages():
    config = load_config("configs/svhn_cnn.yaml")
    validate_config(config)
    model = build_model(config).eval()
    topo = build_topology(model, "svhncnn")
    assert topo.layer_names == ("conv1", "conv2", "conv3")
    assert topo.head_module == "fc"
    assert [spec.channels for spec in topo.layers] == [32, 64, 128]
    assert [spec.affine_keys for spec in topo.layers] == [
        ("features.1.weight", "features.1.bias"),
        ("features.5.weight", "features.5.bias"),
        ("features.9.weight", "features.9.bias"),
    ]

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    x, y = torch.randn(3, 3, 32, 32), torch.tensor([1, 4, 9])
    calibration = {"X": x, "Y": y}
    vectors = extract_probe_vectors(model, x, topo, torch.device("cpu"), batch_size=3)
    for method in ("taylor", "hrank", "group_fisher", "l1", "l2"):
        scores = estimate_importance(model, calibration, method,
                                     torch.device("cpu"), topo, max_samples=3)
        keep = build_masks(scores, [0.5], topo)[0.5]
        discard, _ = build_pruned_state(state, scores, keep, topo, merge=False)
        merged, _ = build_pruned_state(state, scores, keep, topo,
                                       vectors=vectors, merge=True)
        for pruned in (discard, merged):
            assert set(pruned) == set(state)
            for key, value in state.items():
                assert pruned[key].shape == value.shape
            for spec in topo.layers:
                mask = torch.as_tensor(keep[spec.name], dtype=torch.bool)
                for key in spec.dim0_keys(set(state)):
                    assert torch.count_nonzero(pruned[key][~mask]) == 0
                for ckey, _ in spec.consumer_entries:
                    cw = pruned[ckey].reshape(pruned[ckey].shape[0], spec.channels, -1)
                    assert torch.count_nonzero(cw[:, ~mask, :]) == 0

    keep_b = {name: np.roll(value, 1) for name, value in keep.items()}
    interp = union_interpolate_state_dicts(discard, merged, keep, keep_b, 0.5, topo)
    model.load_state_dict(interp)
    with torch.no_grad():
        assert model(x).shape == (3, 10)
        assert torch.isfinite(model(x)).all()


@pytest.mark.parametrize("config_path", [
    "configs/cifar100_vgg11.yaml",
    "configs/cifar100_resnet50.yaml",
    "configs/tinyimagenet_vgg16.yaml",
    "configs/fashionmnist_lenet.yaml",
    "configs/svhn_alexnet.yaml",
    "configs/svhn_cnn.yaml",
])
def test_multi_score_methods_config(config_path):
    config = load_config(config_path)
    validate_config(config)
    assert score_methods(config) == ["taylor", "hrank", "group_fisher"]
    assert score_methods(config, "l1,l2,l1") == ["l1", "l2"]
    dirs = [run_dirs(config, m) for m in score_methods(config)]
    assert len({d["prune"] for d in dirs}) == 3
    assert len({d["barrier"] for d in dirs}) == 3
    assert len({d["train"] for d in dirs}) == 1


def test_score_methods_validation():
    config = load_config(CONFIG)
    assert score_methods(config) == ["taylor"]
    bad = dict(config, pruning=dict(config["pruning"], score_methods=["taylor", "unknown"]))
    with pytest.raises(ValueError, match="未知评分方法"):
        validate_config(bad)
    empty = dict(config, pruning=dict(config["pruning"], score_methods=[]))
    with pytest.raises(ValueError, match="至少需要指定一种"):
        validate_config(empty)


def test_stage_lock_set(tmp_path):
    a, b = tmp_path / "method_a", tmp_path / "method_b"
    locks = StageLockSet([StageLock(str(a), "stage2_prune"),
                          StageLock(str(b), "stage2_prune")])
    with locks.acquire():
        with pytest.raises(RuntimeError, match="同一任务阶段已在运行"):
            StageLock(str(a), "stage2_prune").acquire()
    # 全部锁已释放，可重新获取
    with locks.acquire():
        pass
