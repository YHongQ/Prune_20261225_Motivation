"""OBC / EagleEye 后训练方法适配单元测试（CPU，不依赖完整数据）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
import torch

from prune_motivation.config import load_config, score_methods, validate_config
from prune_motivation.post_methods import (
    adabn_recalibrate, sample_layer_ratios, search_layer_ratios,
)
from prune_motivation.pruning import (
    build_masks, build_pruned_state, extract_probe_vectors, union_interpolate_state_dicts,
)
from prune_motivation.registry import build_model, build_topology
from prune_motivation.scoring import estimate_importance


@pytest.fixture(scope="module")
def svhn_setup():
    config = load_config("configs/svhn_cnn_post.yaml")
    validate_config(config)
    model = build_model(config).eval()
    topology = build_topology(model, "svhncnn")
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 3, 7, 9])
    return config, model, topology, {"X": x, "Y": y}


def test_post_config_and_methods(svhn_setup):
    config = svhn_setup[0]
    assert score_methods(config) == ["obc", "eagleeye"]
    assert config["pruning"]["recalibrate_bn"] is True
    assert config["pruning"]["layer_ratio_search"] is False


@pytest.mark.parametrize("method", ["obc", "eagleeye"])
def test_score_shapes_and_score_weighted_merge(svhn_setup, method):
    _, model, topology, calibration = svhn_setup
    device = torch.device("cpu")
    scores = estimate_importance(model, calibration, method, device, topology,
                                 max_samples=len(calibration["X"]))
    assert set(scores) == set(topology.layer_names)
    for name, spec in zip(topology.layer_names, topology.layers):
        assert scores[name].shape == (spec.channels,)
        assert np.all(np.isfinite(scores[name]))
        assert np.all(scores[name] >= 0.0)

    vectors = extract_probe_vectors(model, calibration["X"], topology, device, batch_size=2)
    keep = build_masks(scores, [0.5], topology)[0.5]
    state = dict(model.state_dict())
    discard, _ = build_pruned_state(state, scores, keep, topology, merge=False)
    merged, _ = build_pruned_state(state, scores, keep, topology, vectors=vectors, merge=True)
    assert set(discard) == set(merged) == set(state)
    for key, value in state.items():
        assert discard[key].shape == value.shape
        assert merged[key].shape == value.shape
    for spec in topology.layers:
        mask = torch.as_tensor(keep[spec.name], dtype=torch.bool)
        for key in spec.dim0_keys(set(state)):
            assert torch.count_nonzero(discard[key][~mask]) == 0
            assert torch.count_nonzero(merged[key][~mask]) == 0
        for ckey, _ in spec.consumer_entries:
            cw = merged[ckey].reshape(merged[ckey].shape[0], spec.channels, -1)
            assert torch.count_nonzero(cw[:, ~mask, :]) == 0

    keep_b = {name: np.roll(value, 1) for name, value in keep.items()}
    interp = union_interpolate_state_dicts(discard, merged, keep, keep_b, 0.5, topology)
    model.load_state_dict(interp)
    with torch.no_grad():
        assert torch.isfinite(model(calibration["X"])).all()


def test_obc_on_non_bn_model():
    config = load_config("configs/cifar10_alexcifarnet.yaml")
    model = build_model(config).eval()
    topology = build_topology(model, "alexcifarnet")
    calibration = {"X": torch.randn(3, 3, 32, 32), "Y": torch.tensor([1, 2, 3])}
    scores = estimate_importance(model, calibration, "obc", torch.device("cpu"),
                                 topology, max_samples=3)
    assert set(scores) == set(topology.layer_names)
    assert all(v.shape == (s.channels,) and np.all(np.isfinite(v))
               for v, s in zip(scores.values(), topology.layers))


def test_sample_layer_ratios_bounds_and_target():
    channels = [32, 64, 128]
    rng = np.random.default_rng(0)
    for _ in range(10):
        rates = sample_layer_ratios(rng, channels, min_rate=0.0, max_rate=0.7,
                                    target_ratio=0.3)
        assert rates.shape == (3,)
        assert np.all((rates >= 0.0) & (rates <= 0.7))
        expected_max = np.array([(c - 1) / c for c in channels])
        assert np.all(rates <= expected_max)
    rates = sample_layer_ratios(rng, channels, min_rate=0.0, max_rate=0.7,
                                target_ratio=0.3)
    assert float(np.sum(np.asarray(channels) * rates) / sum(channels)) == pytest.approx(0.3, abs=0.02)


def test_search_layer_ratios_and_adabn(svhn_setup):
    _, model, topology, calibration = svhn_setup
    device = torch.device("cpu")
    scores = estimate_importance(model, calibration, "eagleeye", device, topology)
    vectors = extract_probe_vectors(model, calibration["X"], topology, device, batch_size=2)
    masks = search_layer_ratios(model, calibration, scores, vectors, topology, device,
                                [0.0, 0.4], seed=11, candidates=2, merge=True, batch_size=2)
    assert masks[0.0][topology.layer_names[0]].all()
    for name, spec in zip(topology.layer_names, topology.layers):
        assert masks[0.4][name].shape == (spec.channels,)
        assert masks[0.4][name].any()
        assert not masks[0.4][name].all()

    before = model.state_dict()["features.1.running_mean"].clone()
    updated = adabn_recalibrate(model, dict(model.state_dict()),
                                calibration["X"], device, batch_size=2)
    assert set(updated) == set(model.state_dict())
    assert all(updated[k].shape == v.shape for k, v in model.state_dict().items())
    assert torch.isfinite(updated["features.1.running_mean"]).all()
    assert not torch.equal(updated["features.1.running_mean"], before)
