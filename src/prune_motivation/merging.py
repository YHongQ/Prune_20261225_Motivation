import copy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .model import AlexCifarNet, SUPPORTED_LAYERS
from .matching import cosine_similarity_matrix


def _new_conv(old: nn.Conv2d, weight: torch.Tensor, bias: Optional[torch.Tensor]):
    layer = nn.Conv2d(
        in_channels=weight.shape[1] * old.groups,
        out_channels=weight.shape[0],
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=bias is not None,
        padding_mode=old.padding_mode,
    ).to(device=weight.device, dtype=weight.dtype)
    layer.weight = nn.Parameter(weight.contiguous())
    if bias is not None:
        layer.bias = nn.Parameter(bias.contiguous())
    return layer


def _new_linear(old: nn.Linear, weight: torch.Tensor, bias: Optional[torch.Tensor]):
    layer = nn.Linear(
        in_features=weight.shape[1],
        out_features=weight.shape[0],
        bias=bias is not None,
    ).to(device=weight.device, dtype=weight.dtype)
    layer.weight = nn.Parameter(weight.contiguous())
    if bias is not None:
        layer.bias = nn.Parameter(bias.contiguous())
    return layer


def _fit_reconstruction(features: np.ndarray, donor: int, candidates: List[int],
                        ridge: float) -> tuple:
    x = np.asarray(features[candidates].T, dtype=np.float64)
    y = np.asarray(features[donor], dtype=np.float64)
    gram = x.T @ x
    coeff = np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), x.T @ y)
    prediction = x @ coeff
    residual = float(np.sum((y - prediction) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - residual / max(total, 1e-12)
    return coeff.astype(np.float64), float(r2)


def _build_merge_plan(features: np.ndarray, remove: List[int], survivors: List[int],
                      strategy: str, top_k: int, ridge: float, seed: int):
    """Return donor -> [(survivor_index, coefficient)] and fit diagnostics."""
    if strategy == "direct_prune":
        return {}, {}
    if not survivors:
        raise ValueError("At least one channel/neuron must survive to merge.")
    similarity = cosine_similarity_matrix(features, features)
    rng = np.random.default_rng(seed)
    plan = {}
    diagnostics = {}
    for donor in remove:
        if strategy == "parameter_weighted":
            target = int(survivors[int(np.argmax(similarity[donor, survivors]))])
            plan[donor] = [(target, 1.0)]
            diagnostics[donor] = {"r2": float("nan"), "targets": [target]}
            continue
        if strategy == "random_merge":
            count = min(max(int(top_k), 1), len(survivors))
            candidates = rng.choice(survivors, size=count, replace=False).astype(int).tolist()
        elif strategy == "activation_reconstruction":
            count = min(max(int(top_k), 1), len(survivors))
            order = np.argsort(similarity[donor, survivors])[::-1][:count]
            candidates = [int(survivors[index]) for index in order]
        else:
            raise ValueError(f"Unknown merge strategy: {strategy}")
        coeff, r2 = _fit_reconstruction(features, donor, candidates, ridge)
        plan[donor] = [(target, float(value)) for target, value in zip(candidates, coeff)]
        diagnostics[donor] = {"r2": r2, "targets": candidates}
    return plan, diagnostics


def _merge_producer_parameters(weight: torch.Tensor, bias: Optional[torch.Tensor],
                               scores: np.ndarray, remove: List[int],
                               plan: Dict[int, list]):
    result_w = weight.clone()
    result_b = bias.clone() if bias is not None else None
    groups = {}
    for donor, targets in plan.items():
        if targets:
            groups.setdefault(int(targets[0][0]), []).append(donor)
    for recipient, donors in groups.items():
        indices = [recipient] + donors
        importance = np.asarray(
            [max(float(scores[idx]), 0.0) for idx in indices], dtype=np.float64
        )
        if importance.sum() <= 1e-12:
            importance[:] = 1.0
        importance /= importance.sum()
        merged = torch.zeros_like(result_w[recipient])
        for idx, alpha in zip(indices, importance):
            merged = merged + weight[idx] * float(alpha)
        result_w[recipient] = merged
        if result_b is not None:
            merged_bias = torch.zeros_like(result_b[recipient])
            for idx, alpha in zip(indices, importance):
                merged_bias = merged_bias + bias[idx] * float(alpha)
            result_b[recipient] = merged_bias
    return result_w, result_b


def _transfer_conv_inputs(weight: torch.Tensor, plan: Dict[int, list]):
    result = weight.clone()
    for donor, targets in plan.items():
        for target, coefficient in targets:
            result[:, target, ...] += result[:, donor, ...] * float(coefficient)
    return result


def _transfer_linear_inputs(weight: torch.Tensor, plan: Dict[int, list],
                            old_channels: int, block_size: int = 1):
    result = weight.clone().reshape(weight.shape[0], old_channels, block_size)
    for donor, targets in plan.items():
        for target, coefficient in targets:
            result[:, target, :] += result[:, donor, :] * float(coefficient)
    return result.reshape(weight.shape[0], old_channels * block_size)


def _slice_linear_input(weight: torch.Tensor, survivors: List[int],
                        block_size: int = 1):
    matrix = weight.reshape(weight.shape[0], -1, block_size)
    index = torch.as_tensor(survivors, dtype=torch.long, device=weight.device)
    return matrix.index_select(1, index).reshape(weight.shape[0], -1)


def structurally_prune(model: AlexCifarNet, layer_name: str,
                       scores: np.ndarray, prune_ratio: float,
                       strategy: str, calibration_features: np.ndarray,
                       top_k: int = 3, ridge: float = 1e-3,
                       seed: int = 0) -> tuple:
    """Physically remove output channels/neurons and update consumer dimensions.

    activation_reconstruction approximates a removed activation with a ridge
    regression over similar surviving activations, then transfers its consumer
    weights using the fitted coefficients. parameter_weighted averages the
    producer filter/neuron parameters using importance scores and accumulates
    the donor consumer weights into the most similar recipient.
    """
    if layer_name not in SUPPORTED_LAYERS:
        raise ValueError(f"Unsupported layer {layer_name!r}.")
    if not 0.0 < prune_ratio < 1.0:
        raise ValueError("prune_ratio must be strictly between 0 and 1.")
    scores = np.asarray(scores, dtype=np.float64)
    channels = len(scores)
    if channels < 2:
        raise ValueError("Cannot prune a layer with fewer than two channels.")
    remove_count = max(1, min(channels - 1, int(round(channels * prune_ratio))))
    remove = np.argsort(scores)[:remove_count].astype(int).tolist()
    remove_set = set(remove)
    survivors = [idx for idx in range(channels) if idx not in remove_set]
    plan, diagnostics = _build_merge_plan(
        calibration_features, remove, survivors, strategy, top_k, ridge, seed
    )

    pruned = copy.deepcopy(model)
    if layer_name == "conv1":
        producer = pruned.features[0]
        consumer = pruned.features[4]
        producer_w = producer.weight.detach().clone()
        producer_b = producer.bias.detach().clone() if producer.bias is not None else None
        consumer_w = consumer.weight.detach().clone()
        if strategy == "parameter_weighted":
            producer_w, producer_b = _merge_producer_parameters(
                producer_w, producer_b, scores, remove, plan
            )
        if plan:
            consumer_w = _transfer_conv_inputs(consumer_w, plan)
        producer_w = producer_w[survivors]
        producer_b = producer_b[survivors] if producer_b is not None else None
        consumer_w = consumer_w[:, survivors, ...]
        pruned.features[0] = _new_conv(producer, producer_w, producer_b)
        pruned.features[4] = _new_conv(consumer, consumer_w, consumer.bias.detach().clone())
    elif layer_name == "conv2":
        producer = pruned.features[4]
        consumer = pruned.classifier[0]
        producer_w = producer.weight.detach().clone()
        producer_b = producer.bias.detach().clone() if producer.bias is not None else None
        consumer_w = consumer.weight.detach().clone()
        block_size = consumer.in_features // channels
        if consumer.in_features % channels:
            raise ValueError("FC1 input dimension is not divisible by Conv2 channels.")
        if strategy == "parameter_weighted":
            producer_w, producer_b = _merge_producer_parameters(
                producer_w, producer_b, scores, remove, plan
            )
        if plan:
            consumer_w = _transfer_linear_inputs(consumer_w, plan, channels, block_size)
        producer_w = producer_w[survivors]
        producer_b = producer_b[survivors] if producer_b is not None else None
        consumer_w = _slice_linear_input(consumer_w, survivors, block_size)
        pruned.features[4] = _new_conv(producer, producer_w, producer_b)
        pruned.classifier[0] = _new_linear(consumer, consumer_w, consumer.bias.detach().clone())
    elif layer_name == "fc1":
        producer = pruned.classifier[0]
        consumer = pruned.classifier[2]
        producer_w = producer.weight.detach().clone()
        producer_b = producer.bias.detach().clone() if producer.bias is not None else None
        consumer_w = consumer.weight.detach().clone()
        if strategy == "parameter_weighted":
            producer_w, producer_b = _merge_producer_parameters(
                producer_w, producer_b, scores, remove, plan
            )
        if plan:
            consumer_w = _transfer_linear_inputs(consumer_w, plan, channels, 1)
        producer_w = producer_w[survivors]
        producer_b = producer_b[survivors] if producer_b is not None else None
        consumer_w = consumer_w[:, survivors]
        pruned.classifier[0] = _new_linear(producer, producer_w, producer_b)
        pruned.classifier[2] = _new_linear(consumer, consumer_w, consumer.bias.detach().clone())
    else:
        producer = pruned.classifier[2]
        consumer = pruned.classifier[4]
        producer_w = producer.weight.detach().clone()
        producer_b = producer.bias.detach().clone() if producer.bias is not None else None
        consumer_w = consumer.weight.detach().clone()
        if strategy == "parameter_weighted":
            producer_w, producer_b = _merge_producer_parameters(
                producer_w, producer_b, scores, remove, plan
            )
        if plan:
            consumer_w = _transfer_linear_inputs(consumer_w, plan, channels, 1)
        producer_w = producer_w[survivors]
        producer_b = producer_b[survivors] if producer_b is not None else None
        consumer_w = consumer_w[:, survivors]
        pruned.classifier[2] = _new_linear(producer, producer_w, producer_b)
        pruned.classifier[4] = _new_linear(consumer, consumer_w, consumer.bias.detach().clone())

    old_to_new = {old: new for new, old in enumerate(survivors)}
    fit_values = [v["r2"] for v in diagnostics.values() if np.isfinite(v["r2"])]
    metadata = {
        "removed_indices": remove,
        "survivor_indices": survivors,
        "merge_plan": {str(k): v for k, v in plan.items()},
        "diagnostics": {str(k): v for k, v in diagnostics.items()},
        "mean_reconstruction_r2": float(np.mean(fit_values)) if fit_values else float("nan"),
        "old_to_new": old_to_new,
        "strategy": strategy,
    }
    return pruned, metadata
