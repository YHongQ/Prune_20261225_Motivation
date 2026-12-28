from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .model import IMPORTANCE_MODULES, PRODUCER_MODULES


VALID_METHODS = ("taylor", "hrank", "group_fisher", "l1", "l2")


def estimate_importance(model, loader, method: str, device: torch.device,
                        max_samples: Optional[int] = None) -> Dict[str, np.ndarray]:
    """估计每个卷积滤波器/全连接神经元的重要性评分。

    Taylor 使用 |dL/dm_c| 的样本均值，Group Fisher 使用 (dL/dm_c)^2 的样本均值。
    对乘性通道门控变量 m_c，有 dL/dm_c = sum(a_c * dL/da_c)。
    HRank 对每个卷积特征图计算矩阵秩并取样本均值。
    L1 / L2 直接计算输出滤波器或神经元权重向量的范数，不需要校准数据。
    """
    method = method.lower()
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown scoring method {method!r}; choose from {VALID_METHODS}.")
    if method in ("l1", "l2"):
        return _estimate_weight_norm(model, method)
    if method == "hrank":
        return _estimate_hrank(model, loader, device, max_samples)
    return _estimate_gate_scores(model, loader, method, device, max_samples)


@torch.no_grad()
def _estimate_weight_norm(model, method: str) -> Dict[str, np.ndarray]:
    """按输出通道/神经元计算 L1 或 L2 权重范数（仅权重，不含偏置）。"""
    modules = dict(model.named_modules())
    scores = {}
    for layer_name, module_name in PRODUCER_MODULES.items():
        if module_name not in modules:
            raise KeyError(f"Producer module {module_name} was not found.")
        weight = modules[module_name].weight.detach().float()
        flat = weight.reshape(weight.size(0), -1)
        if method == "l1":
            values = flat.abs().sum(dim=1)
        else:
            values = flat.square().sum(dim=1).sqrt()
        scores[layer_name] = values.cpu().numpy().astype(np.float64)
    return scores


def _capture_hooks(model):
    modules = dict(model.named_modules())
    captures = {}
    handles = []
    for layer_name, module_name in IMPORTANCE_MODULES.items():
        if module_name not in modules:
            raise KeyError(f"Importance module {module_name} was not found.")
        def hook(_module, _inputs, output, key=layer_name):
            captures[key] = output
        handles.append(modules[module_name].register_forward_hook(hook))
    return captures, handles


def _estimate_gate_scores(model, loader, method, device, max_samples):
    model.eval()
    captures, handles = _capture_hooks(model)
    sums = {}
    count = 0
    try:
        for images, labels in loader:
            for index in range(images.size(0)):
                if max_samples is not None and count >= max_samples:
                    break
                image = images[index:index + 1].to(device)
                label = labels[index:index + 1].to(device)
                model.zero_grad(set_to_none=True)
                captures.clear()
                logits = model(image)
                loss = F.cross_entropy(logits, label)
                names = list(IMPORTANCE_MODULES)
                activations = [captures[name] for name in names]
                gradients = torch.autograd.grad(loss, activations, retain_graph=False)
                for name, activation, gradient in zip(names, activations, gradients):
                    product = activation * gradient
                    if product.ndim == 4:
                        gate_gradient = product.flatten(start_dim=2).sum(dim=2)
                    else:
                        # 全连接层的每个神经元对应一个独立门控变量。
                        gate_gradient = product.reshape(product.size(0), -1)
                    gate_gradient = gate_gradient.reshape(-1).detach()
                    values = gate_gradient.abs() if method == "taylor" else gate_gradient.square()
                    if name not in sums:
                        sums[name] = torch.zeros_like(values, dtype=torch.float64, device="cpu")
                    sums[name] += values.double().cpu()
                count += 1
            if max_samples is not None and count >= max_samples:
                break
    finally:
        for handle in handles:
            handle.remove()
    if count == 0:
        raise ValueError("The scoring DataLoader yielded no samples.")
    return {name: (value / count).numpy().astype(np.float64) for name, value in sums.items()}


@torch.no_grad()
def _estimate_hrank(model, loader, device, max_samples):
    model.eval()
    captures, handles = _capture_hooks(model)
    sums = {}
    count = 0
    try:
        for images, _labels in loader:
            for index in range(images.size(0)):
                if max_samples is not None and count >= max_samples:
                    break
                captures.clear()
                _ = model(images[index:index + 1].to(device))
                for name in ("conv1", "conv2"):
                    feature = captures[name].squeeze(0).float()
                    # feature 的形状为 [通道数, 高度, 宽度]；矩阵秩按通道批量计算。
                    ranks = torch.linalg.matrix_rank(feature)
                    if name not in sums:
                        sums[name] = torch.zeros_like(ranks, dtype=torch.float64, device="cpu")
                    sums[name] += ranks.double().cpu()
                count += 1
            if max_samples is not None and count >= max_samples:
                break
    finally:
        for handle in handles:
            handle.remove()
    if count == 0:
        raise ValueError("The HRank DataLoader yielded no samples.")
    return {name: (value / count).numpy().astype(np.float64) for name, value in sums.items()}
