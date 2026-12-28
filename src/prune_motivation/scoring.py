from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .model import IMPORTANCE_MODULES, PRODUCER_MODULES


VALID_METHODS = ("taylor", "hrank", "group_fisher", "l1", "l2")


def estimate_importance(model, loader, method: str, device: torch.device,
                        max_samples: Optional[int] = None) -> Dict[str, np.ndarray]:
    """按三份原始剪枝源码的公式估计每层每个输出通道/神经元的重要性评分。

    - taylor: Taylor_pruning (CVPR2019) method 0 "Taylor_weight"，
      score_c = mean_b sum_{w in filter_c} (w * dL_b/dw)^2。
    - group_fisher: FisherPruning (Group Fisher, ICML2021)，
      F_c = sum_b (sum_{spatial} a_{b,c} * dL_b/da_{b,c})^2，
      即乘性通道门控上的经验 Fisher 信息（沿校准样本求和）。
    - hrank: HRank (CVPR2020)，逐通道特征图的矩阵秩均值。
    - l1 / l2: 输出滤波器或神经元权重向量的范数，不需要校准数据。
    """
    method = method.lower()
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown scoring method {method!r}; choose from {VALID_METHODS}.")
    if method in ("l1", "l2"):
        return _estimate_weight_norm(model, method)
    if method == "hrank":
        return _estimate_hrank(model, loader, device, max_samples)
    if method == "taylor":
        return _estimate_taylor_weight(model, loader, device, max_samples)
    return _estimate_group_fisher(model, loader, device, max_samples)


def _estimate_taylor_weight(model, loader, device: torch.device,
                            max_samples: Optional[int]) -> Dict[str, np.ndarray]:
    """Taylor_weight：逐权重元素平方 (w * dL/dw)^2 后按输出滤波器求和并取样本均值。

    对齐 Taylor_pruning-master/pruning_engine.py:259-261 (method 0)。
    与门控梯度绝对值 |sum(a * dL/da)| 不同：逐元素平方避免了空间正负抵消。
    """
    model.eval()
    modules = dict(model.named_modules())
    producers = []
    for layer_name, module_name in PRODUCER_MODULES.items():
        if module_name not in modules:
            raise KeyError(f"Producer module {module_name} was not found.")
        producers.append((layer_name, modules[module_name]))
    sums = {
        layer_name: torch.zeros(module.weight.shape[0], dtype=torch.float64)
        for layer_name, module in producers
    }
    weights = [module.weight for _, module in producers]
    count = 0
    for images, labels in loader:
        for index in range(images.size(0)):
            if max_samples is not None and count >= max_samples:
                break
            image = images[index:index + 1].to(device)
            label = labels[index:index + 1].to(device)
            model.zero_grad(set_to_none=True)
            logits = model(image)
            loss = F.cross_entropy(logits, label)
            grads = torch.autograd.grad(loss, weights, retain_graph=False)
            for (layer_name, module), grad in zip(producers, grads):
                weight = module.weight.detach()
                values = (weight * grad.detach()).square().flatten(start_dim=1).sum(dim=1)
                sums[layer_name] += values.double().cpu()
            count += 1
        if max_samples is not None and count >= max_samples:
            break
    if count == 0:
        raise ValueError("The Taylor scoring DataLoader yielded no samples.")
    return {name: (value / count).numpy().astype(np.float64) for name, value in sums.items()}


def _estimate_group_fisher(model, loader, device: torch.device,
                           max_samples: Optional[int]) -> Dict[str, np.ndarray]:
    """Group Fisher：乘性通道门控上的经验 Fisher 信息 F_c = sum_b (dL_b/dm_c)^2。

    对齐 FisherPruning-main/detection/tools/fisher_pruning.py:359-382, 423-444：
      单样本门控梯度 dL/dm_c = sum_{spatial}(a_c * dL/da_c)，
      批 Fisher = (单样本门控梯度)^2 沿样本求和；官方按 interval 累加、不做平均。
    这里门控作用于每层输出通道（与通道特征图编号一一对应），而非 Conv2d 输入通道；
    官方用于跨层选通道的代价归一化 fisher/delta 在单层内为常数，不影响层内排序。
    """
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
                        gate_gradient = product.reshape(product.size(0), -1)
                    values = gate_gradient.square().sum(dim=0)
                    if name not in sums:
                        sums[name] = torch.zeros_like(values, dtype=torch.float64)
                    sums[name] += values.detach().double().cpu()
                count += 1
            if max_samples is not None and count >= max_samples:
                break
    finally:
        for handle in handles:
            handle.remove()
    if count == 0:
        raise ValueError("The Group Fisher DataLoader yielded no samples.")
    return {name: value.numpy().astype(np.float64) for name, value in sums.items()}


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


@torch.no_grad()
def _estimate_hrank(model, loader, device, max_samples):
    """HRank (CVPR2020)：ReLU 输出特征图的矩阵秩按校准样本求均值。

    对齐 HRank-master/rank_generation.py:173-185, 223-225
    （源码使用 torch.matrix_rank，现代 PyTorch 对应 torch.linalg.matrix_rank）。
    原源码使用训练集前 --limit 个 batch（默认 5×128=640 张）估计秩。
    """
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
