"""逐层通道/神经元重要性评分（拓扑驱动，方法可选，默认 taylor）。"""
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import VALID_SCORE_METHODS as VALID_METHODS
from .registry import ModelTopology


def estimate_importance(model, calibration: Dict[str, torch.Tensor], method: str,
                        device: torch.device, topology: ModelTopology,
                        max_samples: Optional[int] = None) -> Dict[str, np.ndarray]:
    """计算每层每个输出通道/神经元的重要性评分，键名为 topology.layer_names。

    - taylor: mean_b sum_{w in filter_c} (w * dL_b/dw)^2（Taylor_pruning method 0）；
    - group_fisher: sum_b (sum_spatial a_c * dL_b/da_c)^2；
    - hrank: 卷积层 ReLU 特征图矩阵秩均值（仅 conv 层）；
    - l1 / l2: 权重范数，无需校准样本；
    - eagleeye: 层内 L1 滤波器范数（与 EagleEye L1RankedStructureParameterPruner 同口径）；
    - obc: OBC 二阶 Hessian 逐通道 OBS 删除误差（无标签、无反向、无需微调）。
    """
    method = str(method).lower()
    if method not in VALID_METHODS:
        raise ValueError(f"未知评分方法 {method!r}；可选：{VALID_METHODS}")
    if method in ("l1", "l2", "eagleeye"):
        return _estimate_weight_norm(model, "l1" if method == "eagleeye" else method, topology)
    if method == "obc":
        from .post_methods import estimate_hessian_saliency
        return estimate_hessian_saliency(
            model, calibration, topology, device,
            batch_size=int(calibration.get("batch_size", 64)),
            max_hessian_dim=int(calibration.get("obc_max_hessian_dim", 4096)),
        )
    x, y = calibration["X"], calibration["Y"]
    if max_samples is not None:
        x, y = x[:max_samples], y[:max_samples]
    if len(x) == 0:
        raise ValueError("校准集为空，无法计算剪枝评分。")
    model.eval()
    if method == "taylor":
        return _estimate_taylor_weight(model, x, y, device, topology)
    if method == "hrank":
        return _estimate_hrank(model, x, y, device, topology)
    return _estimate_group_fisher(model, x, y, device, topology)


def _capture_importance_hooks(model, topology: ModelTopology, detach: bool = True):
    modules = dict(model.named_modules())
    captures, handles = {}, []
    for spec in topology.layers:
        if spec.importance_module not in modules:
            raise KeyError(f"重要性钩子模块 {spec.importance_module} 不存在。")
        def hook(_m, _inp, out, key=spec.name):
            captures[key] = out.detach() if detach else out
        handles.append(modules[spec.importance_module].register_forward_hook(hook))
    return captures, handles


def _capture_probe_hooks(model, topology: ModelTopology):
    modules = dict(model.named_modules())
    captures, handles = {}, []
    for spec in topology.layers:
        if spec.probe_module not in modules:
            raise KeyError(f"探针钩子模块 {spec.probe_module} 不存在。")
        def hook(_m, _inp, out, key=spec.name):
            captures[key] = out.detach()
        handles.append(modules[spec.probe_module].register_forward_hook(hook))
    return captures, handles


def _estimate_taylor_weight(model, x: torch.Tensor, y: torch.Tensor,
                            device: torch.device, topology: ModelTopology):
    modules = dict(model.named_modules())
    groups = [(spec.name, [modules[path] for path in topology.producer_modules[spec.name]])
              for spec in topology.layers]
    weights = [module.weight for _, group in groups for module in group]
    sums = {name: torch.zeros(int(group[0].weight.shape[0]), dtype=torch.float64)
            for name, group in groups}
    for index in range(len(x)):
        image = x[index:index + 1].to(device)
        label = y[index:index + 1].to(device)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(image), label)
        grads = torch.autograd.grad(loss, weights, retain_graph=False)
        pointer = 0
        for name, group in groups:
            total = None
            for module in group:
                grad = grads[pointer]
                pointer += 1
                values = (module.weight.detach() * grad.detach()).square().flatten(start_dim=1).sum(dim=1)
                total = values if total is None else total + values
            sums[name] += total.double().cpu()
    return {name: (value / len(x)).numpy().astype(np.float64) for name, value in sums.items()}


def _estimate_group_fisher(model, x: torch.Tensor, y: torch.Tensor,
                           device: torch.device, topology: ModelTopology):
    captures, handles = _capture_importance_hooks(model, topology, detach=False)
    names = list(topology.layer_names)
    sums = {}
    try:
        for index in range(len(x)):
            model.zero_grad(set_to_none=True)
            captures.clear()
            loss = F.cross_entropy(model(x[index:index + 1].to(device)),
                                   y[index:index + 1].to(device))
            activations = [captures[name] for name in names]
            gradients = torch.autograd.grad(loss, activations, retain_graph=False)
            for name, activation, gradient in zip(names, activations, gradients):
                product = activation * gradient
                gate = (product.flatten(start_dim=2).sum(dim=2) if product.ndim == 4
                        else product.reshape(product.size(0), -1))
                values = gate.square().sum(dim=0)
                if name not in sums:
                    sums[name] = torch.zeros(int(values.numel()), dtype=torch.float64)
                sums[name] += values.detach().double().cpu()
    finally:
        for handle in handles:
            handle.remove()
    return {name: value.numpy().astype(np.float64) for name, value in sums.items()}


@torch.no_grad()
def _estimate_weight_norm(model, method: str, topology: ModelTopology):
    modules = dict(model.named_modules())
    scores = {}
    for spec in topology.layers:
        total = None
        for path in topology.producer_modules[spec.name]:
            weight = modules[path].weight.detach().float().reshape(spec.channels, -1)
            values = weight.abs().sum(dim=1) if method == "l1" else weight.square().sum(dim=1).sqrt()
            total = values if total is None else total + values
        scores[spec.name] = total.cpu().numpy().astype(np.float64)
    return scores


def _estimate_hrank(model, x: torch.Tensor, y: torch.Tensor,
                    device: torch.device, topology: ModelTopology):
    """卷积层采用 HRank 特征图矩阵秩均值；FC 层回退为 group_fisher 激活梯度评分。

    FC 层单样本激活为 [C] 向量，其矩阵秩恒为 1，无法区分神经元重要性，
    因此用同一校准集上的 group_fisher 保证四层均产生可比较的逐通道分数。
    """
    captures, handles = _capture_importance_hooks(model, topology)
    sums = {}
    try:
        with torch.no_grad():
            for index in range(len(x)):
                captures.clear()
                model(x[index:index + 1].to(device))
                for spec in topology.layers:
                    if spec.kind != "conv":
                        continue
                    feature = captures[spec.name].squeeze(0).float()
                    ranks = torch.linalg.matrix_rank(feature)
                    if spec.name not in sums:
                        sums[spec.name] = torch.zeros(int(ranks.numel()), dtype=torch.float64)
                    sums[spec.name] += ranks.double().cpu()
    finally:
        for handle in handles:
            handle.remove()
    result = {name: (value / len(x)).numpy().astype(np.float64)
              for name, value in sums.items()}
    fc_scores = _estimate_group_fisher(model, x, y, device, topology)
    for spec in topology.layers:
        if spec.kind != "conv":
            result[spec.name] = fc_scores[spec.name]
    return result
