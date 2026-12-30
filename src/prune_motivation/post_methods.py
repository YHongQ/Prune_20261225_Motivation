"""后训练剪枝方法的可迁移核心：OBC 二阶 Hessian 显著性与 EagleEye 逐层搜索/AdaBN。

与参考源码的差异（为兼容本工程“保持原形状 + 按得分加权合并 + 跨种子并集插值”）：
- OBC（`PruneSource-Post/OBC-main/OBC-main/trueobs.py`）：仅取二阶 OBS 删除误差作为
  逐通道显著性，不执行 Hessian 逆的权重补偿（避免与得分加权分支合并重复补偿），
  也不做非结构化/2:4 稀疏化。
- EagleEye（`PruneSource-Post/EagleEye-master/EagleEye-master/search.py`）：逐层剪枝率
  随机搜索与 AdaBN 重校准用于本工程的零掩码状态，不做物理 thinning；层内滤波器
  排名直接复用 `scoring.py` 的 L1 得分。
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .metrics import state_accuracy
from .pruning import build_pruned_state, channel_keep_mask
from .registry import ModelTopology


def _accumulate_hessian(H: Optional[torch.Tensor], nsamples: int,
                        x: torch.Tensor, module: nn.Module,
                        diag_only: bool = False) -> Tuple[torch.Tensor, int]:
    """按 OBC `TrueOBS.add_batch` 口径累加输入激活二阶矩 H = 2/N Σxxᵀ（或仅其对角）。"""
    x = x.detach()
    if isinstance(module, nn.Conv2d):
        unfold = nn.Unfold(module.kernel_size, dilation=module.dilation,
                           padding=module.padding, stride=module.stride)
        columns = unfold(x).permute(1, 0, 2).flatten(1)        # [C_in*kH*kW, B*L]
    elif isinstance(module, nn.Linear):
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        columns = x.t()                                        # [in_features, tokens]
    else:
        raise ValueError(f"不支持的 Hessian 消费模块：{type(module).__name__}")
    columns = columns.float()
    tmp = int(columns.shape[1])
    if H is None:
        size = int(columns.shape[0])
        shape = (size,) if diag_only else (size, size)
        H = torch.zeros(shape, dtype=torch.double, device=columns.device)
    H *= nsamples / (nsamples + tmp)
    nsamples += tmp
    contribution = columns.square().sum(dim=1) if diag_only else (columns @ columns.t())
    H += 2.0 / nsamples * contribution.double()
    return H, nsamples


def _invert_hessian(H: torch.Tensor, rel_damp: float) -> torch.Tensor:
    """阻尼 + Cholesky 求逆；奇异时回退到加单位阵（对应 OBC `invert`/`prepare`）。"""
    diag = H.diagonal().clone()
    dead = diag <= 0
    if dead.any():
        H = H.clone()
        H[dead, dead] = 1.0
        diag = H.diagonal().clone()
    matrix = H.float()
    if rel_damp > 0:
        matrix = matrix + float(rel_damp) * float(diag.mean().item()) * torch.eye(
            matrix.shape[0], dtype=matrix.dtype, device=matrix.device
        )
    try:
        chol = torch.linalg.cholesky(matrix)
    except RuntimeError:
        matrix = matrix + torch.eye(matrix.shape[0], dtype=matrix.dtype,
                                    device=matrix.device)
        chol = torch.linalg.cholesky(matrix)
    return torch.cholesky_inverse(chol)


@torch.no_grad()
def estimate_hessian_saliency(model: nn.Module,
                              calibration: Dict[str, torch.Tensor],
                              topology: ModelTopology,
                              device: torch.device,
                              batch_size: int = 64,
                              rel_damp: float = 1e-3,
                              max_hessian_dim: int = 4096) -> Dict[str, np.ndarray]:
    """OBC 二阶通道显著性：按输入通道块计算 OBS 删除误差并汇总到生产层输出通道。

    仅使用校准集输入激活（eval 模式、无标签、无反向传播），逐消费层维护
    H = 2/N Σxxᵀ 的 double 运行平均，再对输入通道连续块求
    `w_block @ inv((H⁻¹)_block) @ w_blockᵀ`（所有输出行求和）。
    当消费层输入维度超过 `max_hessian_dim`（如 VGG 分类头 25088）时，自动退化为
    对角 Hessian 近似 `w²/diag(H)`，避免 O(D²) 显存与 O(D³) 求逆开销。
    """
    model.eval()
    modules = dict(model.named_modules())
    state = dict(model.state_dict())
    consumer_paths = sorted({
        ckey[:-len(".weight")] for spec in topology.layers
        for ckey, _ in spec.consumer_entries
    })
    diag_only: Dict[str, bool] = {}
    for path in consumer_paths:
        if path not in modules or not isinstance(modules[path], (nn.Conv2d, nn.Linear)):
            raise KeyError(f"OBC 拓扑期望消费模块 {path!r} 为 Conv2d 或 Linear")
        module = modules[path]
        if isinstance(module, nn.Conv2d):
            dim = int(module.in_channels * module.kernel_size[0] * module.kernel_size[1])
        else:
            dim = int(module.in_features)
        diag_only[path] = dim > int(max_hessian_dim)

    captures: Dict[str, List[torch.Tensor]] = {path: [] for path in consumer_paths}
    handles = []
    for path in consumer_paths:
        def hook(_m, inp, key=path):
            captures[key].append(inp[0].detach())
        handles.append(modules[path].register_forward_pre_hook(hook))
    try:
        x = calibration["X"]
        for start in range(0, len(x), max(1, int(batch_size))):
            model(x[start:start + max(1, int(batch_size))].to(device))
    finally:
        for handle in handles:
            handle.remove()

    hinvs: Dict[str, torch.Tensor] = {}
    for path in consumer_paths:
        H, nsamples = None, 0
        for tensor in captures[path]:
            H, nsamples = _accumulate_hessian(H, nsamples, tensor, modules[path],
                                              diag_only=diag_only[path])
            del tensor
        if H is None:
            raise ValueError(f"消费模块 {path!r} 未捕获到校准激活")
        ckey = f"{path}.weight"
        if diag_only[path]:
            floor = max(float(H.mean().item()) * 1e-6, 1e-12)
            hinvs[ckey] = 1.0 / H.clamp_min(floor)
        else:
            hinvs[ckey] = _invert_hessian(H, rel_damp)
        del captures[path], H

    scores: Dict[str, np.ndarray] = {}
    for spec in topology.layers:
        costs = np.zeros(int(spec.channels), dtype=np.float64)
        for ckey, _ in spec.consumer_entries:
            hinv = hinvs[ckey]
            columns = int(hinv.shape[0])
            if columns % spec.channels != 0:
                raise ValueError(
                    f"{ckey} 的 Hessian 维度 {columns} 无法按 {spec.channels} 输出通道分块"
                )
            block = columns // spec.channels
            w = state[ckey].detach().float().reshape(state[ckey].shape[0], -1).to(hinv.device)
            for idx in range(int(spec.channels)):
                s, e = idx * block, (idx + 1) * block
                w1 = w[:, s:e]
                if hinv.ndim == 1:
                    costs[idx] += float((w1.square() * hinv[s:e].unsqueeze(0)).sum().item())
                else:
                    hinv_block = hinv[s:e, s:e]
                    try:
                        inv_block = torch.linalg.inv(hinv_block)
                    except RuntimeError:
                        inv_block = torch.linalg.pinv(hinv_block)
                    lambd = w1 @ inv_block
                    costs[idx] += float((lambd * w1).sum().item())
        scores[spec.name] = np.nan_to_num(np.maximum(costs, 0.0), nan=0.0,
                                         posinf=0.0, neginf=0.0)
    return scores


def sample_layer_ratios(rng: np.random.Generator,
                        channels: Sequence[int],
                        min_rate: float = 0.0,
                        max_rate: float = 0.7,
                        target_ratio: Optional[float] = None) -> np.ndarray:
    """EagleEye `get_pruning_strategy`：逐层独立均匀采样剪枝率，可选校准到目标总比例。"""
    channels = np.asarray(channels, dtype=np.float64)
    max_rates = np.minimum(float(max_rate), (channels - 1.0) / np.maximum(channels, 1.0))
    rates = np.clip(rng.uniform(float(min_rate), float(max_rate), size=len(channels)),
                    float(min_rate), max_rates)
    if target_ratio is not None:
        target = float(target_ratio)
        for _ in range(20):
            current = float(np.sum(channels * rates) / np.sum(channels))
            if abs(current - target) < 0.002:
                break
            scale = target / max(current, 1e-8)
            rates = np.clip(rates * scale, float(min_rate), max_rates)
    return rates


def build_masks_from_layer_ratios(scores: Dict[str, np.ndarray],
                                  layer_ratios: Dict[str, float]) -> Dict[str, np.ndarray]:
    """按逐层剪枝率生成与 `build_masks` 同口径的 keep 掩码。"""
    return {name: channel_keep_mask(np.asarray(scores[name]), float(layer_ratios[name]))[0]
            for name in scores}


def search_layer_ratios(model: nn.Module,
                        calibration: Dict[str, torch.Tensor],
                        scores: Dict[str, np.ndarray],
                        vectors: Dict[str, np.ndarray],
                        topology: ModelTopology,
                        device: torch.device,
                        ratios: Sequence[float],
                        *,
                        seed: int,
                        candidates: int = 8,
                        max_rate: float = 0.7,
                        merge: bool = True,
                        batch_size: int = 128) -> Dict[float, Dict[str, np.ndarray]]:
    """EagleEye 式逐层剪枝率随机搜索：以校准子集上的评估精度筛选每层比例。

    每个目标比例独立搜索候选比例向量，用本工程 `build_pruned_state` 生成零掩码/合并
    状态（不做物理 thinning），按校准子集 Top-1 准确率取最优，保证与阶段三兼容。
    """
    x, y = calibration["X"], calibration["Y"]
    channels = [spec.channels for spec in topology.layers]
    rng = np.random.default_rng(int(seed) + 9973)
    best_masks: Dict[float, Dict[str, np.ndarray]] = {}
    for ratio in sorted({round(float(r), 6) for r in ratios}):
        if ratio <= 0.0:
            best_masks[ratio] = {name: np.ones(scores[name].size, dtype=bool)
                                 for name in topology.layer_names}
            continue
        best_acc, best_keep = -1.0, None
        for _ in range(max(1, int(candidates))):
            sampled = sample_layer_ratios(rng, channels, max_rate=min(0.95, max_rate),
                                          target_ratio=ratio)
            layer_ratios = dict(zip(topology.layer_names, sampled.tolist()))
            keep = build_masks_from_layer_ratios(scores, layer_ratios)
            pruned, _ = build_pruned_state(
                dict(model.state_dict()), scores, keep, topology,
                vectors=vectors if merge else None, merge=merge,
            )
            model.load_state_dict(pruned)
            acc = float(state_accuracy(model, pruned, x, y, device, batch_size))
            if acc > best_acc:
                best_acc, best_keep = acc, keep
        best_masks[ratio] = best_keep
    return best_masks


@torch.no_grad()
def adabn_tensor_from_bundle(bundle: dict, max_samples: int = 256) -> torch.Tensor:
    """从训练划分取无增强子集用于 AdaBN 重校准，避免与 held-out 校准集重叠。"""
    eval_dataset = bundle["eval_dataset"]
    train_indices = bundle["train_loader"].dataset.indices
    count = max(0, min(int(max_samples), len(train_indices)))
    return torch.stack([eval_dataset[int(i)][0] for i in train_indices[:count]])


@torch.no_grad()
def adabn_recalibrate(model: nn.Module, state_dict: dict,
                      adabn_x: torch.Tensor, device: torch.device,
                      batch_size: int = 128) -> dict:
    """EagleEye Adaptive-BN：在零掩码/合并后的状态上仅前向重估 BN running stats。"""
    if len(adabn_x) == 0:
        return state_dict
    model.load_state_dict(state_dict)
    model.train()
    for start in range(0, len(adabn_x), max(1, int(batch_size))):
        model(adabn_x[start:start + max(1, int(batch_size))].to(device))
    model.eval()
    return {key: value.detach().clone() for key, value in model.state_dict().items()}
