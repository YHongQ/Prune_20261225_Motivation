"""拓扑驱动的通道剪枝、同层相似分支合并与异质掩码并集插值。

所有剪枝后的权重张量均保持原始形状：被剪通道在自身生产层输出与下游消费层输入
对应位置置零。因此不同随机种子可以拥有各自独立的保留掩码，跨模型聚合时按通道
可用性执行并集规则：二者皆有→线性插值；仅一者有→直接取该者；二者皆无→全补 0。
"""
from collections import OrderedDict
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .registry import ModelTopology
from .scoring import _capture_probe_hooks


def activation_to_channel_vectors(activation: torch.Tensor,
                                  spatial_pool: int = 4) -> np.ndarray:
    """将 [N, C, H, W] 或 [N, C] 激活转为 [C, 观测数] 通道特征向量。"""
    activation = activation.detach().float()
    if activation.ndim == 4:
        if spatial_pool and spatial_pool > 0:
            activation = F.adaptive_avg_pool2d(
                activation, output_size=(spatial_pool, spatial_pool)
            )
        vectors = activation.permute(1, 0, 2, 3).reshape(activation.size(1), -1)
    else:
        vectors = activation.transpose(0, 1).reshape(activation.size(1), -1)
    return vectors.cpu().numpy()


def cosine_similarity_matrix(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
    a = np.asarray(vectors_a, dtype=np.float64)
    b = np.asarray(vectors_b, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def channel_keep_mask(scores: np.ndarray, prune_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """按重要性分数降序保留通道，返回 (keep 布尔掩码, 降序排名原编号)。"""
    scores = np.asarray(scores, dtype=np.float64)
    n = int(scores.size)
    remove = max(0, min(n - 1, int(round(n * float(prune_ratio)))))
    order = np.argsort(-scores, kind="mergesort").astype(np.int64)
    keep = np.ones(n, dtype=bool)
    if remove > 0:
        keep[order[n - remove:]] = False
    return keep, order


def build_masks(scores: Dict[str, np.ndarray], prune_ratios: List[float],
                topology: ModelTopology) -> Dict[float, Dict[str, np.ndarray]]:
    """按每个剪枝率、每层独立计算保留掩码（逐种子调用，掩码不共享）。"""
    names = topology.layer_names
    masks: Dict[float, Dict[str, np.ndarray]] = {}
    for ratio in prune_ratios:
        ratio = float(ratio)
        masks[ratio] = {name: channel_keep_mask(scores[name], ratio)[0]
                        for name in names}
    return masks


@torch.no_grad()
def extract_probe_vectors(model, calibration_x: torch.Tensor, topology: ModelTopology,
                          device: torch.device, batch_size: int = 128,
                          spatial_pool: int = 4) -> Dict[str, np.ndarray]:
    """在同一批校准样本上提取各层 probe 模块的通道激活向量，用于同层相似度。"""
    captures, handles = _capture_probe_hooks(model, topology)
    chunks = {name: [] for name in topology.layer_names}
    try:
        for start in range(0, len(calibration_x), max(1, int(batch_size))):
            captures.clear()
            model(calibration_x[start:start + max(1, int(batch_size))].to(device))
            for name in topology.layer_names:
                chunks[name].append(
                    activation_to_channel_vectors(captures[name], spatial_pool)
                )
    finally:
        for handle in handles:
            handle.remove()
    return {name: np.concatenate(parts, axis=1) for name, parts in chunks.items()}


def compute_merge_plan(vectors: Dict[str, np.ndarray],
                       keep: Dict[str, np.ndarray],
                       topology: ModelTopology) -> Dict[str, Dict[int, int]]:
    """为每层每个被剪通道寻找同层激活余弦相似度最高的保留通道。"""
    plan: Dict[str, Dict[int, int]] = {}
    for name in topology.layer_names:
        vec = vectors[name]
        sim = cosine_similarity_matrix(vec, vec)
        survivors = np.flatnonzero(keep[name])
        donors = np.flatnonzero(~keep[name])
        if survivors.size == 0:
            raise ValueError(f"层 {name} 没有保留通道，无法进行相似分支合并。")
        plan[name] = {
            int(d): int(survivors[int(np.argmax(sim[d, survivors]))])
            for d in donors
        }
    return plan


def _merge_producer(weight: torch.Tensor, bias: Optional[torch.Tensor],
                    scores: np.ndarray, groups: Dict[int, list]):
    """按重要性评分加权平均接收分支与各 donor 的生产层参数。"""
    out_w = weight.clone()
    out_b = bias.clone() if bias is not None else None
    for recipient, donors in groups.items():
        indices = [recipient] + list(donors)
        importance = np.asarray(
            [max(float(scores[idx]), 0.0) for idx in indices], dtype=np.float64
        )
        if importance.sum() <= 1e-12:
            importance[:] = 1.0
        importance /= importance.sum()
        merged_w = torch.zeros_like(weight[recipient])
        merged_b = torch.zeros_like(bias[recipient]) if bias is not None else None
        for idx, coeff in zip(indices, importance):
            merged_w = merged_w + weight[idx] * float(coeff)
            if merged_b is not None:
                merged_b = merged_b + bias[idx] * float(coeff)
        out_w[recipient] = merged_w
        if out_b is not None:
            out_b[recipient] = merged_b
    return out_w, out_b


def _apply_layer(state: dict, spec, plan: Optional[Dict[int, int]],
                 scores: np.ndarray, keep: np.ndarray) -> None:
    """处理一个拓扑层：加权合并→累加各消费层贡献→将剪除通道置零。

    支持残差 stage 的多生产权重、多消费权重与 BN affine 分组；
    所有张量均保持原始形状，确保不同种子掩码可直接并集聚合。
    """
    channels = int(spec.channels)
    mask = torch.as_tensor(keep, dtype=torch.bool, device=state[spec.weight_key].device)
    groups: Dict[int, list] = {}
    if plan:
        for donor, recipient in plan.items():
            groups.setdefault(recipient, []).append(donor)

    for key in spec.producer_keys:
        weight = state[key].clone()
        bias_key = key[:-len(".weight")] + ".bias" if key.endswith(".weight") else None
        bias = state[bias_key].clone() if bias_key and bias_key in state else None
        if plan:
            weight, bias = _merge_producer(weight, bias, scores, groups)
        weight[~mask] = 0.0
        state[key] = weight
        if bias is not None:
            bias[~mask] = 0.0
            state[bias_key] = bias

    for key in spec.affine_keys:
        tensor = state[key].clone()
        tensor[~mask] = 0.0
        state[key] = tensor

    for ckey, declared_block in spec.consumer_entries:
        consumer_shape = tuple(state[ckey].shape)
        if int(consumer_shape[1]) != channels * int(declared_block):
            raise ValueError(
                f"消费层 {ckey} 的 dim1={consumer_shape[1]} 与 "
                f"层 {spec.name} 的 {channels} 通道 × {declared_block} 分块不匹配。"
            )
        # 卷积消费层尾部还有 kernel 空间维度，故用 -1 吸收后续所有维度
        cw = state[ckey].reshape(consumer_shape[0], channels, -1).clone()
        if plan:
            for donor, recipient in plan.items():
                cw[:, recipient, :] += cw[:, donor, :]
        cw[:, ~mask, :] = 0.0
        state[ckey] = cw.reshape(consumer_shape)


def build_pruned_state(state_dict: dict, scores: Dict[str, np.ndarray],
                       keep: Dict[str, np.ndarray], topology: ModelTopology,
                       vectors: Optional[Dict[str, np.ndarray]] = None,
                       merge: bool = False) -> Tuple[dict, dict]:
    """生成保持原形状的全精度剪枝/相似合并状态字典。

    - merge=False：直接置零低分通道（剪枝丢弃）；
    - merge=True：按激活余弦相似度将低分通道合并到同层最相似保留通道，
      生产层参数按重要性打分加权平均，消费层贡献累加到接收通道。
    """
    out = {key: value.detach().clone() for key, value in state_dict.items()}
    plan: Dict[str, Dict[int, int]] = {}
    if merge:
        if vectors is None:
            raise ValueError("merge=True 需要提供校准集通道激活 vectors。")
        plan = compute_merge_plan(vectors, keep, topology)
    for spec in topology.layers:
        _apply_layer(
            out, spec, plan.get(spec.name, {}),
            np.asarray(scores[spec.name], dtype=np.float64),
            np.asarray(keep[spec.name], dtype=bool),
        )
    return out, {"keep": keep, "merge_plan": plan}


def union_interpolate_state_dicts(sd_a: dict, sd_b: dict,
                                  keep_a: Dict[str, np.ndarray],
                                  keep_b: Dict[str, np.ndarray],
                                  alpha: float,
                                  topology: ModelTopology) -> dict:
    """异质掩码并集补齐插值：二者皆有→插值；仅一者有→取该者；皆无→全补 0。"""
    alpha = float(alpha)
    out = OrderedDict()
    for key, value_a in sd_a.items():
        value_b = sd_b[key]
        if not torch.is_floating_point(value_a):
            out[key] = value_a.detach().clone()
            continue
        va = value_a.detach().float()
        vb = value_b.detach().float()
        ma = topology.availability_mask(keep_a, key, tuple(va.shape), va.device)
        mb = topology.availability_mask(keep_b, key, tuple(vb.shape), vb.device)
        both = ma & mb
        only_a = ma & ~mb
        only_b = mb & ~ma
        interpolated = alpha * va + (1.0 - alpha) * vb
        out[key] = torch.where(
            both, interpolated,
            torch.where(only_a, va, torch.where(only_b, vb, torch.zeros_like(va))),
        )
    return out


def mask_overlap_stats(keep_a: Dict[str, np.ndarray],
                       keep_b: Dict[str, np.ndarray],
                       topology: ModelTopology) -> dict:
    """统计两个逐种子独立掩码的重合/异质/双空缺通道数。"""
    per_layer = {}
    total = {"both": 0, "only_a": 0, "only_b": 0, "xor": 0, "none": 0, "channels": 0}
    for name in topology.layer_names:
        ma = np.asarray(keep_a[name], dtype=bool)
        mb = np.asarray(keep_b[name], dtype=bool)
        both = int(np.count_nonzero(ma & mb))
        only_a = int(np.count_nonzero(ma & ~mb))
        only_b = int(np.count_nonzero(~ma & mb))
        none = int(np.count_nonzero(~ma & ~mb))
        row = {"both": both, "only_a": only_a, "only_b": only_b,
               "xor": only_a + only_b, "none": none, "channels": int(ma.size)}
        per_layer[name] = row
        for key in total:
            total[key] += row[key]
    return {"per_layer": per_layer, "total": total}


def pairwise_overlap_rows(keeps: Dict[int, Dict[str, np.ndarray]],
                          topology: ModelTopology) -> List[dict]:
    """生成所有种子对的掩码重合统计行，可直接写入 mask_overlap.csv。"""
    rows = []
    for seed_a, seed_b in combinations(sorted(keeps), 2):
        stats = mask_overlap_stats(keeps[seed_a], keeps[seed_b], topology)["total"]
        rows.append({"seed_a": seed_a, "seed_b": seed_b, **stats})
    return rows
