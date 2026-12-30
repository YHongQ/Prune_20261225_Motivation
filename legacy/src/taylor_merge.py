"""泰勒评分通道剪枝、同层最相似分支合并与跨模型空缺补齐插值。

所有剪枝后的模型均保持 AlexCifarNet 原始张量形状：被剪除的通道在生成层输出与
消费层输入上置零。这样不同模型剪除的通道编号可以不同，跨模型聚合时可按通道
可用性做“并集补齐”（二者皆有时插值、仅一者有时直接取该者、皆无时置零）。
"""
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .matching import activation_to_channel_vectors, cosine_similarity_matrix
from .model import IMPORTANCE_MODULES, PROBE_MODULES, SUPPORTED_LAYERS, build_configured_model

LAYER_ORDER = ("conv1", "conv2", "fc1", "fc2")
PRODUCER_WEIGHT = {
    "conv1": "features.0.weight",
    "conv2": "features.4.weight",
    "fc1": "classifier.0.weight",
    "fc2": "classifier.2.weight",
}
CONSUMER_WEIGHT = {
    "conv1": "features.4.weight",
    "conv2": "classifier.0.weight",
    "fc1": "classifier.2.weight",
    "fc2": "classifier.4.weight",
}
LAYER_CHANNELS = {"conv1": 64, "conv2": 64, "fc1": 384, "fc2": 192}


def _bias_key(weight_key: str) -> str:
    return weight_key[:-len(".weight")] + ".bias"


def channel_keep_mask(scores: np.ndarray, prune_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """按泰勒分数降序选取保留通道，返回 keep 掩码与降序排名（原通道编号）。"""
    scores = np.asarray(scores, dtype=np.float64)
    n = int(scores.size)
    remove = max(0, min(n - 1, int(round(n * float(prune_ratio)))))
    order = np.argsort(-scores, kind="mergesort").astype(np.int64)
    keep = np.ones(n, dtype=bool)
    if remove > 0:
        keep[order[n - remove:]] = False
    return keep, order


@torch.no_grad()
def extract_channel_statistics(state_dict: dict, calibration_x: torch.Tensor,
                               device: torch.device, model_cfg: dict = None,
                               batch_size: int = 128, spatial_pool: int = 4
                               ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """在同一批校准样本上提取两类逐通道统计量。

    返回 (probe_vectors, activation_abs)：
      - probe_vectors[layer]：[C, 样本数×空间点数]，取自 PROBE_MODULES（池化/LRN 后），
        用于同层通道间余弦相似度，寻找“最相似的同层通道”；
      - activation_abs[layer]：[C]，ReLU 激活 |a_c| 的校准集均值，用于按激活大小排序。
    """
    model = build_configured_model(model_cfg or {"name": "alexcifarnet", "num_classes": 10})
    model.load_state_dict(state_dict)
    model.to(device).eval()
    modules = dict(model.named_modules())
    probe_chunks = {name: [] for name in PROBE_MODULES}
    abs_sums = {name: torch.zeros(LAYER_CHANNELS[name], dtype=torch.float64)
                for name in IMPORTANCE_MODULES}
    handles = []

    def make_probe_hook(key):
        def hook(_m, _inp, out):
            probe_chunks[key].append(activation_to_channel_vectors(out, spatial_pool))
        return hook

    def make_abs_hook(key):
        def hook(_m, _inp, out):
            flat = out.detach().float().reshape(out.size(0), out.size(1), -1)
            abs_sums[key] += flat.abs().mean(dim=(0, 2)).double().cpu()
        return hook

    for key, module_name in PROBE_MODULES.items():
        handles.append(modules[module_name].register_forward_hook(make_probe_hook(key)))
    for key, module_name in IMPORTANCE_MODULES.items():
        handles.append(modules[module_name].register_forward_hook(make_abs_hook(key)))
    try:
        for start in range(0, len(calibration_x), batch_size):
            model(calibration_x[start:start + batch_size].to(device))
    finally:
        for handle in handles:
            handle.remove()

    vectors = {key: np.concatenate(parts, axis=1) for key, parts in probe_chunks.items()}
    activation_abs = {key: value.numpy().astype(np.float64) for key, value in abs_sums.items()}
    return vectors, activation_abs


def _merge_plan(vectors: Dict[str, np.ndarray], keep: Dict[str, np.ndarray]
                ) -> Dict[str, Dict[int, int]]:
    """为每层每个被剪通道寻找同层激活余弦相似度最高的保留通道。"""
    plan = {}
    for layer in LAYER_ORDER:
        vec = vectors[layer]
        sim = cosine_similarity_matrix(vec, vec)
        survivors = np.flatnonzero(keep[layer])
        donors = np.flatnonzero(~keep[layer])
        plan[layer] = {
            int(d): int(survivors[int(np.argmax(sim[d, survivors]))])
            for d in donors
        }
    return plan


def _merge_producer(weight: torch.Tensor, bias: Optional[torch.Tensor],
                    scores: np.ndarray, groups: Dict[int, list]):
    """按重要性评分加权平均接收分支与所有 donor 的生产层参数。"""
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


def _apply_transfer_and_zero(state: dict, layer: str,
                             plan: Optional[Dict[int, int]],
                             scores: np.ndarray, keep: np.ndarray):
    """顺序处理一层：合并→转移下游权重→将剪除通道置零。"""
    wkey = PRODUCER_WEIGHT[layer]
    bkey = _bias_key(wkey)
    ckey = CONSUMER_WEIGHT[layer]
    weight = state[wkey].clone()
    bias = state[bkey].clone() if bkey in state else None
    consumer_shape = tuple(state[ckey].shape)
    channels = int(keep.size)
    cw = state[ckey].reshape(consumer_shape[0], channels, -1).clone()

    if plan:
        groups: Dict[int, list] = {}
        for donor, recipient in plan.items():
            groups.setdefault(recipient, []).append(donor)
        weight, bias = _merge_producer(weight, bias, scores, groups)
        for donor, recipient in plan.items():
            cw[:, recipient, :] += cw[:, donor, :]

    mask = torch.as_tensor(keep, dtype=torch.bool, device=weight.device)
    weight[~mask] = 0.0
    if bias is not None:
        bias[~mask] = 0.0
    cw[:, ~mask, :] = 0.0

    state[wkey] = weight
    if bias is not None:
        state[bkey] = bias
    state[ckey] = cw.reshape(consumer_shape)


def _permute_layer(state: dict, layer: str, src_index: np.ndarray):
    """按 src_index[新槽位]=原通道编号，重排生成层输出与消费层输入。"""
    wkey = PRODUCER_WEIGHT[layer]
    bkey = _bias_key(wkey)
    ckey = CONSUMER_WEIGHT[layer]
    idx = torch.as_tensor(src_index, dtype=torch.long, device=state[wkey].device)
    state[wkey] = state[wkey].index_select(0, idx)
    if bkey in state:
        state[bkey] = state[bkey].index_select(0, idx)
    channels = int(src_index.size)
    cw = state[ckey]
    cw_shape = tuple(cw.shape)
    cw = cw.reshape(cw_shape[0], channels, -1).index_select(1, idx)
    state[ckey] = cw.reshape(cw_shape)


def build_pruned_state(state_dict: dict, scores: Dict[str, np.ndarray],
                       prune_ratio: float, vectors: Dict[str, np.ndarray] = None,
                       activation_abs: Dict[str, np.ndarray] = None,
                       merge: bool = False,
                       sort_by: Optional[str] = None) -> Tuple[dict, dict]:
    """生成保持原形状的全精度剪枝/合并/排序模型状态字典。

    - merge=False：直接置零低分通道（direct_prune）；
    - merge=True：按激活余弦相似度把低分通道合并到同层最相似保留通道，
      生产层参数按泰勒重要性打分加权平均，下游权重贡献累加到接收通道；
    - sort_by='activation'：保留通道按 ReLU 激活 |a_c| 降序重排到前 K 个槽位；
    - sort_by='score'：保留通道按泰勒分数降序重排到前 K 个槽位。
    """
    out = {key: value.detach().clone() for key, value in state_dict.items()}
    keep = {}
    orders = {}
    for layer in LAYER_ORDER:
        keep[layer], orders[layer] = channel_keep_mask(scores[layer], prune_ratio)
    plan = {}
    if merge:
        if vectors is None:
            raise ValueError("merge=True 需要提供校准集通道激活 vectors。")
        plan = _merge_plan(vectors, keep)
    for layer in LAYER_ORDER:
        _apply_transfer_and_zero(
            out, layer, plan.get(layer, {}), scores[layer], keep[layer]
        )

    if sort_by is not None:
        criterion = {
            "activation": activation_abs,
            "score": scores,
        }.get(sort_by)
        if criterion is None:
            raise ValueError(f"Unknown sort_by {sort_by!r}.")
        for layer in LAYER_ORDER:
            rank_values = criterion[layer]
            survivors = np.flatnonzero(keep[layer])
            removed = np.flatnonzero(~keep[layer])
            survivors = survivors[np.argsort(-rank_values[survivors], kind="mergesort")]
            src_index = np.concatenate([survivors, removed]).astype(np.int64)
            _permute_layer(out, layer, src_index)
            keep[layer] = keep[layer][src_index]
            orders[layer] = orders[layer][src_index]  # 仅诊断用（槽位顺序）

    return out, {"keep": keep, "merge_plan": plan, "score_orders": orders}


def _channel_availability(keep: Dict[str, np.ndarray], weight_key: str,
                          shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    """构造与权重张量形状可广播的布尔可用性掩码（1=该通道在模型中存在）。"""
    ones = lambda n: torch.ones(n, dtype=torch.bool, device=device)
    c1 = torch.as_tensor(keep["conv1"], dtype=torch.bool, device=device)
    c2 = torch.as_tensor(keep["conv2"], dtype=torch.bool, device=device)
    f1 = torch.as_tensor(keep["fc1"], dtype=torch.bool, device=device)
    f2 = torch.as_tensor(keep["fc2"], dtype=torch.bool, device=device)
    def dim_mask(mask: torch.Tensor, dim: int, ndim: int) -> torch.Tensor:
        view_shape = [1] * ndim
        view_shape[dim] = int(mask.numel())
        return mask.reshape(view_shape)

    ndim = len(shape)
    if weight_key == "features.0.weight":
        return dim_mask(c1, 0, ndim) & dim_mask(ones(shape[1]), 1, ndim)
    if weight_key == "features.0.bias":
        return c1
    if weight_key == "features.4.weight":
        return dim_mask(c2, 0, ndim) & dim_mask(c1, 1, ndim)
    if weight_key == "features.4.bias":
        return c2
    if weight_key == "classifier.0.weight":
        return dim_mask(f1, 0, ndim) & dim_mask(
            torch.repeat_interleave(c2, shape[1] // c2.numel()), 1, ndim
        )
    if weight_key == "classifier.0.bias":
        return f1
    if weight_key == "classifier.2.weight":
        return dim_mask(f2, 0, ndim) & dim_mask(f1, 1, ndim)
    if weight_key == "classifier.2.bias":
        return f2
    if weight_key == "classifier.4.weight":
        return dim_mask(ones(shape[0]), 0, ndim) & dim_mask(f2, 1, ndim)
    if weight_key == "classifier.4.bias":
        return ones(shape[0])
    return torch.ones(shape, dtype=torch.bool, device=device)


def union_interpolate_state_dicts(sd_a: dict, sd_b: dict,
                                  keep_a: Dict[str, np.ndarray],
                                  keep_b: Dict[str, np.ndarray],
                                  alpha: float) -> dict:
    """跨模型并集补齐插值：二者都有→线性插值；仅一者有→直接取该者；皆无→0。"""
    alpha = float(alpha)
    out = {}
    for key, va in sd_a.items():
        vb = sd_b[key]
        if not torch.is_floating_point(va):
            out[key] = va.detach().clone()
            continue
        va = va.detach().float()
        vb = vb.detach().float()
        ma = _channel_availability(keep_a, key, tuple(va.shape), va.device)
        mb = _channel_availability(keep_b, key, tuple(vb.shape), vb.device)
        both = ma & mb
        only_a = ma & ~mb
        only_b = mb & ~ma
        interpolated = alpha * va + (1.0 - alpha) * vb
        out[key] = torch.where(
            both, interpolated,
            torch.where(only_a, va, torch.where(only_b, vb, torch.zeros_like(va)))
        )
    return out
