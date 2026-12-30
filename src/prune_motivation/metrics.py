"""插值网格、准确率/屏障计算与跨全部模型对的统计汇总。"""
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .io import ratio_tag


def alpha_grid(interior_steps: int = 15, low: float = 0.0,
               high: float = 1.0) -> List[float]:
    """返回 [0, 内部 15 点, 1] 共 interior_steps + 2 个插值系数。"""
    steps = max(1, int(interior_steps))
    lo, hi = float(low), float(high)
    interior = [lo + (hi - lo) * k / (steps + 1) for k in range(1, steps + 1)]
    return [lo] + interior + [hi]


def alpha_key(alpha: float) -> str:
    return f"{float(alpha):.6f}"


def barrier_value(acc: float, alpha: float, acc_a: float, acc_b: float) -> float:
    """相对于端点线性基线的最大相对下降比例（裁剪到 [0, 1]）。

    baseline(alpha) = alpha * acc_A + (1 - alpha) * acc_B，alpha=1 对应模型 A。
    """
    baseline = float(alpha) * float(acc_a) + (1.0 - float(alpha)) * float(acc_b)
    if baseline <= 1e-12:
        return 0.0
    return float(np.clip(1.0 - float(acc) / baseline, 0.0, 1.0))


def condition_variant(ratio: float, condition: str) -> str:
    """将 (剪枝率, 条件) 映射到阶段二产物 variant 名称。

    剪枝率 0 时 discard / merge 与 baseline 完全等价，统一复用 baseline 状态。
    """
    if condition == "baseline" or float(ratio) == 0.0:
        return f"{ratio_tag(0.0)}_baseline"
    return f"{ratio_tag(ratio)}_{condition}"


@torch.no_grad()
def state_accuracy(model, state_dict: dict, x: torch.Tensor, y: torch.Tensor,
                   device: torch.device, batch_size: int = 512) -> float:
    """在给定张量上一次性评估某个 state_dict 的分类准确率。"""
    model.load_state_dict(state_dict)
    model.to(device).eval()
    batch_size = max(1, int(batch_size))
    correct = total = 0
    for start in range(0, len(x), batch_size):
        images = x[start:start + batch_size].to(device, non_blocking=True)
        labels = y[start:start + batch_size].to(device, non_blocking=True)
        logits = model(images)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.numel())
    return correct / max(total, 1)


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "count": 0}
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "count": int(arr.size)}


def build_pair_record(seed_a: int, seed_b: int, acc_a: float, acc_b: float,
                      alphas: Sequence[float],
                      interior_acc: Dict[str, float]) -> dict:
    """基于端点与内部插值准确率构造一对模型的逐 α 曲线及屏障摘要。"""
    per_alpha = {}
    for alpha in alphas:
        key = alpha_key(alpha)
        if alpha <= 0.0:
            acc = float(acc_b)
        elif alpha >= 1.0:
            acc = float(acc_a)
        else:
            acc = float(interior_acc[key])
        per_alpha[key] = {
            "alpha": float(alpha),
            "acc": acc,
            "baseline": float(alpha) * float(acc_a) + (1.0 - float(alpha)) * float(acc_b),
            "barrier": barrier_value(acc, alpha, acc_a, acc_b),
        }
    interior_items = [(item["alpha"], item["acc"], item["barrier"])
                      for item in per_alpha.values()
                      if 0.0 < item["alpha"] < 1.0]
    min_alpha, min_acc, _ = min(interior_items, key=lambda item: item[1])
    max_alpha, _, max_barrier = max(interior_items, key=lambda item: item[2])
    return {
        "seed_a": int(seed_a),
        "seed_b": int(seed_b),
        "acc_a": float(acc_a),
        "acc_b": float(acc_b),
        "endpoint_mean": 0.5 * (float(acc_a) + float(acc_b)),
        "min_interior_acc": float(min_acc),
        "min_interior_alpha": float(min_alpha),
        "max_barrier": float(max_barrier),
        "max_barrier_alpha": float(max_alpha),
        "per_alpha": per_alpha,
    }


def summarize_condition(ratio: float, condition: str, pair_records: List[dict],
                        baseline_stats: Optional[dict] = None) -> dict:
    """跨全部模型对汇总端点/最低插值准确率/最大屏障的均值与标准差。"""
    endpoints = [0.5 * (r["acc_a"] + r["acc_b"]) for r in pair_records]
    mins = [r["min_interior_acc"] for r in pair_records]
    barriers = [r["max_barrier"] for r in pair_records]
    row = {
        "prune_ratio": float(ratio),
        "condition": condition,
        "num_pairs": len(pair_records),
        "endpoint_mean": mean_std(endpoints)["mean"],
        "endpoint_std": mean_std(endpoints)["std"],
        "min_interior_acc_mean": mean_std(mins)["mean"],
        "min_interior_acc_std": mean_std(mins)["std"],
        "min_interior_alpha_mean": float(np.mean([r["min_interior_alpha"]
                                                  for r in pair_records])),
        "max_barrier_mean": mean_std(barriers)["mean"],
        "max_barrier_std": mean_std(barriers)["std"],
        "max_barrier_alpha_mean": float(np.mean([r["max_barrier_alpha"]
                                                 for r in pair_records])),
    }
    if baseline_stats is not None:
        row["endpoint_delta_vs_baseline"] = row["endpoint_mean"] - baseline_stats["endpoint_mean"]
        row["min_interior_acc_delta_vs_baseline"] = (
            row["min_interior_acc_mean"] - baseline_stats["min_interior_acc_mean"]
        )
        row["max_barrier_delta_vs_baseline"] = (
            row["max_barrier_mean"] - baseline_stats["max_barrier_mean"]
        )
    else:
        row["endpoint_delta_vs_baseline"] = 0.0
        row["min_interior_acc_delta_vs_baseline"] = 0.0
        row["max_barrier_delta_vs_baseline"] = 0.0
    return row


def seed_pairs(seeds: Sequence[int]) -> List[tuple]:
    return list(combinations(list(seeds), 2))
