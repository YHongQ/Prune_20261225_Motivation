"""按剪枝评分独立排序通道，并对比未排序/排序后的特征相似度。

本模块只做评分与分析，不修改或剪枝模型结构。
"""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import spearmanr

from .matching import hungarian_match
from .utils import write_csv


def rank_channels_descending(scores: np.ndarray):
    """按剪枝评分从高到低排序，返回 (order, rank_of_channel, sorted_scores)。

    同分时按原始通道编号升序打破平局，保证结果可复现。
    order[k] 表示排名第 k（从 0 开始）的原始通道编号。
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = np.lexsort((np.arange(values.size), -values))
    ranks = np.empty(values.size, dtype=np.int64)
    ranks[order] = np.arange(values.size)
    return order, ranks, values[order]


def alignment_statistics(similarity: np.ndarray,
                         indices_a: Optional[np.ndarray] = None,
                         indices_b: Optional[np.ndarray] = None,
                         top_fraction: float = 0.2) -> Dict[str, float]:
    """统计一组对齐通道对的余弦相似度。

    indices_a / indices_b 按对齐顺序给出（例如按评分从高到低）；
    都为 None 时表示按原始通道编号 i <-> i 对齐。
    """
    matrix = np.asarray(similarity, dtype=np.float64)
    n = matrix.shape[0]
    if indices_a is None and indices_b is None:
        indices_a = np.arange(n)
        indices_b = np.arange(n)
    else:
        indices_a = np.asarray(indices_a, dtype=np.int64)
        indices_b = np.asarray(indices_b, dtype=np.int64)
    aligned = matrix[indices_a, indices_b]
    k = max(1, min(n, int(round(n * top_fraction))))
    matrix_mean = float(np.mean(matrix))
    return {
        "num_channels": n,
        "mean_cosine": float(np.mean(aligned)),
        "std_cosine": float(np.std(aligned)),
        "median_cosine": float(np.median(aligned)),
        "min_cosine": float(np.min(aligned)),
        "max_cosine": float(np.max(aligned)),
        "first20pct_mean_cosine": float(np.mean(aligned[:k])),
        "last20pct_mean_cosine": float(np.mean(aligned[-k:])),
        "matrix_mean_cosine": matrix_mean,
        "above_matrix_mean_fraction": float(np.mean(aligned > matrix_mean)),
        "aligned_cosines": aligned,
    }


def compare_rankings(similarity: np.ndarray,
                     scores_a: np.ndarray,
                     scores_b: np.ndarray,
                     top_fraction: float = 0.2) -> Dict[str, object]:
    """一次比较：未排序对齐、按评分独立排序对齐、匈牙利匹配上界参考。"""
    matrix = np.asarray(similarity, dtype=np.float64)
    n = matrix.shape[0]
    scores_a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    scores_b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    if scores_a.size != n or scores_b.size != n:
        raise ValueError("Scores and similarity matrix have inconsistent channel counts.")

    order_a, rank_a, sorted_a = rank_channels_descending(scores_a)
    order_b, rank_b, sorted_b = rank_channels_descending(scores_b)
    unsorted = alignment_statistics(matrix, top_fraction=top_fraction)
    sorted_stats = alignment_statistics(matrix, order_a, order_b, top_fraction=top_fraction)
    hungarian_mapping = hungarian_match(matrix)
    hungarian = alignment_statistics(
        matrix, np.arange(n), hungarian_mapping, top_fraction=top_fraction
    )
    same_index_corr = spearmanr(scores_a, scores_b).statistic
    gain = sorted_stats["mean_cosine"] - unsorted["mean_cosine"]
    gain_ratio = gain / max(abs(unsorted["mean_cosine"]), 1e-12)
    return {
        "num_channels": n,
        "unsorted": unsorted,
        "sorted": sorted_stats,
        "hungarian": hungarian,
        "order_a": order_a,
        "order_b": order_b,
        "rank_a": rank_a,
        "rank_b": rank_b,
        "sorted_scores_a": sorted_a,
        "sorted_scores_b": sorted_b,
        "unsorted_cosines": unsorted["aligned_cosines"],
        "sorted_cosines": sorted_stats["aligned_cosines"],
        "hungarian_mapping": hungarian_mapping,
        "same_index_score_spearman": float(same_index_corr) if np.isfinite(same_index_corr) else 0.0,
        "sorted_minus_unsorted": float(gain),
        "sorted_gain_ratio": float(gain_ratio),
    }


def format_stats_line(stats: Dict[str, float]) -> str:
    return (
        f"  均值={stats['mean_cosine']:.6f}  标准差={stats['std_cosine']:.6f}  "
        f"中位数={stats['median_cosine']:.6f}  最小={stats['min_cosine']:.6f}  "
        f"最大={stats['max_cosine']:.6f}\n"
        f"  前20%位置均值={stats['first20pct_mean_cosine']:.6f}  "
        f"后20%位置均值={stats['last20pct_mean_cosine']:.6f}  "
        f"高于整阵均值的比例={stats['above_matrix_mean_fraction']:.4f}  "
        f"(相似度矩阵整体均值={stats['matrix_mean_cosine']:.6f})"
    )


def format_detail_report(record: Dict[str, object]) -> str:
    """生成单个模型对/层/评分算法的逐排名明细文本。"""
    comparison = record["comparison"]
    order_a = comparison["order_a"]
    order_b = comparison["order_b"]
    sorted_a = comparison["sorted_scores_a"]
    sorted_b = comparison["sorted_scores_b"]
    sorted_cos = comparison["sorted_cosines"]
    unsorted_cos = comparison["unsorted_cosines"]
    n = comparison["num_channels"]
    lines = [
        f"模型对: seed {record['seed_a']} vs seed {record['seed_b']}  |  "
        f"层: {record['layer']}  |  评分算法: {record['method']}",
        "排序: 各模型独立按剪枝评分从高到低排列（同分按原通道编号升序）",
        "",
        f"{'rank':>5} | {'A原编号':>7} | {'A得分':>12} | {'B原编号':>7} | {'B得分':>12} | "
        f"{'排序对齐余弦':>12} | {'未排序A同位余弦':>14} | {'未排序B同位余弦':>14}",
        "-" * 104,
    ]
    for k in range(n):
        a_idx = int(order_a[k])
        b_idx = int(order_b[k])
        lines.append(
            f"{k:>5} | {a_idx:>7} | {sorted_a[k]:>12.6f} | {b_idx:>7} | {sorted_b[k]:>12.6f} | "
            f"{sorted_cos[k]:>12.6f} | {unsorted_cos[a_idx]:>14.6f} | {unsorted_cos[b_idx]:>14.6f}"
        )
    return "\n".join(lines) + "\n"


def write_reports(output_dir: str, records: List[Dict[str, object]],
                  context_lines: List[str]) -> Dict[str, str]:
    """写出主 txt 报告、逐排名明细 txt 与汇总 CSV。"""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    details_dir = root / "details"
    details_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "=" * 96,
        "实验一：独立训练模型的剪枝评分排序与特征相似度对比报告（只评分，不剪枝）",
        "=" * 96,
        "",
    ]
    lines.extend(context_lines)
    lines.extend([
        "",
        "说明：",
        "  1. 每个模型独立初始化、独立训练；训练完成后仅计算每层通道/神经元的剪枝评分，不做任何物理剪枝。",
        "  2. 特征相似度 = 同一组可视化样本上两个通道激活特征向量的余弦相似度。",
        "  3. 未排序：模型 A 的原始通道 i 直接对齐模型 B 的原始通道 i（即对角线 S[i, i]）。",
        "  4. 已排序：两模型各自按剪枝评分从高到低独立排序后，第 k 名对齐第 k 名（即 S[orderA[k], orderB[k]]）。",
        "  5. 匈牙利匹配：全局一对一最大总相似度匹配，仅作为独立排序可达成程度的上界参考。",
        "  6. 已排序时“前20%位置/后20%位置”对应高评分/低评分通道的平均相似度。",
        "",
        "=" * 96,
        "汇总对比表（均值越高说明该对齐方式下对应通道特征越相似）",
        "=" * 96,
        f"{'模型对':>14} | {'层':>6} | {'评分算法':>12} | {'通道数':>6} | "
        f"{'未排序均值':>12} | {'排序均值':>12} | {'差值':>11} | {'相对提升':>10} | "
        f"{'匈牙利均值':>12} | {'同索引评分Spearman':>16}",
        "-" * 134,
    ])
    summary_rows = []
    for record in records:
        cmp = record["comparison"]
        u = cmp["unsorted"]
        s = cmp["sorted"]
        h = cmp["hungarian"]
        pair = f"{record['seed_a']}_vs_{record['seed_b']}"
        lines.append(
            f"{pair:>14} | {record['layer']:>6} | {record['method']:>12} | {cmp['num_channels']:>6} | "
            f"{u['mean_cosine']:>12.6f} | {s['mean_cosine']:>12.6f} | "
            f"{cmp['sorted_minus_unsorted']:>+11.6f} | {cmp['sorted_gain_ratio']:>+9.2%} | "
            f"{h['mean_cosine']:>12.6f} | {cmp['same_index_score_spearman']:>+16.6f}"
        )
        summary_rows.append({
            "seed_a": record["seed_a"],
            "seed_b": record["seed_b"],
            "layer": record["layer"],
            "method": record["method"],
            "num_channels": cmp["num_channels"],
            "unsorted_mean_cosine": u["mean_cosine"],
            "unsorted_std_cosine": u["std_cosine"],
            "unsorted_first20pct_cosine": u["first20pct_mean_cosine"],
            "unsorted_last20pct_cosine": u["last20pct_mean_cosine"],
            "sorted_mean_cosine": s["mean_cosine"],
            "sorted_std_cosine": s["std_cosine"],
            "sorted_first20pct_cosine": s["first20pct_mean_cosine"],
            "sorted_last20pct_cosine": s["last20pct_mean_cosine"],
            "sorted_minus_unsorted": cmp["sorted_minus_unsorted"],
            "sorted_gain_ratio": cmp["sorted_gain_ratio"],
            "hungarian_mean_cosine": h["mean_cosine"],
            "same_index_score_spearman": cmp["same_index_score_spearman"],
        })
        detail_name = f"{pair}_{record['layer']}_{record['method']}.txt"
        (details_dir / detail_name).write_text(
            format_detail_report(record), encoding="utf-8"
        )

    lines.extend(["", "=" * 96, "逐项统计明细", "=" * 96])
    for record in records:
        cmp = record["comparison"]
        detail_name = f"{record['seed_a']}_vs_{record['seed_b']}_{record['layer']}_{record['method']}.txt"
        lines.extend([
            "",
            f"[seed {record['seed_a']} vs seed {record['seed_b']}] "
            f"层={record['layer']}  评分算法={record['method']}  "
            f"通道数={cmp['num_channels']}",
            "  未排序（原始编号 i 对 i）:",
            format_stats_line(cmp["unsorted"]),
            "  按剪枝评分独立排序（第 k 名对第 k 名）:",
            format_stats_line(cmp["sorted"]),
            "  匈牙利匹配（上界参考）:",
            format_stats_line(cmp["hungarian"]),
            f"  排序 - 未排序 = {cmp['sorted_minus_unsorted']:+.6f} "
            f"({cmp['sorted_gain_ratio']:+.2%})；"
            f"同索引评分 Spearman = {cmp['same_index_score_spearman']:+.6f}",
            f"  逐排名明细见: details/{detail_name}",
        ])
    lines.append("")
    report_path = root / "rank_similarity_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    write_csv(str(root / "rank_similarity_summary.csv"), summary_rows)
    return {
        "report": str(report_path),
        "summary_csv": str(root / "rank_similarity_summary.csv"),
        "details_dir": str(details_dir),
    }
