from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _channel_label(channel_id: int, score: float) -> str:
    return f"#{int(channel_id)}\n{score:.4f}"


def plot_channel_atlas(channel_features, order, scores, path: str, title: str,
                       channels_per_row: int = 16, cmap: str = "magma"):
    """按剪枝评分从高到低绘制单个模型的通道特征图，并标注原通道编号与得分。

    channel_features: 长度为通道数的序列；卷积层为 [H, W] 特征图，
    全连接层为 [样本数] 激活向量或标量均值。
    order: 排名顺序（第 k 项为原始通道编号）；scores: 按原始通道编号索引的评分。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    features = list(channel_features)
    n = len(features)
    cols = max(1, min(int(channels_per_row), n))
    rows = (n + cols - 1) // cols
    tile_w = 1.35
    tile_h = 1.85
    fig, axes = plt.subplots(
        rows, cols, figsize=(max(10.0, cols * tile_w), max(3.0, rows * tile_h)),
        squeeze=False,
    )
    flat_axes = axes.ravel()
    # 卷积特征图使用统一的色彩范围，便于跨通道比较激活强度。
    array_features = []
    for channel_id in order:
        item = np.asarray(features[int(channel_id)], dtype=np.float64)
        if item.ndim == 0:
            item = np.asarray([float(item)])
        array_features.append(item)
    vmin = min(float(np.min(item)) for item in array_features)
    vmax = max(float(np.max(item)) for item in array_features)
    if vmax <= vmin:
        vmax = vmin + 1e-6

    for rank, channel_id in enumerate(order):
        channel_id = int(channel_id)
        ax = flat_axes[rank]
        item = array_features[rank]
        if item.ndim == 1:
            display = item.reshape(1, -1)
            ax.imshow(display, aspect="auto", interpolation="nearest",
                      cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.imshow(item, aspect="auto", interpolation="nearest",
                      cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"r{rank}  #{channel_id}\nscore={scores[channel_id]:.4f}",
                     fontsize=6.5, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in flat_axes[n:]:
        ax.set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ordered_similarity(similarity, row_order, row_scores, col_order, col_scores,
                            path: str, title: str, xlabel: str, ylabel: str,
                            max_tick_labels: int = 64):
    """按给定通道顺序重排相似度矩阵，并在坐标轴上标注通道编号与得分。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(similarity, dtype=np.float64)
    row_order = np.asarray(row_order, dtype=np.int64)
    col_order = np.asarray(col_order, dtype=np.int64)
    row_scores = np.asarray(row_scores, dtype=np.float64)
    col_scores = np.asarray(col_scores, dtype=np.float64)
    reordered = matrix[np.ix_(row_order, col_order)]
    n_rows, n_cols = reordered.shape
    fig, ax = plt.subplots(figsize=(max(7.0, n_cols * 0.16), max(6.0, n_rows * 0.16)))
    image = ax.imshow(reordered, aspect="auto", interpolation="nearest",
                      cmap="viridis", vmin=0.0, vmax=1.0)
    row_step = max(1, int(np.ceil(n_rows / max_tick_labels)))
    col_step = max(1, int(np.ceil(n_cols / max_tick_labels)))
    ax.set_yticks(np.arange(0, n_rows, row_step))
    ax.set_yticklabels([
        _channel_label(row_order[i], row_scores[row_order[i]])
        for i in range(0, n_rows, row_step)
    ], fontsize=5.5)
    ax.set_xticks(np.arange(0, n_cols, col_step))
    ax.set_xticklabels([
        _channel_label(col_order[j], col_scores[col_order[j]])
        for j in range(0, n_cols, col_step)
    ], fontsize=5.5, rotation=90)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_alignment_profile(comparison: dict, path: str, title: str):
    """按排名位置对比排序对齐与未排序的通道相似度曲线。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order_a = comparison["order_a"]
    order_b = comparison["order_b"]
    sorted_cos = comparison["sorted_cosines"]
    unsorted_cos = comparison["unsorted_cosines"]
    n = len(order_a)
    ranks = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(8.0, n * 0.14), 4.8))
    ax.plot(ranks, sorted_cos, label="按评分排序第 k 名 vs 第 k 名", linewidth=1.6)
    ax.plot(ranks, unsorted_cos[order_a], label="未排序：A 同编号 i vs i", linewidth=1.1, alpha=0.75)
    ax.plot(ranks, unsorted_cos[order_b], label="未排序：B 同编号 j vs j", linewidth=1.1, alpha=0.75)
    ax.axhline(float(np.mean(unsorted_cos)), color="gray", linestyle="--",
               linewidth=1.0, label="未排序均值")
    ax.axhline(float(np.mean(sorted_cos)), color="black", linestyle=":",
               linewidth=1.0, label="排序均值")
    ax.set_xlabel("评分排名 k（0 = 最高分）")
    ax.set_ylabel("通道特征余弦相似度")
    ax.set_title(title, fontsize=10)
    step = max(1, int(np.ceil(n / 32)))
    ax.set_xticks(ranks[::step])
    ax.set_xticklabels([f"k={k}\nA#{order_a[k]}/B#{order_b[k]}" for k in ranks[::step]],
                       fontsize=6, rotation=45)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap(matrix, path: str, title: str, xlabel: str = "Model B channel",
                 ylabel: str = "Model A channel"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, aspect="auto", interpolation="nearest",
                      cmap="viridis", vmin=-1.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_scatter(scores_a, scores_b, mapping, path: str, title: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(scores_a, np.asarray(scores_b)[mapping], s=18, alpha=0.7)
    ax.set_xlabel("Model A importance")
    ax.set_ylabel("Matched model B importance")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sample_size_stability(rows, path: str, title: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row["score_samples"]), []).append(float(row["spearman"]))
    xs = sorted(grouped)
    ys = [float(np.mean(grouped[x])) for x in xs]
    errors = [float(np.std(grouped[x], ddof=1)) if len(grouped[x]) > 1 else 0.0 for x in xs]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(xs, ys, yerr=errors, marker="o", capsize=3)
    ax.set_xlabel("Number of calibration examples")
    ax.set_ylabel("Matched importance Spearman correlation")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_accuracy_curves(rows, path: str, title: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    strategies = sorted({row["strategy"] for row in rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    for strategy in strategies:
        grouped = {}
        for row in rows:
            if row["strategy"] == strategy:
                grouped.setdefault(float(row["prune_ratio"]), []).append(float(row["accuracy"]) * 100)
        xs = sorted(grouped)
        ys = [np.mean(grouped[x]) for x in xs]
        ax.plot(xs, ys, marker="o", label=strategy)
    ax.set_xlabel("Pruning ratio")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
