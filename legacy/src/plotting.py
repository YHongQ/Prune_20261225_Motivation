from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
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


def plot_multi_layer_channel_atlas(layer_specs, path: str, title: str, dpi: int = 150):
    """把同一模型同一评分算法下所有层的排序通道特征图绘制到一张图上。

    layer_specs: 列表，每项为 dict(layer, features, order, scores, channels_per_row)；
    features 按原始通道编号索引，为 [H, W] 特征图或 [观测数] 激活序列。
    若 spec 含 mask_only=True，则该层只绘制二值剪枝掩码（不显示特征激活），
    需提供 keep_mask（按原始通道编号索引的布尔数组）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_cmap = ListedColormap(["#e41a1c", "#4daf4a"])
    blocks = []
    for spec in layer_specs:
        scores = np.asarray(spec["scores"], dtype=np.float64)
        order = np.asarray(spec["order"], dtype=np.int64)
        mask_only = bool(spec.get("mask_only", False))
        keep_mask = (np.asarray(spec["keep_mask"], dtype=bool)
                     if spec.get("keep_mask") is not None else None)
        features = [] if mask_only else list(spec["features"])
        count = len(order)
        cols = max(1, min(int(spec.get("channels_per_row", 16)), count))
        rows = (count + cols - 1) // cols
        items = []
        if not mask_only:
            for channel_id in order:
                item = np.asarray(features[int(channel_id)], dtype=np.float64)
                if item.ndim == 0:
                    item = np.asarray([float(item)])
                items.append(item)
            vmin = min(float(np.min(item)) for item in items)
            vmax = max(float(np.max(item)) for item in items)
            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0.0, 1.0
        blocks.append({
            "layer": spec["layer"], "scores": scores, "order": order,
            "items": items, "cols": cols, "rows": rows,
            "vmin": vmin, "vmax": vmax,
            "mask_only": mask_only, "keep_mask": keep_mask,
        })
    max_cols = max(block["cols"] for block in blocks)
    total_rows = sum(block["rows"] for block in blocks) + len(blocks) - 1
    height_ratios = []
    for block_index, block in enumerate(blocks):
        ratio = 0.28 if block["mask_only"] else 1.0
        height_ratios.extend([ratio] * block["rows"])
        if block_index < len(blocks) - 1:
            height_ratios.append(0.15)
    cell_inches = max(1.4, 12.0 / max_cols)
    fig, axes = plt.subplots(
        total_rows, max_cols,
        figsize=(max(12.0, max_cols * cell_inches),
                 max(4.0, sum(height_ratios) * cell_inches)),
        gridspec_kw={"height_ratios": height_ratios},
        squeeze=False,
    )
    row_cursor = 0
    for block_index, block in enumerate(blocks):
        if block_index > 0:
            for ax in axes[row_cursor]:
                ax.set_axis_off()
            row_cursor += 1
        order = block["order"]
        scores = block["scores"]
        items = block["items"]
        for rank, channel_id in enumerate(order):
            ax = axes[row_cursor + rank // block["cols"], rank % block["cols"]]
            if block["mask_only"]:
                kept = bool(block["keep_mask"][int(channel_id)])
                ax.imshow(np.array([[1.0 if kept else 0.0]]), aspect="auto",
                          interpolation="nearest", cmap=mask_cmap,
                          vmin=0.0, vmax=1.0)
                ax.set_title(
                    f"r{rank} #{int(channel_id)}\n"
                    f"score={scores[int(channel_id)]:.4f} | {'KEEP' if kept else 'PRUNE'}",
                    fontsize=6.0, pad=2,
                )
            else:
                item = items[rank]
                display = item.reshape(1, -1) if item.ndim == 1 else item
                ax.imshow(display, aspect="equal", interpolation="nearest",
                          cmap="magma", vmin=block["vmin"], vmax=block["vmax"])
                ax.set_title(f"r{rank} #{int(channel_id)}\nscore={scores[int(channel_id)]:.4f}",
                             fontsize=6.0, pad=2)
            ax.set_xticks([])
            ax.set_yticks([])
        # 在每个层区块首行左侧标注层名。
        first_ax = axes[row_cursor, 0]
        first_ax.text(-0.18, 0.5, block["layer"], transform=first_ax.transAxes,
                      rotation=90, va="center", ha="center", fontsize=10, fontweight="bold")
        for unused_rank in range(len(order), block["rows"] * block["cols"]):
            ax = axes[row_cursor + unused_rank // block["cols"], unused_rank % block["cols"]]
            ax.set_axis_off()
        row_cursor += block["rows"]
    fig.suptitle(title, y=0.998, fontsize=12)
    fig.tight_layout(rect=(0.02, 0, 1, 0.992))
    fig.savefig(path, dpi=dpi)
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
