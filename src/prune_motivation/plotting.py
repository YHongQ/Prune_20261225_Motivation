from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
