from itertools import combinations
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, spearmanr

from .model import PROBE_MODULES


@torch.no_grad()
def extract_activation_vectors(model, loader, device: torch.device,
                               max_samples: int = None,
                               spatial_pool: int = 4) -> Dict[str, np.ndarray]:
    """Collect each branch as [channels, observations] vectors.

    Conv maps are adaptively pooled to spatial_pool x spatial_pool before
    flattening; this bounds memory and makes matching less sensitive to
    small spatial shifts. FC activations concatenate samples.
    """
    model.eval()
    modules = dict(model.named_modules())
    captures = {}
    handles = []
    for layer, module_name in PROBE_MODULES.items():
        def hook(_module, _inputs, output, key=layer):
            captures[key] = output.detach()
        handles.append(modules[module_name].register_forward_hook(hook))
    chunks = {name: [] for name in PROBE_MODULES}
    seen = 0
    try:
        for images, _labels in loader:
            if max_samples is not None:
                remaining = max_samples - seen
                if remaining <= 0:
                    break
                images = images[:remaining]
            captures.clear()
            _ = model(images.to(device))
            for name, activation in captures.items():
                if activation.ndim == 4:
                    if spatial_pool and spatial_pool > 0:
                        activation = F.adaptive_avg_pool2d(
                            activation, output_size=(spatial_pool, spatial_pool)
                        )
                    vectors = activation.permute(1, 0, 2, 3).reshape(activation.size(1), -1)
                else:
                    vectors = activation.transpose(0, 1).reshape(activation.size(1), -1)
                chunks[name].append(vectors.float().cpu().numpy())
            seen += int(images.size(0))
    finally:
        for handle in handles:
            handle.remove()
    if seen == 0:
        raise ValueError("The matching DataLoader yielded no samples.")
    return {name: np.concatenate(parts, axis=1) for name, parts in chunks.items()}


def cosine_similarity_matrix(vectors_a: np.ndarray, vectors_b: np.ndarray) -> np.ndarray:
    a = np.asarray(vectors_a, dtype=np.float64)
    b = np.asarray(vectors_b, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def hungarian_match(similarity: np.ndarray) -> np.ndarray:
    rows, columns = linear_sum_assignment(-similarity)
    mapping = np.empty(similarity.shape[0], dtype=np.int64)
    mapping[rows] = columns
    return mapping


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    result = spearmanr(a, b).statistic
    return float(result) if np.isfinite(result) else 0.0


def pair_importance_metrics(scores_a: np.ndarray, scores_b: np.ndarray,
                            mapping: np.ndarray, similarity: np.ndarray,
                            top_fraction: float = 0.2) -> dict:
    matched_b = np.asarray(scores_b)[mapping]
    scores_a = np.asarray(scores_a)
    n = len(scores_a)
    k = max(1, min(n, int(round(n * top_fraction))))
    top_a = set(np.argsort(scores_a)[-k:].tolist())
    top_b = set(np.argsort(matched_b)[-k:].tolist())
    bottom_a = set(np.argsort(scores_a)[:k].tolist())
    bottom_b = set(np.argsort(matched_b)[:k].tolist())
    matched_similarity = similarity[np.arange(n), mapping]
    rank_a = rankdata(scores_a) / max(n, 1)
    rank_b = rankdata(matched_b) / max(n, 1)
    mean_rank = (rank_a + rank_b) / 2.0
    bins = {
        "high_similarity": matched_similarity[mean_rank >= 0.8],
        "middle_similarity": matched_similarity[(mean_rank > 0.2) & (mean_rank < 0.8)],
        "low_similarity": matched_similarity[mean_rank <= 0.2],
    }
    return {
        "spearman": _safe_spearman(scores_a, matched_b),
        "topk_overlap": len(top_a & top_b) / k,
        "bottomk_overlap": len(bottom_a & bottom_b) / k,
        "matched_cosine_mean": float(np.mean(matched_similarity)),
        "high_importance_cosine": float(np.mean(bins["high_similarity"])) if bins["high_similarity"].size else float("nan"),
        "middle_importance_cosine": float(np.mean(bins["middle_similarity"])) if bins["middle_similarity"].size else float("nan"),
        "low_importance_cosine": float(np.mean(bins["low_similarity"])) if bins["low_similarity"].size else float("nan"),
        "num_channels": n,
    }


def model_pairs(seeds):
    return list(combinations(list(seeds), 2))
