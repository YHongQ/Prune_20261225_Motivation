#!/usr/bin/env python3
"""独立计算两个模型的通道特征余弦相似度（排序前 vs 排序后）。

依赖实验一保存的产物：
  - outputs/experiment1/models/seed_<seed>_<method>.pt（最终模型 + 掩码）
  - outputs/experiment1/masks/seed_<seed>_<method>.npz（剪枝掩码与排序）
  - outputs/experiment1/visualization/samples/samples.pt（按类别保存的原始样本）

示例：
  python scripts/compute_similarity.py --method taylor --seed-a 11 --seed-b 22
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch

from prune_motivation.config import load_config
from prune_motivation.matching import activation_to_channel_vectors, cosine_similarity_matrix
from prune_motivation.model import SUPPORTED_LAYERS, build_configured_model
from prune_motivation.rank_alignment import compare_rankings
from prune_motivation.utils import save_json, write_csv
from prune_motivation.visualization import capture_probe_feature_batch


def _load_method_artifact(exp_dir: Path, seed: int, method: str):
    path = exp_dir / "models" / f"seed_{seed}_{method}.pt"
    mask_path = exp_dir / "masks" / f"seed_{seed}_{method}.npz"
    if not path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(
            f"未找到最终模型/掩码产物：{path} / {mask_path}；"
            "请先运行 scripts/run_experiment1.py。"
        )
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    model = build_configured_model(artifact.get("model_config"))
    model.load_state_dict(artifact["model_state"])
    with np.load(mask_path) as cached:
        masks = {name: cached[name].copy() for name in cached.files}
    return model, masks


def _load_samples(exp_dir: Path):
    path = exp_dir / "visualization" / "samples" / "samples.pt"
    if not path.is_file():
        raise FileNotFoundError(f"未找到已保存的可视化样本：{path}。")
    return torch.load(path, map_location="cpu", weights_only=True)


def _format_report(method: str, seed_a: int, seed_b: int, sample_info: dict,
                   rows: list, overall: dict) -> str:
    lines = [
        "=" * 88,
        "剪枝评分排序前 / 排序后通道特征余弦相似度对比（独立计算）",
        "=" * 88,
        f"剪枝评分算法: {method}",
        f"独立训练种子: {seed_a} vs {seed_b}",
        f"可视化样本（按类别）: "
        + ", ".join(
            f"类别{int(c)} / 样本#{int(i)}"
            for c, i in zip(sample_info["classes"].tolist(), sample_info["indices"].tolist())
        ),
        "指标说明: 排序前 = 原始通道编号 i 对 i 的余弦相似度均值；"
        "排序后 = 两模型各自按评分降序第 k 名对第 k 名的余弦相似度均值。",
        "",
        f"{'层':>6} | {'通道数':>6} | {'排序前余弦均值':>14} | {'排序后余弦均值':>14} | {'差值':>11}",
        "-" * 66,
    ]
    for row in rows:
        lines.append(
            f"{row['layer']:>6} | {row['num_channels']:>6} | "
            f"{row['before_sorted_mean_cosine']:>14.6f} | "
            f"{row['after_sorted_mean_cosine']:>14.6f} | "
            f"{row['sorted_minus_unsorted']:>+11.6f}"
        )
    lines.extend([
        "-" * 66,
        f"{'总体(各层平均)':>6} | {'':>6} | "
        f"{overall['before_sorted_mean_cosine']:>14.6f} | "
        f"{overall['after_sorted_mean_cosine']:>14.6f} | "
        f"{overall['sorted_minus_unsorted']:>+11.6f}",
        "",
    ])
    return "\n".join(lines)


def compute_similarity(config: dict, method: str, seed_a: int, seed_b: int,
                       exp_dir: Path, layers=None, device=None,
                       keep_ratio=None) -> dict:
    exp_dir = Path(exp_dir)
    vis_cfg = dict(config.get("visualization", {}))
    spatial_pool = int(vis_cfg.get("spatial_pool", 4))
    layers = list(layers or vis_cfg.get("layers", SUPPORTED_LAYERS))
    device = torch.device(device) if device else torch.device(
        config.get("device", "cuda:1")
    )

    samples = _load_samples(exp_dir)
    vis_images = samples["tensors"].to(device)
    model_a, masks_a = _load_method_artifact(exp_dir, seed_a, method)
    model_b, masks_b = _load_method_artifact(exp_dir, seed_b, method)
    model_a = model_a.to(device).eval()
    model_b = model_b.to(device).eval()

    rows = []
    with torch.no_grad():
        for layer in layers:
            key = f"{layer}_order"
            if key not in masks_a or key not in masks_b:
                continue
            act_a = capture_probe_feature_batch(model_a, vis_images, layer, device)
            act_b = capture_probe_feature_batch(model_b, vis_images, layer, device)
            vectors_a = activation_to_channel_vectors(act_a, spatial_pool)
            vectors_b = activation_to_channel_vectors(act_b, spatial_pool)
            similarity = cosine_similarity_matrix(vectors_a, vectors_b)
            scores_a = masks_a[f"{layer}_scores"]
            scores_b = masks_b[f"{layer}_scores"]
            comparison = compare_rankings(similarity, scores_a, scores_b)
            order_a = comparison["order_a"]
            order_b = comparison["order_b"]
            before = float(comparison["unsorted"]["mean_cosine"])
            after = float(comparison["sorted"]["mean_cosine"])
            row = {
                "method": method, "seed_a": seed_a, "seed_b": seed_b,
                "layer": layer, "num_channels": comparison["num_channels"],
                "before_sorted_mean_cosine": before,
                "after_sorted_mean_cosine": after,
                "sorted_minus_unsorted": after - before,
            }
            if keep_ratio is not None:
                keep_a = masks_a.get(f"{layer}_keep_mask")
                keep_b = masks_b.get(f"{layer}_keep_mask")
                if keep_a is not None and keep_b is not None:
                    valid = keep_a[order_a] & keep_b[order_b]
                    row["before_sorted_kept_cosine"] = float(
                        np.mean(comparison["unsorted_cosines"][valid])
                    )
                    row["after_sorted_kept_cosine"] = float(
                        np.mean(comparison["sorted_cosines"][valid])
                    )
            rows.append(row)

    if not rows:
        raise RuntimeError("没有可比的网络层，请检查 --layers 与掩码文件。")
    before_all = float(np.mean([r["before_sorted_mean_cosine"] for r in rows]))
    after_all = float(np.mean([r["after_sorted_mean_cosine"] for r in rows]))
    overall = {
        "before_sorted_mean_cosine": before_all,
        "after_sorted_mean_cosine": after_all,
        "sorted_minus_unsorted": after_all - before_all,
    }
    report = _format_report(method, seed_a, seed_b, samples, rows, overall)
    stem = f"similarity_{method}_{seed_a}_vs_{seed_b}"
    report_path = exp_dir / f"{stem}.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    write_csv(str(exp_dir / f"{stem}.csv"), rows)
    save_json(str(exp_dir / f"{stem}.json"), {
        "method": method, "seed_a": seed_a, "seed_b": seed_b,
        "overall": overall, "per_layer": rows,
    })
    return {"report": str(report_path), "overall": overall, "rows": rows}


def main():
    parser = argparse.ArgumentParser(
        description="按指定剪枝评分算法与两个种子，计算排序前/排序后的通道余弦相似度。"
    )
    parser.add_argument("--method", required=True,
                        help="剪枝评分算法：taylor / hrank / group_fisher / l1 / l2")
    parser.add_argument("--seed-a", type=int, required=True, help="第一个模型的随机种子")
    parser.add_argument("--seed-b", type=int, required=True, help="第二个模型的随机种子")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--output-dir", default=None,
                        help="实验一输出根目录（默认使用配置文件 output_dir/experiment1）")
    parser.add_argument("--device", default=None, help="覆盖设备，例如 cuda:1 或 cpu")
    parser.add_argument("--layers", nargs="+", default=None, help="要计算的网络层")
    parser.add_argument("--keep-ratio", type=float, default=None,
                        help="可选：额外统计保留掩码内的相似度")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir or config.get("output_dir", "./outputs")).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    result = compute_similarity(
        config, args.method.lower(), args.seed_a, args.seed_b,
        exp_dir, layers=args.layers, device=args.device,
        keep_ratio=args.keep_ratio,
    )
    print(Path(result["report"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
