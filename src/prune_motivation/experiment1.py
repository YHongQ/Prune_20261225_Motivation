"""实验一：独立训练模型的剪枝评分排序与特征相似度对齐验证。

流程：
  1. 按配置中的随机种子独立初始化并训练多个模型（复用已有检查点）。
  2. 训练完成后，对每一层计算剪枝重要性评分；只评分，不做任何剪枝或结构修改。
  3. 在配置指定的可视化样本上提取各通道特征。
  4. 两个模型分别按剪枝评分从高到低独立排序所有通道，绘制带「原通道编号 + 得分」
     标注的通道特征图，并输出排序/未排序两种顺序下的通道相似度热图。
  5. 在 txt 报告中计算并对比未排序与排序后的通道特征相似度。
"""
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .data import build_cifar10_bundle, subset_loader
from .matching import activation_to_channel_vectors, cosine_similarity_matrix
from .model import SUPPORTED_LAYERS, build_configured_model
from .plotting import (
    plot_alignment_profile,
    plot_channel_atlas,
    plot_ordered_similarity,
)
from .rank_alignment import compare_rankings, rank_channels_descending, write_reports
from .scoring import VALID_METHODS, estimate_importance
from .train import evaluate, load_or_train
from .utils import RunMonitor, device_summary, ensure_dir, resolve_device, save_json, write_csv
from .visualization import capture_probe_feature_batch


def run_experiment1(config: dict, project_root: str):
    output_root = Path(config.get("output_dir", "./outputs")).expanduser()
    if not output_root.is_absolute():
        output_root = Path(project_root) / output_root
    monitor = RunMonitor(str(output_root / "experiment1"), "experiment1")
    monitor.start(config_file="configs/experiment1.yaml")
    try:
        result = _run_experiment1(config, project_root, monitor)
        monitor.complete(result_dir=result)
        return result
    except KeyboardInterrupt:
        monitor.interrupt()
        raise
    except Exception as exc:
        monitor.fail(exc)
        raise


def _resolve_pairs(seeds: List[int], pairs_config) -> List[tuple]:
    if pairs_config is None:
        return list(combinations(seeds, 2))
    result = []
    for item in pairs_config:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("visualization.model_pairs must contain [seed_a, seed_b] pairs.")
        pair = (int(item[0]), int(item[1]))
        if pair[0] not in seeds or pair[1] not in seeds or pair[0] == pair[1]:
            raise ValueError(f"Invalid model pair {pair}; seeds={seeds}.")
        if pair not in result:
            result.append(pair)
    if not result:
        raise ValueError("visualization.model_pairs must not be empty.")
    return result


def _collect_visualization_samples(bundle: dict, vis_cfg: dict):
    dataset = bundle["score_dataset"]  # CIFAR-10 官方训练集（确定性预处理）
    total = len(dataset)
    selected = [int(value) for value in vis_cfg.get("sample_indices", [])]
    if not selected:
        count = int(vis_cfg.get("sample_count", 4))
        selected = [int(index) for index in bundle["match_indices"][:count]]
    for index in selected:
        if index < 0 or index >= total:
            raise ValueError(
                f"visualization.sample_indices contains out-of-range index {index}; "
                f"valid range is [0, {total - 1}]."
            )
    images = torch.stack([dataset[index][0] for index in selected], dim=0)
    labels = [int(dataset.targets[index]) for index in selected]
    return selected, labels, images


def _save_channel_atlases(activation_by_layer: Dict[str, torch.Tensor],
                          scores_by_method: Dict[str, Dict[str, np.ndarray]],
                          seed: int, sample_indices: List[int],
                          layers: List[str], methods: List[str],
                          vis_dir: Path, channels_per_row: int):
    """为每个模型/层/评分方法绘制按评分排序的通道特征图（标注原编号与得分）。"""
    for layer in layers:
        activation = activation_by_layer[layer]
        is_conv = activation.ndim == 4
        for method in methods:
            if layer not in scores_by_method[method]:
                continue
            scores = scores_by_method[method][layer]
            order, _ranks, _sorted_scores = rank_channels_descending(scores)
            if is_conv:
                sample_slices = [
                    (sample_indices[i], activation[i].numpy())
                    for i in range(activation.size(0))
                ]
            else:
                # 全连接层没有二维特征图，展示每个神经元在全部可视化样本上的激活序列。
                sample_slices = [(None, activation.numpy().T)]
            for dataset_index, features in sample_slices:
                suffix = f"_sample_{dataset_index}" if dataset_index is not None else ""
                title = (
                    f"seed {seed} | {layer} | {method} | 按剪枝评分降序（r0=最高分）"
                    + (f" | 样本 #{dataset_index}" if dataset_index is not None else " | 全部可视化样本")
                )
                plot_channel_atlas(
                    features, order, scores,
                    str(vis_dir / "sorted_channels" / f"seed_{seed}_{layer}_{method}{suffix}.png"),
                    title=title,
                    channels_per_row=channels_per_row if is_conv else max(channels_per_row, 32),
                )


def _run_experiment1(config: dict, project_root: str, monitor: RunMonitor):
    # 兼容旧配置中的 data 键名，新配置使用 dataset 键名。
    data_cfg = dict(config.get("dataset", config.get("data", {})))
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("training", {}))
    score_cfg = dict(config.get("scoring", {}))
    exp_legacy_cfg = dict(config.get("experiment1", {}))
    vis_cfg = dict(config.get("visualization", exp_legacy_cfg))
    output_dir = Path(config.get("output_dir", "./outputs")).expanduser()
    if not output_dir.is_absolute():
        output_dir = Path(project_root) / output_dir
    data_root = Path(data_cfg.get("root", "./data")).expanduser()
    if not data_root.is_absolute():
        data_root = Path(project_root) / data_root
    data_cfg["root"] = str(data_root.resolve())
    train_cfg["_data_signature"] = {
        key: data_cfg.get(key)
        for key in ("root", "split_seed", "train_samples", "batch_size", "num_workers")
    }
    output_dir = output_dir / "experiment1"
    ensure_dir(str(output_dir))
    save_json(str(output_dir / "run_config.json"), config)

    force_retrain = bool(train_cfg.get(
        "force_retrain", exp_legacy_cfg.get("force_retrain", False)
    ))
    if force_retrain:
        for filename in (
            "baseline_metrics.csv", "score_rankings.csv",
            "rank_similarity_report.txt", "rank_similarity_summary.csv",
        ):
            stale = output_dir / filename
            if stale.exists():
                stale.unlink()

    device = resolve_device(config.get("device", "cuda:1"))
    monitor.log("运行设备已确认", **device_summary(device))
    monitor.update(stage="loading_dataset", data_root=data_cfg["root"])

    dataset_name = str(data_cfg.get("name", "cifar10"))
    if dataset_name.lower() != "cifar10":
        raise ValueError(f"Unsupported dataset {dataset_name!r}; only cifar10 is supported.")
    model_name = str(model_cfg.get("name", "alexcifarnet"))
    seeds = [int(value) for value in train_cfg.get("seeds", [11, 22])]
    if len(set(seeds)) < 2:
        raise ValueError("Experiment 1 requires at least two distinct training seeds.")
    pairs = _resolve_pairs(seeds, vis_cfg.get("model_pairs"))
    active_seeds = sorted({seed for pair in pairs for seed in pair})

    available_methods = [str(value).lower() for value in score_cfg.get(
        "available_methods", VALID_METHODS
    )]
    methods = [str(value).lower() for value in score_cfg.get(
        "methods", available_methods
    )]
    invalid = [m for m in methods if m not in VALID_METHODS]
    if invalid:
        raise ValueError(f"Unknown scoring methods {invalid}; available: {VALID_METHODS}.")
    invalid_available = [m for m in available_methods if m not in VALID_METHODS]
    if invalid_available:
        raise ValueError(
            f"Unknown available scoring methods {invalid_available}; "
            f"supported: {VALID_METHODS}."
        )
    if not methods:
        raise ValueError("scoring.methods must not be empty.")

    layers = [str(value).lower() for value in vis_cfg.get("layers", SUPPORTED_LAYERS)]
    invalid_layers = [layer for layer in layers if layer not in SUPPORTED_LAYERS]
    if invalid_layers:
        raise ValueError(f"Unknown layers {invalid_layers}; supported: {SUPPORTED_LAYERS}.")
    spatial_pool = int(vis_cfg.get("spatial_pool", 4))
    channels_per_row = int(vis_cfg.get("channels_per_row", 16))
    top_fraction = float(vis_cfg.get("top_fraction", 0.2))
    model_factory = lambda: build_configured_model(model_cfg)

    bundle = build_cifar10_bundle(
        data_cfg, split_seed=int(data_cfg.get("split_seed", 2026))
    )
    monitor.log("数据集加载完成，开始独立模型打分与排序实验。")
    sample_indices, sample_labels, vis_images = _collect_visualization_samples(
        bundle, vis_cfg
    )
    score_limit = int(score_cfg.get("score_samples", data_cfg.get("score_samples", 500)))
    score_indices = bundle["score_indices"][:max(1, score_limit)]
    score_loader = subset_loader(
        bundle["score_dataset"], score_indices,
        batch_size=int(score_cfg.get("score_batch_size", data_cfg.get("score_batch_size", 64))),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda" and bool(data_cfg.get("pin_memory", True)),
    )

    base_metrics = []
    scores_cache: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    activation_cache: Dict[int, Dict[str, torch.Tensor]] = {}
    ranking_rows = []
    vis_dir = output_dir / "visualization"
    total_seeds = len(active_seeds)
    for seed_index, seed in enumerate(active_seeds, start=1):
        monitor.update(stage="model_training_or_loading", seed=seed,
                       seed_index=seed_index, total_seeds=total_seeds)
        monitor.log(f"模型准备（只评分不剪枝）：seed={seed} ({seed_index}/{total_seeds})")
        model = load_or_train(
            seed, str(output_dir.parent), bundle["train_loader"], train_cfg,
            device,
            train_if_missing=bool(train_cfg.get(
                "train_if_missing", exp_legacy_cfg.get("train_if_missing", True)
            )),
            force_retrain=force_retrain,
            model_factory=model_factory,
        )
        base = evaluate(model, bundle["test_loader"], device)
        base_metrics.append({"seed": seed, **base})
        write_csv(str(output_dir / "baseline_metrics.csv"), base_metrics)
        save_json(str(output_dir / f"baseline_seed_{seed}.json"), base)

        scores_by_method: Dict[str, Dict[str, np.ndarray]] = {}
        for method in methods:
            monitor.update(stage="importance_scoring", seed=seed, scoring_method=method,
                           score_samples=len(score_indices))
            score_path = output_dir / "scores" / f"seed_{seed}_{method}.npz"
            score_path.parent.mkdir(parents=True, exist_ok=True)
            if score_path.is_file() and not force_retrain:
                with np.load(score_path) as cached:
                    scores = {name: cached[name].copy() for name in cached.files}
                monitor.log(f"发现已有评分文件，跳过重复计算：{score_path.name}")
            else:
                monitor.log(f"计算剪枝评分：seed={seed}, method={method}, "
                            f"calibration_samples={len(score_indices)}")
                scores = estimate_importance(
                    model, score_loader, method, device, max_samples=len(score_indices)
                )
                np.savez_compressed(score_path, **scores)
            scores_by_method[method] = scores

        # 在可视化样本上一次性提取所有探测层的激活；特征与评分算法无关。
        monitor.update(stage="activation_extraction", seed=seed,
                       visualization_samples=len(sample_indices))
        activation_by_layer = {}
        with torch.no_grad():
            model.eval()
            for layer in layers:
                activation_by_layer[layer] = capture_probe_feature_batch(
                    model, vis_images, layer, device
                ).cpu()
        activation_cache[seed] = activation_by_layer
        scores_cache[seed] = scores_by_method

        for method in methods:
            for layer in layers:
                if layer not in scores_by_method[method]:
                    continue
                scores = scores_by_method[method][layer]
                order, _ranks, sorted_scores = rank_channels_descending(scores)
                for rank, channel_id in enumerate(order):
                    ranking_rows.append({
                        "seed": seed, "layer": layer, "method": method,
                        "rank": rank, "channel_id": int(channel_id),
                        "score": float(scores[int(channel_id)]),
                        "sorted_score": float(sorted_scores[rank]),
                    })
        write_csv(str(output_dir / "score_rankings.csv"), ranking_rows)
        _save_channel_atlases(
            activation_by_layer, scores_by_method, seed, sample_indices,
            layers, methods, vis_dir, channels_per_row,
        )
        del model

    save_json(str(vis_dir / "visualization_samples.json"), {
        "description": "sample_indices 为 CIFAR-10 官方训练集中的全局样本编号",
        "sample_indices": sample_indices,
        "class_labels": sample_labels,
        "spatial_pool": spatial_pool,
    })

    records = []
    sim_dir = vis_dir / "similarity_maps"
    total_pairs = len(pairs)
    for pair_index, (seed_a, seed_b) in enumerate(pairs, start=1):
        monitor.update(stage="rank_similarity_comparison",
                       pair=f"{seed_a}_vs_{seed_b}", pair_index=pair_index,
                       total_pairs=total_pairs)
        for layer in layers:
            vectors_a = activation_to_channel_vectors(
                activation_cache[seed_a][layer], spatial_pool
            )
            vectors_b = activation_to_channel_vectors(
                activation_cache[seed_b][layer], spatial_pool
            )
            similarity = cosine_similarity_matrix(vectors_a, vectors_b)
            for method in methods:
                if layer not in scores_cache[seed_a][method] or layer not in scores_cache[seed_b][method]:
                    monitor.log(f"跳过 {layer}/{method}: 该评分算法不适用于此层")
                    continue
                scores_a = scores_cache[seed_a][method][layer]
                scores_b = scores_cache[seed_b][method][layer]
                comparison = compare_rankings(
                    similarity, scores_a, scores_b, top_fraction=top_fraction
                )
                records.append({
                    "seed_a": seed_a, "seed_b": seed_b,
                    "layer": layer, "method": method,
                    "comparison": comparison,
                })
                prefix = f"{seed_a}_vs_{seed_b}_{layer}_{method}"
                plot_ordered_similarity(
                    similarity, comparison["order_a"], scores_a,
                    comparison["order_b"], scores_b,
                    str(sim_dir / f"{prefix}_sorted.png"),
                    title=f"{layer} / {method}: 按评分独立排序后的通道相似度 (seed {seed_a} vs {seed_b})",
                    xlabel=f"seed {seed_b} 通道（按评分降序）",
                    ylabel=f"seed {seed_a} 通道（按评分降序）",
                )
                plot_ordered_similarity(
                    similarity, np.arange(similarity.shape[0]), scores_a,
                    np.arange(similarity.shape[1]), scores_b,
                    str(sim_dir / f"{prefix}_unsorted.png"),
                    title=f"{layer} / {method}: 原始通道编号下的相似度 (seed {seed_a} vs {seed_b})",
                    xlabel=f"seed {seed_b} 通道（原始编号）",
                    ylabel=f"seed {seed_a} 通道（原始编号）",
                )
                plot_alignment_profile(
                    comparison, str(sim_dir / f"{prefix}_alignment_profile.png"),
                    title=f"{layer} / {method}: 排序对齐 vs 未排序相似度曲线 (seed {seed_a} vs {seed_b})",
                )
                monitor.log(
                    f"[{seed_a} vs {seed_b}] {layer}/{method}: "
                    f"未排序均值={comparison['unsorted']['mean_cosine']:.4f}, "
                    f"排序均值={comparison['sorted']['mean_cosine']:.4f}, "
                    f"差值={comparison['sorted_minus_unsorted']:+.4f}"
                )

    context_lines = [
        f"数据集: {dataset_name} (root={data_cfg['root']}, split_seed={data_cfg.get('split_seed', 2026)}, "
        f"train_samples={data_cfg.get('train_samples', 45000)}, score_samples={len(score_indices)})",
        f"模型: {model_name} (num_classes={model_cfg.get('num_classes', 10)})",
        f"独立训练随机种子: {seeds}；本次比较的模型对: {pairs}",
        f"可选剪枝评分算法: {available_methods}；本次使用: {methods}",
        f"可视化样本 (CIFAR-10 训练集全局编号 / 类别): "
        + ", ".join(f"#{i}(class={c})" for i, c in zip(sample_indices, sample_labels)),
        f"参与比较的网络层: {layers}；空间池化: {spatial_pool}；Top/Bottom 比例: {top_fraction}",
        f"结果目录: {output_dir}",
        "",
        "主要输出：",
        "  - rank_similarity_report.txt：本对比报告（汇总表 + 逐项统计）",
        "  - details/*.txt：每个模型对/层/评分算法的逐排名通道明细",
        "  - rank_similarity_summary.csv：可机读的汇总指标",
        "  - score_rankings.csv：每个模型/层/评分算法的排名、原通道编号与得分",
        "  - visualization/sorted_channels/*.png：按评分排序的通道特征图（标注编号与得分）",
        "  - visualization/similarity_maps/*.png：排序/未排序相似度热图与对齐曲线",
    ]
    if not records:
        raise RuntimeError("No comparable pair/layer/method combination was produced.")
    paths = write_reports(str(output_dir), records, context_lines)
    save_json(str(output_dir / "run_config.json"), config)
    monitor.log(f"实验一计算完成，报告：{paths['report']}")
    return str(output_dir)
