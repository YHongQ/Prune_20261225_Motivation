"""实验一：独立训练模型的逐层剪枝评分、排序可视化与掩码/模型留存。

流程：
  1. 按随机种子独立初始化并训练模型（复用已有检查点）。
  2. 按类别抽取可视化样本，保存原始样本图片与张量。
  3. 训练完成后对每层计算剪枝重要性评分（只评分，不剪枝），每种算法各执行一次排序。
  4. 每个独立训练模型针对每种评分算法输出一张排序通道特征图（标注原通道编号与得分）。
  5. 保存每个 (种子, 评分算法) 的剪枝掩码（排序、排名、得分、保留掩码）与最终模型，
     供 scripts/compute_similarity.py 单独计算排序前/排序后的余弦相似度。
"""
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from .data import build_cifar10_bundle, subset_loader
from .model import SUPPORTED_LAYERS, build_configured_model
from .plotting import plot_multi_layer_channel_atlas
from .rank_alignment import rank_channels_descending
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


def _select_visualization_samples(bundle: dict, data_cfg: dict, vis_cfg: dict):
    """按类别从 held-out 划分中抽取可视化样本；也兼容显式 sample_indices。"""
    dataset = bundle["score_dataset"]
    total = len(dataset)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    explicit = [int(value) for value in vis_cfg.get("sample_indices", [])]
    if explicit:
        selected = explicit
    else:
        classes = [int(value) for value in vis_cfg.get("classes", [0, 1, 2, 3])]
        per_class = int(vis_cfg.get("samples_per_class", 1))
        if per_class < 1:
            raise ValueError("visualization.samples_per_class must be >= 1.")
        seed = int(vis_cfg.get("class_sample_seed", data_cfg.get("split_seed", 2026)))
        rng = np.random.default_rng(seed)
        pool = np.asarray(bundle["match_indices"], dtype=np.int64)
        selected = []
        for cls in classes:
            candidates = pool[labels[pool] == cls]
            if candidates.size < per_class:
                raise ValueError(
                    f"Held-out 划分中类别 {cls} 只有 {candidates.size} 张样本，"
                    f"不足 samples_per_class={per_class}。"
                )
            chosen = rng.choice(candidates, size=per_class, replace=False)
            selected.extend(int(index) for index in chosen)
    for index in selected:
        if index < 0 or index >= total:
            raise ValueError(
                f"可视化样本编号 {index} 超出范围 [0, {total - 1}]。"
            )
    return selected, [int(labels[index]) for index in selected]


def _save_visualization_samples(dataset, indices: List[int], classes: List[int],
                                vis_dir: Path):
    """保存可视化样本的原始图片（PNG）与精确输入张量（PT），并记录编号与类别。"""
    samples_dir = vis_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    records = []
    tensors = []
    raw_images = []
    for index, cls in zip(indices, classes):
        raw = np.asarray(dataset.data[index])  # CIFAR-10 原始 uint8 RGB 图像
        filename = f"class{cls}_idx{index}.png"
        Image.fromarray(raw).save(samples_dir / filename)
        records.append({
            "class": cls,
            "dataset_index": int(index),
            "image_file": f"samples/{filename}",
        })
        raw_images.append(raw)
        tensors.append(dataset[index][0].detach().cpu())
    save_json(str(samples_dir / "samples.json"), {
        "description": "原始 CIFAR-10 训练样本；class 为类别编号，dataset_index 为官方训练集全局编号",
        "samples": records,
    })
    torch.save({
        "indices": torch.tensor(indices, dtype=torch.int64),
        "classes": torch.tensor(classes, dtype=torch.int64),
        "images_uint8": torch.from_numpy(np.stack(raw_images, axis=0)),
        "tensors": torch.stack(tensors, dim=0),
    }, str(samples_dir / "samples.pt"))
    return samples_dir


def _build_masks(scores_by_method: Dict[str, Dict[str, np.ndarray]],
                 keep_ratio: float) -> Dict[str, Dict[str, np.ndarray]]:
    """为每个评分算法构造每层剪枝掩码与通道排序。"""
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("pruning.keep_ratio must be in (0, 1].")
    masks_by_method = {}
    for method, scores in scores_by_method.items():
        masks = {}
        for layer, values in scores.items():
            order, ranks, sorted_scores = rank_channels_descending(values)
            n = values.size
            keep_count = max(1, min(n, int(round(n * keep_ratio))))
            keep_mask = np.zeros(n, dtype=bool)
            keep_mask[order[:keep_count]] = True
            masks[f"{layer}_order"] = order
            masks[f"{layer}_ranks"] = ranks
            masks[f"{layer}_scores"] = values
            masks[f"{layer}_sorted_scores"] = sorted_scores
            masks[f"{layer}_keep_mask"] = keep_mask
        masks_by_method[method] = masks
    return masks_by_method


def _save_method_artifacts(model, seed: int, method: str, masks: Dict[str, np.ndarray],
                           output_dir: Path, model_cfg: dict, train_cfg: dict):
    """保存剪枝掩码 npz 与对应的最终模型检查点（含权重与掩码元数据）。"""
    mask_path = output_dir / "masks" / f"seed_{seed}_{method}.npz"
    model_path = output_dir / "models" / f"seed_{seed}_{method}.pt"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mask_path, **masks)
    torch.save({
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "seed": int(seed),
        "scoring_method": method,
        "mask_file": mask_path.name,
        "model_config": dict(model_cfg),
        "training_config": dict(train_cfg),
    }, model_path)
    return mask_path, model_path


def _run_experiment1(config: dict, project_root: str, monitor: RunMonitor):
    data_cfg = dict(config.get("dataset", config.get("data", {})))
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("training", {}))
    score_cfg = dict(config.get("scoring", {}))
    vis_cfg = dict(config.get("visualization", config.get("experiment1", {})))
    prune_cfg = dict(config.get("pruning", {}))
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

    force_retrain = bool(train_cfg.get("force_retrain", False))
    if force_retrain:
        for filename in ("baseline_metrics.csv", "score_rankings.csv"):
            stale = output_dir / filename
            if stale.exists():
                stale.unlink()

    device = resolve_device(config.get("device", "cuda:1"))
    monitor.log("运行设备已确认", **device_summary(device))
    monitor.update(stage="loading_dataset", data_root=data_cfg["root"])

    dataset_name = str(data_cfg.get("name", "cifar10"))
    if dataset_name.lower() != "cifar10":
        raise ValueError(f"Unsupported dataset {dataset_name!r}; only cifar10 is supported.")
    seeds = [int(value) for value in train_cfg.get("seeds", [11, 22])]
    if not seeds:
        raise ValueError("training.seeds must contain at least one seed.")

    available_methods = [str(value).lower() for value in score_cfg.get(
        "available_methods", VALID_METHODS
    )]
    methods = [str(value).lower() for value in score_cfg.get("methods", available_methods)]
    invalid = [m for m in methods + available_methods if m not in VALID_METHODS]
    if invalid:
        raise ValueError(f"Unknown scoring methods {invalid}; supported: {VALID_METHODS}.")
    if not methods:
        raise ValueError("scoring.methods must not be empty.")
    layers = [str(value).lower() for value in vis_cfg.get("layers", SUPPORTED_LAYERS)]
    invalid_layers = [layer for layer in layers if layer not in SUPPORTED_LAYERS]
    if invalid_layers:
        raise ValueError(f"Unknown layers {invalid_layers}; supported: {SUPPORTED_LAYERS}.")
    spatial_pool = int(vis_cfg.get("spatial_pool", 4))
    channels_per_row = int(vis_cfg.get("channels_per_row", 16))
    keep_ratio = float(prune_cfg.get("keep_ratio", vis_cfg.get("keep_ratio", 1.0)))
    model_factory = lambda: build_configured_model(model_cfg)

    bundle = build_cifar10_bundle(
        data_cfg, split_seed=int(data_cfg.get("split_seed", 2026))
    )
    monitor.log("数据集加载完成，开始独立模型评分与排序可视化。")
    sample_indices, sample_classes = _select_visualization_samples(bundle, data_cfg, vis_cfg)
    vis_dir = output_dir / "visualization"
    samples_dir = _save_visualization_samples(
        bundle["score_dataset"], sample_indices, sample_classes, vis_dir
    )
    monitor.log(f"可视化样本已保存：类别={sample_classes}, 编号={sample_indices}",
                samples_dir=str(samples_dir))

    score_limit = int(score_cfg.get("score_samples", data_cfg.get("score_samples", 500)))
    score_indices = bundle["score_indices"][:max(1, score_limit)]
    score_loader = subset_loader(
        bundle["score_dataset"], score_indices,
        batch_size=int(score_cfg.get("score_batch_size", data_cfg.get("score_batch_size", 64))),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda" and bool(data_cfg.get("pin_memory", True)),
    )
    # 按类别选出的样本组成可视化批次（与保存的 samples.pt 张量完全一致）。
    vis_dataset = bundle["score_dataset"]
    vis_images = torch.stack([vis_dataset[index][0] for index in sample_indices], dim=0)

    base_metrics = []
    ranking_rows = []
    total_seeds = len(seeds)
    for seed_index, seed in enumerate(seeds, start=1):
        monitor.update(stage="model_training_or_loading", seed=seed,
                       seed_index=seed_index, total_seeds=total_seeds)
        monitor.log(f"模型准备（只评分不剪枝）：seed={seed} ({seed_index}/{total_seeds})")
        model = load_or_train(
            seed, str(output_dir.parent), bundle["train_loader"], train_cfg,
            device,
            train_if_missing=bool(train_cfg.get("train_if_missing", True)),
            force_retrain=force_retrain,
            model_factory=model_factory,
        )
        base = evaluate(model, bundle["test_loader"], device)
        base_metrics.append({"seed": seed, **base})
        write_csv(str(output_dir / "baseline_metrics.csv"), base_metrics)
        save_json(str(output_dir / f"baseline_seed_{seed}.json"), base)

        scores_by_method: Dict[str, Dict[str, np.ndarray]] = {}
        for method in methods:
            monitor.update(stage="importance_scoring", seed=seed,
                           scoring_method=method, score_samples=len(score_indices))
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

        monitor.update(stage="activation_extraction", seed=seed,
                       visualization_samples=len(sample_indices))
        activation_by_layer = {}
        with torch.no_grad():
            model.eval()
            for layer in layers:
                activation_by_layer[layer] = capture_probe_feature_batch(
                    model, vis_images, layer, device
                ).cpu()

        masks_by_method = _build_masks(scores_by_method, keep_ratio)
        for method in methods:
            masks = masks_by_method[method]
            mask_path, model_path = _save_method_artifacts(
                model, seed, method, masks, output_dir, model_cfg, train_cfg
            )
            monitor.log(f"已保存剪枝掩码与最终模型：{mask_path.name}, {model_path.name}",
                        method=method, seed=seed)

            layer_specs = []
            for layer in layers:
                if layer not in scores_by_method[method]:
                    continue
                order = masks[f"{layer}_order"]
                scores = scores_by_method[method][layer]
                activation = activation_by_layer[layer]
                if activation.ndim == 4:
                    # 卷积层：按类别样本平均后的通道特征图。
                    features = activation.mean(dim=0).numpy()
                else:
                    # FC 层：每个神经元在各类别样本上的激活序列。
                    features = activation.numpy().T
                layer_specs.append({
                    "layer": layer, "features": features, "order": order,
                    "scores": scores, "channels_per_row": channels_per_row,
                })
                for rank, channel_id in enumerate(order):
                    ranking_rows.append({
                        "seed": seed, "layer": layer, "method": method,
                        "rank": rank, "channel_id": int(channel_id),
                        "score": float(scores[int(channel_id)]),
                        "keep": bool(masks[f"{layer}_keep_mask"][int(channel_id)]),
                    })
            plot_multi_layer_channel_atlas(
                layer_specs,
                str(vis_dir / "sorted_channels" / f"seed_{seed}_{method}.png"),
                title=f"seed {seed} | {method} | 按剪枝评分降序（r0=最高分）"
                      f" | 类别={sample_classes} | keep_ratio={keep_ratio:g}",
            )
        write_csv(str(output_dir / "score_rankings.csv"), ranking_rows)
        del model

    monitor.log(f"实验一完成（未计算相似度；请用 scripts/compute_similarity.py 单独计算）。"
                f"结果目录：{output_dir}")
    return str(output_dir)
