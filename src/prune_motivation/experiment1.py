import itertools
from pathlib import Path

import numpy as np

from .data import build_cifar10_bundle, subset_loader
from .matching import (
    extract_activation_vectors, hungarian_match, pair_importance_metrics,
)
from .plotting import plot_heatmap, plot_sample_size_stability, plot_scatter
from .scoring import estimate_importance
from .train import evaluate, load_or_train
from .utils import RunMonitor, device_summary, ensure_dir, resolve_device, save_json, write_csv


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


def _run_experiment1(config: dict, project_root: str, monitor: RunMonitor):
    data_cfg = dict(config.get("data", {}))
    train_cfg = dict(config.get("training", {}))
    exp_cfg = config.get("experiment1", {})
    score_cfg = config.get("scoring", {})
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
    if bool(exp_cfg.get("force_retrain", False)):
        for filename in ("baseline_metrics.csv", "pair_metrics.csv", "aggregate_metrics.csv"):
            stale_file = output_dir / filename
            if stale_file.exists():
                stale_file.unlink()
    device = resolve_device(config.get("device", "cuda:1"))
    monitor.log("运行设备已确认", **device_summary(device))
    monitor.update(stage="loading_dataset", data_root=data_cfg["root"])
    bundle = build_cifar10_bundle(data_cfg, split_seed=int(data_cfg.get("split_seed", 2026)))

    monitor.log("数据集加载完成，开始独立模型实验。")
    seeds = [int(value) for value in train_cfg.get("seeds", [11, 22, 33, 44, 55])]
    if len(set(seeds)) < 2:
        raise ValueError("Experiment 1 requires at least two distinct training seeds.")
    methods = [str(value).lower() for value in score_cfg.get(
        "methods", ["taylor", "hrank", "group_fisher"]
    )]
    sample_sizes = sorted(set(int(value) for value in score_cfg.get(
        "sample_sizes", [10, 50, 100, 250, 500]
    )))
    if not sample_sizes or sample_sizes[0] < 1:
        raise ValueError("scoring.sample_sizes must contain positive integers.")
    available_score = len(bundle["score_indices"])
    sample_sizes = sorted(set(min(value, available_score) for value in sample_sizes))
    if max(sample_sizes) <= 0:
        raise ValueError("No calibration examples are available.")
    score_cache = {}
    feature_cache = {}
    base_metrics = []

    for seed_index, seed in enumerate(seeds, start=1):
        monitor.update(stage="model_training_or_loading", seed=seed, seed_index=seed_index, total_seeds=len(seeds))
        monitor.log(f"模型准备：seed={seed} ({seed_index}/{len(seeds)})")
        model = load_or_train(
            seed, str(output_dir.parent), bundle["train_loader"], train_cfg,
            device, train_if_missing=bool(exp_cfg.get("train_if_missing", True)),
            force_retrain=bool(exp_cfg.get("force_retrain", False)),
        )
        monitor.log(f"seed={seed} 模型已就绪，开始测试集基线评估。")
        base = evaluate(model, bundle["test_loader"], device)
        base_metrics.append({"seed": seed, **base})
        write_csv(str(output_dir / "baseline_metrics.csv"), base_metrics)
        save_json(str(output_dir / f"baseline_seed_{seed}.json"), base)

        for sample_count in sample_sizes:
            score_loader = subset_loader(
                bundle["score_dataset"], bundle["score_indices"][:sample_count],
                batch_size=int(data_cfg.get("score_batch_size", 64)),
                num_workers=int(data_cfg.get("num_workers", 0)),
                pin_memory=device.type == "cuda",
            )
            for method in methods:
                monitor.update(stage="importance_scoring", seed=seed, scoring_method=method, score_samples=sample_count)
                monitor.log(f"重要性评分：seed={seed}, method={method}, samples={sample_count}")
                score_path = output_dir / "scores" / f"seed_{seed}_{method}_n{sample_count}.npz"
                score_path.parent.mkdir(parents=True, exist_ok=True)
                if score_path.is_file() and not bool(exp_cfg.get("force_retrain", False)):
                    with np.load(score_path) as cached:
                        scores = {name: cached[name].copy() for name in cached.files}
                    monitor.log(f"发现已有评分文件，跳过重复计算：{score_path.name}")
                else:
                    scores = estimate_importance(
                        model, score_loader, method, device, max_samples=sample_count
                    )
                    np.savez_compressed(score_path, **scores)
                score_cache[(seed, sample_count, method)] = scores

        match_count = min(
            int(exp_cfg.get("match_max_samples", 500)),
            len(bundle["match_indices"]),
        )
        match_loader = subset_loader(
            bundle["match_dataset"], bundle["match_indices"][:match_count],
            batch_size=int(data_cfg.get("match_batch_size", 64)),
            num_workers=int(data_cfg.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
        )
        monitor.update(stage="activation_extraction", seed=seed, match_samples=match_count)
        monitor.log(f"提取 seed={seed} 的匹配集激活，样本数={match_count}")
        feature_path = output_dir / "matching" / f"activations_seed_{seed}_n{match_count}_pool{int(exp_cfg.get('spatial_pool', 4))}.npz"
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        if feature_path.is_file() and not bool(exp_cfg.get("force_retrain", False)):
            with np.load(feature_path) as cached:
                feature_cache[seed] = {name: cached[name].copy() for name in cached.files}
            monitor.log(f"发现已有激活特征文件，跳过重复提取：{feature_path.name}")
        else:
            feature_cache[seed] = extract_activation_vectors(
                model, match_loader, device, max_samples=match_count,
                spatial_pool=int(exp_cfg.get("spatial_pool", 4)),
            )
            np.savez_compressed(feature_path, **feature_cache[seed])
        del model

    pair_rows = []
    main_sample_count = int(score_cfg.get("main_sample_count", max(sample_sizes)))
    main_sample_count = min(
        sample_sizes, key=lambda value: abs(value - main_sample_count)
    )
    pair_index = 0
    total_pairs = len(seeds) * (len(seeds) - 1) // 2
    for pair_number, (seed_a, seed_b) in enumerate(itertools.combinations(seeds, 2), start=1):
        for layer in ("conv1", "conv2", "fc1", "fc2"):
            monitor.update(stage="cross_model_matching", pair=f"{seed_a}_vs_{seed_b}", pair_index=pair_number, total_pairs=total_pairs, layer=layer)
            vectors_a = feature_cache[seed_a][layer]
            vectors_b = feature_cache[seed_b][layer]
            similarity = _similarity(vectors_a, vectors_b)
            mapping = hungarian_match(similarity)
            layer_dir = output_dir / "matching" / f"{seed_a}_vs_{seed_b}" / layer
            layer_dir.mkdir(parents=True, exist_ok=True)
            plot_heatmap(
                similarity, str(layer_dir / "activation_similarity.png"),
                f"{layer}: seed {seed_a} vs {seed_b}",
            )
            random_mapping = np.random.default_rng(
                seed_a * 100003 + seed_b * 101 + pair_index
            ).permutation(len(mapping))
            for sample_count in sample_sizes:
                for method in methods:
                    scores_a_all = score_cache[(seed_a, sample_count, method)]
                    scores_b_all = score_cache[(seed_b, sample_count, method)]
                    if layer not in scores_a_all or layer not in scores_b_all:
                        continue
                    metric = pair_importance_metrics(
                        scores_a_all[layer], scores_b_all[layer], mapping,
                        similarity, float(exp_cfg.get("top_fraction", 0.2)),
                    )
                    random_metric = pair_importance_metrics(
                        scores_a_all[layer], scores_b_all[layer], random_mapping,
                        similarity, float(exp_cfg.get("top_fraction", 0.2)),
                    )
                    pair_rows.append({
                        "seed_a": seed_a, "seed_b": seed_b, "layer": layer,
                        "method": method, "score_samples": sample_count,
                        **metric,
                        "random_mapping_spearman": random_metric["spearman"],
                        "random_mapping_topk_overlap": random_metric["topk_overlap"],
                        "random_mapping_cosine": random_metric["matched_cosine_mean"],
                    })
                    if sample_count == main_sample_count:
                        plot_scatter(
                            scores_a_all[layer], scores_b_all[layer], mapping,
                            str(layer_dir / f"{method}_importance_scatter.png"),
                            f"{layer} {method}: matched importance",
                        )
            write_csv(str(output_dir / "pair_metrics.csv"), pair_rows)
            pair_index += 1

    write_csv(str(output_dir / "pair_metrics.csv"), pair_rows)
    write_csv(str(output_dir / "baseline_metrics.csv"), base_metrics)
    summary_rows = _aggregate_rows(pair_rows)
    write_csv(str(output_dir / "aggregate_metrics.csv"), summary_rows)
    for layer in ("conv1", "conv2", "fc1", "fc2"):
        for method in methods:
            selected = [
                row for row in pair_rows
                if row["layer"] == layer and row["method"] == method
            ]
            if selected:
                plot_sample_size_stability(
                    selected,
                    str(output_dir / "plots" / f"{layer}_{method}_sample_stability.png"),
                    f"{layer} / {method}: sample-size stability",
                )
    save_json(str(output_dir / "run_config.json"), config)
    monitor.log(f"实验一计算完成，结果目录：{output_dir}")
    return str(output_dir)


def _similarity(vectors_a, vectors_b):
    from .matching import cosine_similarity_matrix
    return cosine_similarity_matrix(vectors_a, vectors_b)


def _aggregate_rows(rows):
    groups = {}
    metrics = (
        "spearman", "topk_overlap", "bottomk_overlap", "matched_cosine_mean",
        "high_importance_cosine", "middle_importance_cosine", "low_importance_cosine",
        "random_mapping_spearman", "random_mapping_topk_overlap", "random_mapping_cosine",
    )
    for row in rows:
        key = (row["layer"], row["method"], row["score_samples"])
        groups.setdefault(key, []).append(row)
    result = []
    for (layer, method, n), values in groups.items():
        item = {
            "layer": layer, "method": method, "score_samples": n,
            "num_model_pairs": len(values),
        }
        for metric in metrics:
            nums = np.asarray([v[metric] for v in values], dtype=float)
            nums = nums[np.isfinite(nums)]
            item[metric + "_mean"] = float(nums.mean()) if nums.size else float("nan")
            item[metric + "_std"] = float(nums.std(ddof=1)) if nums.size > 1 else 0.0
        result.append(item)
    return result
