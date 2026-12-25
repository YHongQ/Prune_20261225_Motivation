import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import build_cifar10_bundle, subset_loader
from .matching import extract_activation_vectors
from .merging import structurally_prune
from .model import count_parameters, model_macs
from .plotting import plot_accuracy_curves
from .scoring import estimate_importance
from .train import evaluate, load_or_train, train_model
from .utils import RunMonitor, device_summary, ensure_dir, resolve_device, save_json, write_csv
from .visualization import capture_probe_feature, save_merge_feature_figure


STRATEGIES = (
    "direct_prune", "parameter_weighted",
    "activation_reconstruction", "random_merge",
)


def run_experiment2(config: dict, project_root: str):
    output_root = Path(config.get("output_dir", "./outputs")).expanduser()
    if not output_root.is_absolute():
        output_root = Path(project_root) / output_root
    monitor = RunMonitor(str(output_root / "experiment2"), "experiment2")
    monitor.start(config_file="configs/experiment2.yaml")
    try:
        result = _run_experiment2(config, project_root, monitor)
        monitor.complete(result_dir=result)
        return result
    except KeyboardInterrupt:
        monitor.interrupt()
        raise
    except Exception as exc:
        monitor.fail(exc)
        raise


def _run_experiment2(config: dict, project_root: str, monitor: RunMonitor):
    data_cfg = dict(config.get("data", {}))
    train_cfg = dict(config.get("training", {}))
    exp_cfg = config.get("experiment2", {})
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
    output_dir = output_dir / "experiment2"
    ensure_dir(str(output_dir))
    save_json(str(output_dir / "run_config.json"), config)
    device = resolve_device(config.get("device", "cuda:1"))
    monitor.log("运行设备已确认", **device_summary(device))
    monitor.update(stage="loading_dataset", data_root=data_cfg["root"])
    bundle = build_cifar10_bundle(data_cfg, split_seed=int(data_cfg.get("split_seed", 2026)))

    seeds = [int(value) for value in exp_cfg.get("model_seeds", [11])]
    scoring_methods = [str(value).lower() for value in exp_cfg.get(
        "scoring_methods", ["taylor", "hrank", "group_fisher"]
    )]
    target_layers = [str(value).lower() for value in exp_cfg.get(
        "target_layers", ["conv2", "fc1", "fc2"]
    )]
    prune_ratios = [float(value) for value in exp_cfg.get(
        "prune_ratios", [0.1, 0.2, 0.3, 0.4]
    )]
    strategies = [str(value).lower() for value in exp_cfg.get("strategies", STRATEGIES)]
    for strategy in strategies:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}.")

    score_count = min(int(exp_cfg.get("score_samples", 500)), len(bundle["score_indices"]))
    score_loader = subset_loader(
        bundle["score_dataset"], bundle["score_indices"][:score_count],
        batch_size=int(data_cfg.get("score_batch_size", 64)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    merge_count = min(int(exp_cfg.get("merge_samples", 500)), len(bundle["match_indices"]))
    merge_loader = subset_loader(
        bundle["match_dataset"], bundle["match_indices"][:merge_count],
        batch_size=int(data_cfg.get("match_batch_size", 64)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    monitor.log("数据集加载完成，准备剪枝/合并对比。")
    results_csv = output_dir / "pruning_results.csv"
    resume_previous = bool(exp_cfg.get("resume_results", True)) and not bool(exp_cfg.get("force_retrain", False))
    if not resume_previous and results_csv.exists():
        results_csv.unlink()
    rows = _read_previous_results(results_csv) if resume_previous else []
    completed_keys = {
        _trial_key(row) for row in rows
    }
    if rows:
        monitor.log(f"从已有结果表恢复 {len(rows)} 条已完成记录，将跳过重复试验。")
    visualization_count = 0
    max_visualizations = int(exp_cfg.get("max_visualizations", 8))
    for seed_index, seed in enumerate(seeds, start=1):
        monitor.update(stage="model_training_or_loading", seed=seed, seed_index=seed_index, total_seeds=len(seeds))
        monitor.log(f"模型准备：seed={seed} ({seed_index}/{len(seeds)})")
        model = load_or_train(
            seed, str(output_dir.parent), bundle["train_loader"], train_cfg,
            device, train_if_missing=bool(exp_cfg.get("train_if_missing", True)),
            force_retrain=bool(exp_cfg.get("force_retrain", False)),
        )
        baseline = evaluate(model, bundle["test_loader"], device)
        original_parameters = count_parameters(model)
        original_macs = model_macs(model)
        baseline_row = {
            "seed": seed, "scoring_method": "none", "layer": "none",
            "prune_ratio": 0.0, "strategy": "baseline",
            "accuracy": baseline["accuracy"], "pre_finetune_accuracy": baseline["accuracy"],
            "loss": baseline["loss"], "parameters": original_parameters, "macs": original_macs,
            "parameter_reduction": 0.0, "mac_reduction": 0.0,
            "mean_reconstruction_r2": float("nan"),
            "per_class_accuracy": baseline["per_class_accuracy"],
        }
        if _trial_key(baseline_row) not in completed_keys:
            rows.append(baseline_row)
            completed_keys.add(_trial_key(baseline_row))
            write_csv(str(results_csv), rows)
        save_json(str(output_dir / f"baseline_seed_{seed}.json"), baseline)
        monitor.log(f"seed={seed} 基线评估完成，accuracy={baseline['accuracy']:.4f}")

        cache_dir = ensure_dir(str(output_dir / "cache"))
        activation_cache = cache_dir / f"activations_seed_{seed}_n{merge_count}_pool{int(exp_cfg.get('spatial_pool', 4))}.npz"
        if activation_cache.is_file() and not bool(exp_cfg.get("force_retrain", False)):
            with np.load(activation_cache) as cached:
                calibration = {name: cached[name].copy() for name in cached.files}
            monitor.log(f"复用已有匹配激活缓存：{activation_cache.name}")
        else:
            calibration = extract_activation_vectors(
                model, merge_loader, device, max_samples=merge_count,
                spatial_pool=int(exp_cfg.get("spatial_pool", 4)),
            )
            np.savez_compressed(activation_cache, **calibration)

        for method in scoring_methods:
            monitor.update(stage="importance_scoring", seed=seed, scoring_method=method, score_samples=score_count)
            monitor.log(f"估计重要性：seed={seed}, method={method}, samples={score_count}")
            score_cache = cache_dir / f"scores_seed_{seed}_{method}_n{score_count}.npz"
            if score_cache.is_file() and not bool(exp_cfg.get("force_retrain", False)):
                with np.load(score_cache) as cached:
                    scores_by_layer = {name: cached[name].copy() for name in cached.files}
                monitor.log(f"复用已有重要性评分缓存：{score_cache.name}")
            else:
                scores_by_layer = estimate_importance(
                    model, score_loader, method, device, max_samples=score_count
                )
                np.savez_compressed(score_cache, **scores_by_layer)
            for layer in target_layers:
                if layer not in scores_by_layer:
                    print(f"  skipping {method}/{layer}: method does not score this layer")
                    continue
                scores = scores_by_layer[layer]
                features = calibration[layer]
                for ratio in prune_ratios:
                    for strategy in strategies:
                        trial_key = (seed, method, layer, round(float(ratio), 6), strategy)
                        if trial_key in completed_keys:
                            monitor.log(f"跳过已完成试验：{trial_key}")
                            continue
                        monitor.update(stage="prune_merge_trial", seed=seed, scoring_method=method, layer=layer, prune_ratio=ratio, strategy=strategy, rows_completed=len(rows))
                        pruned, metadata = structurally_prune(
                            model=model, layer_name=layer, scores=scores,
                            prune_ratio=ratio, strategy=strategy,
                            calibration_features=features,
                            top_k=int(exp_cfg.get("merge_top_k", 3)),
                            ridge=float(exp_cfg.get("ridge", 1e-3)),
                            seed=seed + int(ratio * 10000),
                        )
                        result_before = evaluate(pruned, bundle["test_loader"], device)
                        visual_before = visual_after = None
                        should_visualize = (
                            bool(exp_cfg.get("visualize", True))
                            and layer in ("conv1", "conv2")
                            and strategy == "activation_reconstruction"
                            and visualization_count < max_visualizations
                        )
                        if should_visualize:
                            sample_index = bundle["match_indices"][0]
                            image, _label = bundle["match_dataset"][sample_index]
                            visual_before = capture_probe_feature(model, image, layer, device)
                            visual_after = capture_probe_feature(pruned, image, layer, device)

                        finetune_epochs = int(exp_cfg.get("finetune_epochs", 0))
                        if finetune_epochs > 0:
                            tune_cfg = dict(train_cfg)
                            tune_cfg["epochs"] = finetune_epochs
                            tune_cfg["lr"] = float(exp_cfg.get("finetune_lr", 0.001))
                            finetune_seed = seed + int(ratio * 10000) + len(rows)
                            finetune_stem = (
                                f"finetune_seed{seed}_{method}_{layer}_p{int(ratio * 100)}_{strategy}"
                            )
                            checkpoint_dir = ensure_dir(str(output_dir / "checkpoints"))
                            finetune_checkpoint = checkpoint_dir / f"{finetune_stem}_latest.pt"
                            finetune_status = checkpoint_dir / f"{finetune_stem}_status.json"
                            finetune_log = checkpoint_dir / f"{finetune_stem}.log"
                            resume_finetune = None
                            if finetune_checkpoint.is_file():
                                try:
                                    resume_finetune = torch.load(
                                        finetune_checkpoint, map_location="cpu", weights_only=False
                                    )
                                except TypeError:
                                    resume_finetune = torch.load(
                                        finetune_checkpoint, map_location="cpu"
                                    )
                                monitor.log(f"恢复微调检查点：{finetune_checkpoint.name}")
                            train_model(
                                pruned, bundle["train_loader"], tune_cfg, device,
                                finetune_seed,
                                resume_state=resume_finetune,
                                checkpoint_file=str(finetune_checkpoint),
                                status_file=str(finetune_status),
                                log_file=str(finetune_log),
                            )
                        result_after = evaluate(pruned, bundle["test_loader"], device)
                        params = count_parameters(pruned)
                        macs = model_macs(pruned)
                        row = {
                            "seed": seed, "scoring_method": method, "layer": layer,
                            "prune_ratio": ratio, "strategy": strategy,
                            "accuracy": result_after["accuracy"],
                            "pre_finetune_accuracy": result_before["accuracy"],
                            "loss": result_after["loss"],
                            "parameters": params, "macs": macs,
                            "parameter_reduction": 1.0 - params / original_parameters,
                            "mac_reduction": 1.0 - macs / original_macs,
                            "mean_reconstruction_r2": metadata["mean_reconstruction_r2"],
                            "num_removed": len(metadata["removed_indices"]),
                            "per_class_accuracy": result_after["per_class_accuracy"],
                        }
                        rows.append(row)
                        completed_keys.add(_trial_key(row))
                        write_csv(str(results_csv), rows)
                        monitor.log(f"试验已完成：{method}/{layer}/{ratio:.0%}/{strategy}，accuracy={result_after['accuracy']:.4f}，累计结果={len(rows)}")
                        print(
                            f"  {method}/{layer}/{ratio:.0%}/{strategy}: "
                            f"acc={result_after['accuracy']:.4f}, params={params}"
                        )
                        meta_dir = ensure_dir(str(output_dir / "metadata"))
                        save_json(str(meta_dir / (
                            f"seed{seed}_{method}_{layer}_p{int(ratio*100)}_{strategy}.json"
                        )), metadata)

                        if visual_before is not None and visual_after is not None:
                            figure_path = (
                                output_dir / "visualizations" /
                                f"seed{seed}_{method}_{layer}_p{int(ratio*100)}.png"
                            )
                            save_merge_feature_figure(
                                visual_before, visual_after, metadata, str(figure_path),
                                max_donors=int(exp_cfg.get("visualize_channels", 4)),
                            )
                            visualization_count += 1
                        if bool(exp_cfg.get("save_pruned_models", False)):
                            model_dir = ensure_dir(str(output_dir / "pruned_models"))
                            model_path = model_dir / (
                                f"seed{seed}_{method}_{layer}_{int(ratio*100)}_{strategy}.pt"
                            )
                            torch.save({
                                "model_state": {k: v.detach().cpu() for k, v in pruned.state_dict().items()},
                                "metadata": metadata,
                                "seed": seed, "method": method, "layer": layer,
                                "prune_ratio": ratio, "strategy": strategy,
                            }, model_path)
                        del pruned
        del model

    write_csv(str(results_csv), rows)
    groups = {}
    for row in rows:
        if row["strategy"] == "baseline":
            continue
        key = (row["seed"], row["scoring_method"], row["layer"])
        groups.setdefault(key, []).append(row)
    for (seed, method, layer), group_rows in groups.items():
        plot_accuracy_curves(
            group_rows,
            str(output_dir / "plots" / f"seed{seed}_{method}_{layer}_accuracy.png"),
            f"{method} / {layer}: pruning and merging",
        )
    save_json(str(output_dir / "run_config.json"), config)
    monitor.log(f"实验二计算完成，结果目录：{output_dir}")
    return str(output_dir)


def _trial_key(row: dict) -> tuple:
    """生成实验二单条结果的唯一键，用于断点续跑时去重。"""
    return (
        int(row["seed"]),
        str(row["scoring_method"]),
        str(row["layer"]),
        round(float(row["prune_ratio"]), 6),
        str(row["strategy"]),
    )


def _read_previous_results(path: Path) -> list:
    """读取上次运行已原子写入的 CSV，并恢复数值字段类型。"""
    if not path.is_file():
        return []
    integer_fields = {"seed", "parameters", "macs", "num_removed"}
    float_fields = {
        "prune_ratio", "accuracy", "pre_finetune_accuracy", "loss",
        "parameter_reduction", "mac_reduction", "mean_reconstruction_r2",
    }
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key in integer_fields:
                if row.get(key, "") != "":
                    row[key] = int(float(row[key]))
            for key in float_fields:
                if row.get(key, "") != "":
                    row[key] = float(row[key])
            if row.get("per_class_accuracy"):
                try:
                    row["per_class_accuracy"] = json.loads(row["per_class_accuracy"])
                except (TypeError, ValueError):
                    row["per_class_accuracy"] = []
            rows.append(row)
    return rows
