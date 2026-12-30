#!/usr/bin/env python
"""阶段一启动入口：按配置对每个随机种子独立训练并保存最终模型。

用法：
  python scripts/stage1_train.py --config configs/cifar10_alexcifarnet.yaml
  python scripts/stage1_train.py --allow-cpu --device cpu --epochs 2   # 冒烟测试
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from prune_motivation.config import load_config, run_dirs, task_key, validate_config
from prune_motivation.registry import build_model, get_dataset_spec
from prune_motivation.train import evaluate, load_or_train
from prune_motivation.utils import (
    RunMonitor, StageLock, device_summary, ensure_dir, resolve_device, save_json,
    write_csv,
)


def parse_args():
    parser = argparse.ArgumentParser(description="阶段一：独立随机种子训练")
    parser.add_argument("--config", default="configs/cifar10_alexcifarnet.yaml",
                        help="实验配置文件路径")
    parser.add_argument("--device", default=None, help="覆盖配置中的 device")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="允许在 CPU 上运行（仅用于冒烟测试）")
    parser.add_argument("--seed", type=int, default=None, help="仅训练指定随机种子")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练 epoch 数")
    parser.add_argument("--force-retrain", action="store_true", help="强制重新训练")
    parser.add_argument("--no-train-if-missing", action="store_true",
                        help="缺少完整模型时报错而不是训练")
    parser.add_argument("--wait-lock", action="store_true",
                        help="若同任务已在运行则排队等待阶段锁（默认直接报错退出）")
    parser.add_argument("--lock-timeout", type=float, default=0.0,
                        help="等待阶段锁的最长秒数，0 表示无限等待（需配合 --wait-lock）")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    validate_config(config)
    if args.device:
        config["device"] = args.device
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.force_retrain:
        config["training"]["force_retrain"] = True
    if args.no_train_if_missing:
        config["training"]["train_if_missing"] = False
    seeds = [args.seed] if args.seed is not None else list(config["training"]["seeds"])

    dirs = run_dirs(config)
    train_dir = ensure_dir(dirs["train"])
    monitor = RunMonitor(str(train_dir), f"stage1_train:{task_key(config)}")
    device = resolve_device(config.get("device", "cuda:1"), allow_cpu=args.allow_cpu)
    info = device_summary(device)
    monitor.start(config=config["config_file"], task=task_key(config),
                  device_info=info, seeds=seeds,
                  training_config=config["training"], train_dir=str(train_dir))
    monitor.log(f"设备={info['device']} ({info['gpu_name']}) | 种子={seeds} "
                f"| epochs={config['training'].get('epochs')} | 输出目录={train_dir}")

    try:
        spec = get_dataset_spec(config)
        bundle = spec.builder(config)
        training_cfg = dict(config["training"])
        num_classes = int(config.get("model", {}).get("num_classes", spec.num_classes))
        monitor.log(f"数据集={spec.name} | 模型={config['model']['name']} | 类别数={num_classes}")

        rows = []
        for done, seed in enumerate(seeds, start=1):
            monitor.log(f"开始处理 seed={seed} ({done}/{len(seeds)})")
            model = build_model(config)
            model = load_or_train(
                seed=seed, train_dir=str(train_dir), train_loader=bundle["train_loader"],
                training_config=training_cfg, device=device,
                train_if_missing=bool(training_cfg.get("train_if_missing", True)),
                force_retrain=bool(training_cfg.get("force_retrain", False)),
                model_factory=lambda: build_model(config),
                allow_cpu=args.allow_cpu,
            )
            test_metrics = evaluate(model, bundle["test_loader"], device, num_classes)
            row = {
                "seed": int(seed),
                "test_accuracy": test_metrics["accuracy"],
                "test_loss": test_metrics["loss"],
                "test_count": test_metrics["count"],
                "checkpoint": str(train_dir / f"seed_{seed}.pt"),
            }
            rows.append(row)
            monitor.log_progress(
                done, len(seeds),
                f"seed={seed} 完成 | 测试准确率={test_metrics['accuracy']:.5f} "
                f"| loss={test_metrics['loss']:.5f}",
                last_seed=int(seed), last_test_accuracy=test_metrics["accuracy"],
            )
        write_csv(str(train_dir / "train_summary.csv"), rows)
        save_json(str(train_dir / "train_summary.json"), {
            "task": task_key(config), "config": config["config_file"],
            "device_info": info, "seeds": seeds, "results": rows,
        })
        monitor.complete(seeds=seeds, num_models=len(rows),
                         mean_test_accuracy=sum(r["test_accuracy"] for r in rows) / max(len(rows), 1))
    except KeyboardInterrupt:
        monitor.interrupt()
        raise
    except Exception as exc:
        monitor.fail(exc)
        raise


if __name__ == "__main__":
    _args = parse_args()
    with StageLock(str(run_dirs(load_config(_args.config))["train"]), "stage1_train").acquire(
        wait=_args.wait_lock, timeout=_args.lock_timeout
    ):
        main()
