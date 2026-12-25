#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prune_motivation.config import load_config
from prune_motivation.data import build_cifar10_bundle
from prune_motivation.train import load_or_train
from prune_motivation.utils import device_summary, resolve_device


def main():
    parser = argparse.ArgumentParser(description="Pre-train one or more AlexCifarNet seeds.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--seeds", default=None, help="Comma-separated seed list; defaults to training.seeds.")
    parser.add_argument("--device", choices=["cuda:0", "cuda:1"], default=None, help="指定训练 GPU，默认读取 YAML（通常为 cuda:1）。")
    parser.add_argument("--force-retrain", action="store_true", help="忽略已有模型和断点，重新开始训练。")
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = dict(config.get("data", {}))
    data_root = Path(data_cfg.get("root", "./data")).expanduser()
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    data_cfg["root"] = str(data_root.resolve())
    training_cfg["_data_signature"] = {
        key: data_cfg.get(key)
        for key in ("root", "split_seed", "train_samples", "batch_size", "num_workers")
    }
    training_cfg = dict(config.get("training", {}))
    seeds = ([int(x.strip()) for x in args.seeds.split(",") if x.strip()]
             if args.seeds else [int(x) for x in training_cfg.get("seeds", [11])])
    output_dir = Path(config.get("output_dir", "./outputs")).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    device = resolve_device(args.device or config.get("device", "cuda:1"))
    print(f"训练设备：{device} | GPU 信息：{device_summary(device)}", flush=True)
    bundle = build_cifar10_bundle(data_cfg, split_seed=int(data_cfg.get("split_seed", 2026)))
    for seed in seeds:
        print(f"训练/检查点任务：seed={seed}", flush=True)
        load_or_train(seed, str(output_dir), bundle["train_loader"], training_cfg, device, True, args.force_retrain)
    print(f"Checkpoints saved under {output_dir / 'checkpoints'}")


if __name__ == "__main__":
    main()
