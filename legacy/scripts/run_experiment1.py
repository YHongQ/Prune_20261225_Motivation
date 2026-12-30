#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prune_motivation.config import load_config
from prune_motivation.experiment1 import run_experiment1


def main():
    parser = argparse.ArgumentParser(
        description="运行实验一：逐层剪枝评分、按类别样本排序可视化，保存剪枝掩码与最终模型。"
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", choices=["cuda:0", "cuda:1"], default=None, help="覆盖 YAML 中的 GPU 设备设置。")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    run_experiment1(config, str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
