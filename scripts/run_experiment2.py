#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prune_motivation.config import load_config
from prune_motivation.experiment2 import run_experiment2


def main():
    parser = argparse.ArgumentParser(description="Run experiment 2: structured pruning vs. merging.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment2.yaml"))
    parser.add_argument("--device", choices=["cuda:0", "cuda:1"], default=None, help="覆盖 YAML 中的 GPU 设备设置。")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    run_experiment2(config, str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
