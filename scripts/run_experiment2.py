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
    args = parser.parse_args()
    config = load_config(args.config)
    run_experiment2(config, str(PROJECT_ROOT))


if __name__ == "__main__":
    main()
