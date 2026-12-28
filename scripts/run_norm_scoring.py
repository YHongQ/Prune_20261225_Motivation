#!/usr/bin/env python3
"""在已有实验一输出上增量执行 L1 / L2 范数剪枝评分与逐样本通道可视化。

直接复用已训练好的模型检查点（不重新训练、不物理剪枝）：
  - 对每层每个输出通道/神经元计算 L1 / L2 权重范数评分；
  - 保存 scores/、masks/、models/ 与排名 CSV；
  - 按已保存的原始样本逐样本重绘排序通道特征图。

示例：
  python scripts/run_norm_scoring.py --output-dir output1 --device cuda:1
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch

from prune_motivation.channel_atlas import draw_per_sample_atlases
from prune_motivation.config import load_config
from prune_motivation.experiment1 import _build_masks, _save_method_artifacts
from prune_motivation.model import build_configured_model
from prune_motivation.scoring import VALID_METHODS, estimate_importance
from prune_motivation.utils import write_csv

NORM_METHODS = ("l1", "l2")


def _discover_seeds(exp_dir: Path):
    seeds = set()
    for path in (exp_dir.parent / "checkpoints").glob("alexcifarnet_seed_*.pt"):
        parts = path.stem.split("_")
        if parts[-1].isdigit():
            seeds.add(int(parts[-1]))
    for path in (exp_dir / "models").glob("seed_*_*.pt"):
        parts = path.stem.split("_")
        if len(parts) >= 3 and parts[1].isdigit():
            seeds.add(int(parts[1]))
    return sorted(seeds)


def _load_trained_model(seed: int, exp_dir: Path):
    ckpt_path = exp_dir.parent / "checkpoints" / f"alexcifarnet_seed_{seed}.pt"
    if ckpt_path.is_file():
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_config = checkpoint.get("model_config", {"name": "alexcifarnet", "num_classes": 10})
        training_config = checkpoint.get("training_config", {})
        state = checkpoint.get("model_state", checkpoint)
    else:
        # 回退：读取实验一已保存的任一（种子，算法）最终模型。
        candidates = sorted((exp_dir / "models").glob(f"seed_{seed}_*.pt"))
        if not candidates:
            raise FileNotFoundError(f"未找到 seed={seed} 的已训练模型：{ckpt_path}")
        checkpoint = torch.load(candidates[0], map_location="cpu", weights_only=True)
        model_config = checkpoint.get("model_config", {"name": "alexcifarnet", "num_classes": 10})
        training_config = checkpoint.get("training_config", {})
        state = checkpoint["model_state"]
    model = build_configured_model(model_config)
    model.load_state_dict(state)
    return model, model_config, training_config


def run_norm_scoring(config: dict, exp_dir: Path, seeds, methods,
                     device: str, channels_per_row=None, dpi: int = 100,
                     workers: int = 8, subdir: str = "visualization/sorted_channels_per_sample"):
    exp_dir = Path(exp_dir)
    prune_cfg = dict(config.get("pruning", {}))
    vis_cfg = dict(config.get("visualization", {}))
    keep_ratio = float(prune_cfg.get("keep_ratio", vis_cfg.get("keep_ratio", 1.0)))
    channels_per_row = int(channels_per_row or vis_cfg.get("channels_per_row", 8))
    target_device = torch.device(device)
    methods = [str(m).lower() for m in methods]
    invalid = [m for m in methods if m not in NORM_METHODS or m not in VALID_METHODS]
    if invalid:
        raise ValueError(f"Unsupported norm scoring method {invalid}; choose from {NORM_METHODS}.")

    csv_path = exp_dir / "score_rankings.csv"
    existing_rows = []
    if csv_path.is_file():
        import csv
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing_rows = [
                row for row in csv.DictReader(handle)
                if row.get("method", "").lower() not in methods
            ]
    ranking_rows = list(existing_rows)

    for seed in seeds:
        print(f"[L1/L2] seed={seed}: 载入已训练模型并计算范数评分", flush=True)
        model, model_cfg, train_cfg = _load_trained_model(seed, exp_dir)
        model = model.to(target_device).eval()
        scores_by_method = {}
        for method in methods:
            scores = estimate_importance(model, None, method, target_device)
            scores_by_method[method] = scores
            score_path = exp_dir / "scores" / f"seed_{seed}_{method}.npz"
            score_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(score_path, **scores)

            masks = _build_masks({method: scores}, keep_ratio)[method]
            mask_path, model_path = _save_method_artifacts(
                model, seed, method, masks, exp_dir, model_cfg, train_cfg
            )
            print(f"  已保存：{score_path.name}, {mask_path.name}, {model_path.name}", flush=True)
            for layer, values in scores.items():
                order = masks[f"{layer}_order"]
                keep_mask = masks[f"{layer}_keep_mask"]
                for rank, channel_id in enumerate(order):
                    ranking_rows.append({
                        "seed": seed, "layer": layer, "method": method,
                        "rank": rank, "channel_id": int(channel_id),
                        "score": float(values[int(channel_id)]),
                        "keep": bool(keep_mask[int(channel_id)]),
                    })
        del model
    write_csv(str(csv_path), ranking_rows)

    layers = vis_cfg.get("layers", ["conv1", "conv2", "fc1", "fc2"])
    print(f"[L1/L2] 逐样本重绘通道特征图：methods={methods}, seeds={seeds}", flush=True)
    paths = draw_per_sample_atlases(
        exp_dir=str(exp_dir), config=config, seeds=seeds, methods=methods,
        layers=layers, layout="per_sample_seed_method", output_subdir=subdir,
        channels_per_row=channels_per_row, dpi=dpi, device=str(target_device),
        workers=workers,
    )
    print(f"[L1/L2] 完成，共绘制 {len(paths)} 张单样本通道特征图；"
          f"目录：{exp_dir / subdir}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="在已有实验一输出上增量执行 L1/L2 范数评分并逐样本出图（不重训、不剪枝）。"
    )
    parser.add_argument("--output-dir", required=True,
                        help="实验输出根目录，例如 output1（其下包含 experiment1/）")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--methods", nargs="+", default=list(NORM_METHODS),
                        choices=list(NORM_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--device", default=None, help="覆盖设备，例如 cuda:1 或 cpu")
    parser.add_argument("--keep-ratio", type=float, default=None)
    parser.add_argument("--channels-per-row", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subdir", default="visualization/sorted_channels_per_sample")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.keep_ratio is not None:
        config.setdefault("pruning", {})["keep_ratio"] = args.keep_ratio
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    seeds = args.seeds or _discover_seeds(exp_dir)
    if not seeds:
        raise RuntimeError("未发现任何已训练模型种子。")
    device = args.device or config.get("device", "cuda:1")
    run_norm_scoring(
        config, exp_dir, seeds, args.methods, device,
        channels_per_row=args.channels_per_row, dpi=args.dpi,
        workers=args.workers, subdir=args.subdir,
    )


if __name__ == "__main__":
    main()
