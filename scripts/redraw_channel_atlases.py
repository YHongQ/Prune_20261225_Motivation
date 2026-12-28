#!/usr/bin/env python3
"""基于已保存的模型、掩码与样本，逐样本重新绘制按剪枝评分排序的通道特征图。

每个样本单独前向、单独出图，不再把多个样本的特征做平均或混合。

示例：
  python scripts/redraw_channel_atlases.py --output-dir output1
  python scripts/redraw_channel_atlases.py --output-dir output1 --layout per_sample
  python scripts/redraw_channel_atlases.py --output-dir output1 --seeds 11 --sample-count 3
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prune_motivation.channel_atlas import draw_per_sample_atlases
from prune_motivation.config import load_config


def main():
    parser = argparse.ArgumentParser(
        description="逐样本重绘按剪枝评分排序的通道特征图（不混合样本特征）。"
    )
    parser.add_argument("--output-dir", required=True,
                        help="实验输出根目录，例如 output1（其下应包含 experiment1/）")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--layout", choices=["per_sample_seed_method", "per_sample"],
                        default="per_sample_seed_method",
                        help="per_sample_seed_method: 每(样本,种子,算法)一张；"
                             "per_sample: 每样本一张(含全部模型与算法)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="只绘制指定种子，默认全部已保存种子")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="只绘制指定评分算法，默认全部已保存算法")
    parser.add_argument("--sample-start", type=int, default=0,
                        help="从第几个样本开始（0-based）")
    parser.add_argument("--sample-count", type=int, default=None,
                        help="绘制多少个样本，默认全部")
    parser.add_argument("--sample-positions", nargs="+", type=int, default=None,
                        help="显式指定样本位置列表（0-based），覆盖 start/count")
    parser.add_argument("--channels-per-row", type=int, default=None,
                        help="每行通道数，默认取配置文件 visualization.channels_per_row")
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--device", default=None, help="覆盖设备，例如 cuda:1 或 cpu")
    parser.add_argument("--workers", type=int, default=8,
                        help="并行出图进程数（默认 8，仅 per_sample_seed_method 生效）")
    parser.add_argument("--subdir", default="visualization/sorted_channels_per_sample",
                        help="输出子目录（相对于 experiment1/）")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"

    if args.sample_positions is not None:
        positions = list(args.sample_positions)
    else:
        import torch
        samples = torch.load(
            exp_dir / "visualization" / "samples" / "samples.pt",
            map_location="cpu", weights_only=True,
        )
        total = len(samples["indices"])
        end = total if args.sample_count is None else min(total, args.sample_start + args.sample_count)
        positions = list(range(args.sample_start, end))

    paths = draw_per_sample_atlases(
        exp_dir=str(exp_dir),
        config=config,
        seeds=args.seeds,
        methods=args.methods,
        sample_positions=positions,
        layout=args.layout,
        output_subdir=args.subdir,
        channels_per_row=args.channels_per_row,
        dpi=args.dpi,
        device=args.device,
        workers=args.workers,
    )
    print(f"已重绘 {len(paths)} 张单样本通道特征图；目录：{exp_dir / args.subdir}")


if __name__ == "__main__":
    main()
