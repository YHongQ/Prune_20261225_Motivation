#!/usr/bin/env python3
"""按三份原始剪枝源码重新计算评分/掩码，并生成精简版通道可视化。

与原始源码对齐的评分：
  - taylor      : Taylor_pruning (CVPR2019) method 0, (W * dL/dW)^2 按输出滤波器求和
  - group_fisher: Group Fisher (ICML2021), sum_b (sum_spatial a * dL/da)^2
  - hrank       : HRank (CVPR2020), ReLU 输出特征图矩阵秩均值

校准数据统一使用训练集（与三份源码一致），默认取前 640 张增强样本
（与 HRank --limit 5 × batch 128 一致）。

可视化范围：
  - 每个类别只取第一个可视化样本；
  - 仅 conv1 / conv2 绘制单样本通道特征图；
  - fc1 / fc2 不绘制特征，只输出二值剪枝掩码（KEEP/PRUNE）与完整掩码文件。

示例：
  python scripts/run_source_aligned_scoring.py --output-dir outputs --device cuda:1
"""
import argparse
import csv
import gc
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import torch

from prune_motivation.channel_atlas import _load_method_artifact, _load_samples
from prune_motivation.config import load_config
from prune_motivation.data import build_cifar10_bundle
from prune_motivation.experiment1 import _build_masks, _save_method_artifacts
from prune_motivation.model import PROBE_MODULES, SUPPORTED_LAYERS, build_configured_model
from prune_motivation.plotting import plot_multi_layer_channel_atlas
from prune_motivation.scoring import VALID_METHODS, estimate_importance
from prune_motivation.utils import write_csv
from prune_motivation.visualization import capture_probe_feature_batch
from run_norm_scoring import _discover_seeds, _load_trained_model

SOURCE_METHODS = ("taylor", "hrank", "group_fisher")
VISUAL_LAYERS = ("conv1", "conv2")
FC_LAYERS = ("fc1", "fc2")
_WORKER_STATE = {}


def _first_sample_per_class(samples):
    """按类别顺序取每个类别在 samples.pt 中出现的第一个样本位置。"""
    classes = samples["classes"].tolist()
    seen = set()
    positions = []
    for pos, cls in enumerate(classes):
        cls = int(cls)
        if cls not in seen:
            seen.add(cls)
            positions.append(pos)
    return positions


def _spearman_corr(a, b):
    """无 scipy 依赖的 Spearman 秩相关系数。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size < 2:
        return float("nan")

    def ranks(values):
        order = np.argsort(values, kind="mergesort")
        out = np.empty(values.size, dtype=np.float64)
        out[order] = np.arange(values.size, dtype=np.float64)
        return out

    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / denom) if denom > 0 else float("nan")


def _top_k_overlap(old_scores, new_scores, k: int = 10):
    old_top = set(np.argsort(-np.asarray(old_scores, dtype=np.float64))[:k].tolist())
    new_top = set(np.argsort(-np.asarray(new_scores, dtype=np.float64))[:k].tolist())
    return len(old_top & new_top) / float(k)


def _write_fc_mask_report(exp_dir: Path, seed: int, method: str,
                          masks: dict, scores: dict, keep_ratio: float):
    """为全连接层输出剪枝掩码文本报告（不绘制激活特征）。"""
    out_dir = exp_dir / "fc_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "=" * 78,
        f"全连接层剪枝掩码报告 | seed={seed} | method={method} | keep_ratio={keep_ratio:.3f}",
        "=" * 78,
    ]
    for layer in FC_LAYERS:
        if f"{layer}_order" not in masks or layer not in scores:
            lines.append(f"\n[{layer}] 该评分算法不覆盖全连接层，无剪枝掩码。")
            continue
        order = masks[f"{layer}_order"]
        keep = masks[f"{layer}_keep_mask"]
        values = scores[layer]
        n = int(values.size)
        kept = int(keep.sum())
        lines.append(
            f"\n[{layer}] 通道数={n}, 保留={kept}, 剪除={n - kept}, "
            f"保留掩码(按原通道编号)='{''.join('1' if flag else '0' for flag in keep)}'"
        )
        lines.append("按评分降序的前 10 名与末 10 名：")
        for rank in list(range(min(10, n))) + list(range(max(0, n - 10), n)):
            cid = int(order[rank])
            lines.append(
                f"  r{rank:>3} #{cid:>3} score={values[cid]:.6f} "
                f"mask={'KEEP' if keep[cid] else 'PRUNE'}"
            )
    path = out_dir / f"seed_{seed}_{method}_fc_masks.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _init_worker(exp_dir: str, channels_per_row: int, dpi: int,
                 device: str, out_dir: str, layers: list):
    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "exp_dir": Path(exp_dir),
        "samples": _load_samples(Path(exp_dir)),
        "channels_per_row": channels_per_row,
        "dpi": dpi,
        "device": torch.device(device),
        "out_dir": Path(out_dir),
        "layers": list(layers),
        "models": {},
    })


def _render_one_task(pos: int, seed: int, method: str) -> str:
    """工作进程：对单个样本前向一次，只绘制 conv1/conv2 特征，FC 层只画掩码。"""
    state = _WORKER_STATE
    key = (seed, method)
    if key not in state["models"]:
        model, masks = _load_method_artifact(state["exp_dir"], seed, method)
        state["models"][key] = (model.to(state["device"]).eval(), masks)
    model, masks = state["models"][key]
    sample_tensor = state["samples"]["tensors"][pos:pos + 1].to(state["device"])
    specs = []
    with torch.no_grad():
        model.eval()
        for layer in state["layers"]:
            order_key, score_key, mask_key = (
                f"{layer}_order", f"{layer}_scores", f"{layer}_keep_mask"
            )
            if order_key not in masks or score_key not in masks:
                continue
            if layer in VISUAL_LAYERS:
                activation = capture_probe_feature_batch(
                    model, sample_tensor, layer, state["device"]
                )[0]
                specs.append({
                    "layer": layer,
                    "features": activation.cpu().numpy(),
                    "order": masks[order_key],
                    "scores": masks[score_key],
                    "channels_per_row": state["channels_per_row"],
                    "mask_only": False,
                })
            else:
                specs.append({
                    "layer": f"{layer} (仅掩码)",
                    "features": [],
                    "order": masks[order_key],
                    "scores": masks[score_key],
                    "keep_mask": masks.get(mask_key),
                    "channels_per_row": state["channels_per_row"],
                    "mask_only": True,
                })
    cls = int(state["samples"]["classes"][pos])
    global_idx = int(state["samples"]["indices"][pos])
    filename = f"sample{pos:02d}_class{cls}_idx{global_idx}_seed{seed}_{method}.png"
    path = state["out_dir"] / filename
    plot_multi_layer_channel_atlas(
        specs, str(path),
        title=f"seed {seed} | {method} | 单样本 类别{cls} / 样本#{global_idx}"
              f" | conv1/conv2 特征 + fc1/fc2 剪枝掩码（r0=最高分）",
        dpi=state["dpi"],
    )
    return str(path)


def _render_one_task_tuple(task):
    return _render_one_task(*task)


def _draw_corrected_atlases(exp_dir: Path, seeds, methods, device: str,
                            channels_per_row: int, dpi: int, workers: int,
                            subdir: str):
    samples = _load_samples(exp_dir)
    positions = _first_sample_per_class(samples)
    print(f"[源码对齐] 每类别取第一个样本：positions={positions}，"
          f"classes={[int(samples['classes'][p]) for p in positions]}", flush=True)
    out_dir = exp_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(pos, seed, method) for pos in positions
             for seed in seeds for method in methods]
    initargs = (str(exp_dir), channels_per_row, dpi, str(device),
                str(out_dir), list(SUPPORTED_LAYERS))
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=initargs,
        ) as executor:
            paths = list(executor.map(_render_one_task_tuple, tasks, chunksize=1))
    else:
        _init_worker(*initargs)
        paths = [_render_one_task(*task) for task in tasks]
    print(f"[源码对齐] 完成，共绘制 {len(paths)} 张图；目录：{out_dir}", flush=True)
    return paths


def run_source_aligned(config: dict, exp_dir: Path, seeds, methods,
                       device: str, calib_samples: int, keep_ratio: float,
                       channels_per_row: int, dpi: int, workers: int,
                       subdir: str, visualize: bool = True):
    exp_dir = Path(exp_dir)
    target_device = torch.device(device)
    data_cfg = dict(config.get("dataset", config.get("data", {})))
    data_root = Path(data_cfg.get("root", "./data")).expanduser()
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    data_cfg["root"] = str(data_root.resolve())
    model_cfg = dict(config.get("model", {}))
    train_cfg = dict(config.get("training", {}))

    print(f"[源码对齐] 加载 CIFAR-10 数据集：{data_cfg['root']}", flush=True)
    bundle = build_cifar10_bundle(
        data_cfg, split_seed=int(data_cfg.get("split_seed", 2026))
    )
    # 与三份原始源码一致，使用带增强的训练划分作为评分校准集。
    torch.manual_seed(int(data_cfg.get("split_seed", 2026)))
    calibration = []
    for images, labels in bundle["train_loader"]:
        for index in range(images.size(0)):
            calibration.append((images[index:index + 1], labels[index:index + 1]))
            if len(calibration) >= calib_samples:
                break
        if len(calibration) >= calib_samples:
            break
    if not calibration:
        raise RuntimeError("校准集为空。")
    print(f"[源码对齐] 校准样本={len(calibration)}（训练集增强样本）", flush=True)

    legacy_dir = exp_dir / "scores_legacy"
    csv_path = exp_dir / "score_rankings.csv"
    existing_rows = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing_rows = [
                row for row in csv.DictReader(handle)
                if row.get("method", "").lower() not in methods
            ]
    ranking_rows = list(existing_rows)
    comparison_rows = []

    for seed in seeds:
        print(f"[源码对齐] seed={seed}: 载入已训练模型并计算 {list(methods)}", flush=True)
        model, loaded_model_cfg, loaded_train_cfg = _load_trained_model(seed, exp_dir)
        model = model.to(target_device).eval()
        cfg_for_save = loaded_model_cfg or model_cfg
        train_for_save = loaded_train_cfg or train_cfg
        for method in methods:
            scores = estimate_importance(
                model, calibration, method, target_device, max_samples=len(calibration)
            )
            score_path = exp_dir / "scores" / f"seed_{seed}_{method}.npz"
            score_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(score_path, **scores)

            masks = _build_masks({method: scores}, keep_ratio)[method]
            mask_path, model_path = _save_method_artifacts(
                model, seed, method, masks, exp_dir, cfg_for_save, train_for_save
            )
            _write_fc_mask_report(exp_dir, seed, method, masks, scores, keep_ratio)
            print(f"  已保存：scores/{score_path.name}, masks/{mask_path.name}, "
                  f"models/{model_path.name}", flush=True)

            legacy_path = legacy_dir / f"seed_{seed}_{method}.npz"
            if legacy_path.is_file():
                with np.load(legacy_path) as legacy:
                    for layer in SUPPORTED_LAYERS:
                        if layer not in scores or layer not in legacy:
                            continue
                        old = legacy[layer]
                        new = scores[layer]
                        comparison_rows.append({
                            "seed": seed, "method": method, "layer": layer,
                            "spearman": _spearman_corr(old, new),
                            "top10_overlap": _top_k_overlap(old, new, k=10),
                        })

            for layer in SUPPORTED_LAYERS:
                if layer not in scores:
                    continue
                order = masks[f"{layer}_order"]
                keep = masks[f"{layer}_keep_mask"]
                for rank, channel_id in enumerate(order):
                    ranking_rows.append({
                        "seed": seed, "layer": layer, "method": method,
                        "rank": rank, "channel_id": int(channel_id),
                        "score": float(scores[layer][int(channel_id)]),
                        "keep": bool(keep[int(channel_id)]),
                    })
        del model
    write_csv(str(csv_path), ranking_rows)

    # 释放带 persistent_workers 的 DataLoader，避免干扰后续 spawn 绘图进程。
    del bundle
    gc.collect()

    if comparison_rows:
        lines = [
            "=" * 78,
            "原始（旧实现）vs 源码对齐（新实现）评分排序对比",
            "=" * 78,
            f"校准集：训练集前 {len(calibration)} 张（带增强）；旧实现：留出 score 划分 500 张",
            f"{'seed':>5} | {'method':>12} | {'layer':>6} | {'Spearman':>10} | {'Top10重叠':>10}",
            "-" * 54,
        ]
        for row in comparison_rows:
            lines.append(
                f"{row['seed']:>5} | {row['method']:>12} | {row['layer']:>6} | "
                f"{row['spearman']:>10.4f} | {row['top10_overlap']:>10.2f}"
            )
        report = exp_dir / "corrected_scoring_report.txt"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_csv(str(exp_dir / "corrected_scoring_report.csv"), comparison_rows)
        print(f"[源码对齐] 新旧评分对比报告：{report}", flush=True)

    paths = []
    if visualize:
        paths = _draw_corrected_atlases(
            exp_dir, seeds, methods, str(target_device),
            channels_per_row, dpi, workers, subdir,
        )
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="按三份原始剪枝源码重新评分/输出掩码，并按新要求绘制卷积特征+FC掩码。"
    )
    parser.add_argument("--output-dir", default="outputs",
                        help="实验输出根目录（其下包含 experiment1/）")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", default=None, help="覆盖设备，例如 cuda:1 或 cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=list(SOURCE_METHODS),
                        choices=list(VALID_METHODS))
    parser.add_argument("--calib-samples", type=int, default=640,
                        help="校准样本数（默认 640 = HRank --limit 5 × batch 128）")
    parser.add_argument("--keep-ratio", type=float, default=None,
                        help="剪枝保留比例；默认沿用配置 pruning.keep_ratio")
    parser.add_argument("--channels-per-row", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--subdir", default="visualization/corrected_channels_per_sample")
    parser.add_argument("--no-visualization", action="store_true")
    parser.add_argument("--visualization-only", action="store_true",
                        help="跳过评分与掩码重算，仅按已保存掩码重绘新图")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    seeds = args.seeds or _discover_seeds(exp_dir)
    if not seeds:
        raise RuntimeError("未发现任何已训练模型种子。")
    keep_ratio = float(
        args.keep_ratio
        if args.keep_ratio is not None
        else config.get("pruning", {}).get("keep_ratio", 1.0)
    )
    device = args.device or config.get("device", "cuda:1")
    if args.visualization_only:
        _draw_corrected_atlases(
            exp_dir, seeds, args.methods, device,
            args.channels_per_row, args.dpi, args.workers, args.subdir,
        )
        return
    run_source_aligned(
        config, exp_dir, seeds, args.methods, device,
        calib_samples=args.calib_samples, keep_ratio=keep_ratio,
        channels_per_row=args.channels_per_row, dpi=args.dpi,
        workers=args.workers, subdir=args.subdir,
        visualize=not args.no_visualization,
    )


if __name__ == "__main__":
    main()
