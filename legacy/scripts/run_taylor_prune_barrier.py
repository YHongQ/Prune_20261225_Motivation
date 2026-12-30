#!/usr/bin/env python3
"""泰勒剪枝 + 同层相似分支合并下的准确率屏障（15 个插值系数）。

沿用实验一独立训练的 4 个模型与已保存的泰勒分数，逐层按同一剪枝率剪除低分通道，
保证每层剪除比例与跨模型分支数一致。测量四种条件（每个稀疏度 × 6 组模型对 × 15 个 alpha，
CIFAR-10 全部 10000 张测试集）：

  1. raw                         : 剪枝前原始模型直接插值；
  2. direct_prune                : 直接置零低分通道后，跨模型并集补齐插值；
  3. merged_prune                : 低分通道先按激活余弦相似度合并到自身模型同层最相似
                                   保留通道（生产层参数按泰勒重要性打分加权平均，
                                   下游权重贡献累加到接收通道），再并集补齐插值；
  4. merged_activation_sorted    : 在 3 的基础上，把保留通道按 ReLU 激活 |a_c| 降序
                                   重排对齐后再聚合；

空缺补齐规则：同一通道槽位若两模型都有则 alpha 插值；仅一者有则直接取该者参数；
皆无则置零。barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)。

示例：
  python scripts/run_taylor_prune_barrier.py --device cpu --workers 12 --threads-per-worker 8
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import torch

from prune_motivation.config import load_config
from prune_motivation.model import build_configured_model
from prune_motivation.taylor_merge import (
    LAYER_ORDER, build_pruned_state, extract_channel_statistics,
    union_interpolate_state_dicts,
)
from prune_motivation.utils import write_csv
from run_barrier_comparison import _barrier_value
from run_norm_scoring import _discover_seeds, _load_trained_model

VARIANTS = ("raw", "direct_prune", "merged_prune", "merged_activation_sorted")
VARIANT_LABELS = {
    "raw": "1_剪枝前",
    "direct_prune": "2_直接剪枝",
    "merged_prune": "3_相似合并后剪枝",
    "merged_activation_sorted": "4_合并+激活排序",
}
_WORKER = {}


def _ratio_tag(ratio: float) -> str:
    return f"r{int(round(ratio * 100)):03d}"


@torch.no_grad()
def _accuracy(model, x: torch.Tensor, y: torch.Tensor, state_dict: dict,
              device: torch.device, batch_size: int) -> float:
    model.load_state_dict(state_dict)
    model.eval()
    correct = 0
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size].to(device))
        correct += int((logits.argmax(dim=1) == y[start:start + batch_size].to(device)).sum().item())
    return correct / max(len(y), 1)


def _init_worker(cache_path: str, states_dir: str, model_cfg: dict,
                 alphas: list, batch_size: int, threads: int, device: str):
    _WORKER.clear()
    torch.set_num_threads(threads)
    data = torch.load(cache_path, map_location="cpu", weights_only=True)
    _WORKER.update({
        "X": data["X"], "Y": data["Y"],
        "states_dir": Path(states_dir),
        "model": build_configured_model(model_cfg).to(torch.device(device)).eval(),
        "alphas": list(alphas),
        "batch_size": int(batch_size),
        "device": torch.device(device),
        "cache": {},
    })


def _get_state(tag: str, variant: str, seed: int):
    key = (tag, variant, seed)
    cache = _WORKER["cache"]
    if key not in cache:
        if len(cache) >= 8:
            cache.clear()
        base = _WORKER["states_dir"]
        stem = "raw_raw" if variant == "raw" else f"{tag}_{variant}"
        sd = torch.load(base / f"{stem}_seed{seed}.pt",
                        map_location="cpu", weights_only=True)
        with np.load(base / f"{stem}_seed{seed}_mask.npz") as cached:
            keep = {layer: cached[layer].copy() for layer in LAYER_ORDER}
        cache[key] = (sd, keep)
    return cache[key]


def _run_task(task):
    """endpoint: 单个变体模型准确率；alphas: 一对模型的全部内部 alpha 准确率。"""
    kind = task[0]
    model, device = _WORKER["model"], _WORKER["device"]
    batch_size = _WORKER["batch_size"]
    if kind == "endpoint":
        _, tag, variant, seed = task
        sd, _ = _get_state(tag, variant, seed)
        return (task, _accuracy(model, _WORKER["X"], _WORKER["Y"], sd, device, batch_size))

    _, tag, variant, seed_a, seed_b = task
    sd_a, keep_a = _get_state(tag, variant, seed_a)
    sd_b, keep_b = _get_state(tag, variant, seed_b)
    accs = {}
    for alpha in _WORKER["alphas"]:
        if alpha <= 0.0 or alpha >= 1.0:
            continue
        if variant == "raw":
            interp = {
                key: float(alpha) * sd_a[key].float() + (1.0 - float(alpha)) * sd_b[key].float()
                if torch.is_floating_point(sd_a[key]) else sd_a[key].clone()
                for key in sd_a
            }
        else:
            interp = union_interpolate_state_dicts(sd_a, sd_b, keep_a, keep_b, alpha)
        accs[f"{float(alpha):.4f}"] = _accuracy(
            model, _WORKER["X"], _WORKER["Y"], interp, device, batch_size
        )
    return (task, accs)


def _load_calibration(config: dict, device: torch.device, max_samples: int) -> torch.Tensor:
    data_cfg = dict(config.get("dataset", {}))
    root = Path(data_cfg.get("root", "./data")).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    from torchvision import datasets, transforms
    from prune_motivation.data import CIFAR10_MEAN, CIFAR10_STD, stratified_split
    dataset = datasets.CIFAR10(
        root=str(root), train=True, download=False,
        transform=transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]),
    )
    indices = stratified_split(
        dataset.targets,
        int(data_cfg.get("train_samples", 45000)),
        int(data_cfg.get("score_samples", 500)),
        int(data_cfg.get("match_samples", 500)),
        seed=int(data_cfg.get("split_seed", 20261225)),
    )["score"][:max_samples]
    x = torch.stack([dataset[i][0] for i in indices])
    return x.to(device)


def main():
    parser = argparse.ArgumentParser(description="泰勒剪枝/相似合并/激活排序下的准确率屏障测量。")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--prune-ratios", nargs="+", type=float,
                        default=[0.10, 0.20, 0.30, 0.40, 0.50])
    parser.add_argument("--alpha-steps", type=int, default=15)
    parser.add_argument("--calib-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--threads-per-worker", type=int, default=8)
    parser.add_argument("--extra-score-sort", action="store_true",
                        help="额外测量按泰勒评分排序保留通道后的聚合结果")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    out_dir = output_root / "taylor_prune_barrier"
    states_dir = out_dir / "states"
    states_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or _discover_seeds(exp_dir)
    pairs = list(itertools.combinations(seeds, 2))
    ratios = [float(r) for r in args.prune_ratios]
    alphas = np.linspace(0.0, 1.0, int(args.alpha_steps))
    variants = list(VARIANTS) + (["merged_score_sorted"] if args.extra_score_sort else [])
    labels = dict(VARIANT_LABELS)
    labels["merged_score_sorted"] = "3b_合并+评分排序"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("警告：CUDA 不可用，回退 CPU", flush=True)
        device = torch.device("cpu")
    threads = args.threads_per_worker if device.type == "cpu" else 1
    torch.set_num_threads(min(threads, 8))
    os.environ["OMP_NUM_THREADS"] = str(max(1, threads))
    model_cfg = dict(config.get("model", {"name": "alexcifarnet", "num_classes": 10}))
    cache_path = exp_dir / "barrier_comparison" / "cifar10_test_cache.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"未找到测试集缓存：{cache_path}")

    print(f"[泰勒剪枝屏障] seeds={seeds} | pairs={pairs} | ratios={ratios} | "
          f"alphas={len(alphas)} | variants={variants} | device={device} | "
          f"workers={args.workers}×{threads}线程", flush=True)
    calibration_x = _load_calibration(config, device, args.calib_samples)
    print(f"[泰勒剪枝屏障] 校准集={len(calibration_x)} 张（held-out score 划分，无增强）", flush=True)

    for seed in seeds:
        model, loaded_cfg, _ = _load_trained_model(seed, exp_dir)
        model_cfg = loaded_cfg or model_cfg
        score_path = exp_dir / "scores" / f"seed_{seed}_taylor.npz"
        with np.load(score_path) as cached:
            scores = {layer: cached[layer].astype(np.float64) for layer in LAYER_ORDER}
        raw_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        probe_vectors, _raw_abs = extract_channel_statistics(
            raw_state, calibration_x, device, model_cfg
        )
        all_keep = {layer: np.ones(len(scores[layer]), dtype=bool) for layer in LAYER_ORDER}
        torch.save(raw_state, states_dir / f"raw_raw_seed{seed}.pt")
        np.savez_compressed(states_dir / f"raw_raw_seed{seed}_mask.npz", **all_keep)
        for ratio in ratios:
            tag = _ratio_tag(ratio)
            for variant in variants[1:]:
                merge = variant.startswith("merged")
                sort_by = ("activation" if variant.endswith("activation_sorted")
                           else "score" if variant.endswith("score_sorted") else None)
                act_abs = None
                if sort_by == "activation":
                    if merge:
                        pre_state, _ = build_pruned_state(
                            raw_state, scores, ratio, probe_vectors, _raw_abs,
                            merge=True, sort_by=None,
                        )
                    else:
                        pre_state = raw_state
                    _vec, act_abs = extract_channel_statistics(
                        pre_state, calibration_x, device, model_cfg
                    )
                state, info = build_pruned_state(
                    raw_state, scores, ratio, probe_vectors, act_abs,
                    merge=merge, sort_by=sort_by,
                )
                torch.save(state, states_dir / f"{tag}_{variant}_seed{seed}.pt")
                np.savez_compressed(states_dir / f"{tag}_{variant}_seed{seed}_mask.npz",
                                    **info["keep"])
        print(f"[泰勒剪枝屏障] seed={seed} 状态已保存", flush=True)

    def state_tag(ratio: float, variant: str) -> str:
        return "raw" if variant == "raw" else _ratio_tag(ratio)

    # 端点准确率与 raw 变体跨稀疏度复用，避免重复评估。
    tasks = []
    seen = set()
    for ratio in ratios:
        for variant in variants:
            t = state_tag(ratio, variant)
            for seed in seeds:
                key = ("endpoint", t, variant, seed)
                if key not in seen:
                    seen.add(key)
                    tasks.append(key)
    for ratio in ratios:
        for variant in variants:
            t = state_tag(ratio, variant)
            for seed_a, seed_b in pairs:
                key = ("alphas", t, variant, seed_a, seed_b)
                if key not in seen:
                    seen.add(key)
                    tasks.append(key)
    print(f"[泰勒剪枝屏障] 评估任务={len(tasks)}（端点+逐对 alpha，已去重）", flush=True)
    initargs = (str(cache_path), str(states_dir), dict(model_cfg),
                [float(a) for a in alphas], args.batch_size, threads, str(device))
    results = {}
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_worker, initargs=initargs,
    ) as executor:
        for done, (task, value) in enumerate(executor.map(_run_task, tasks, chunksize=1), 1):
            results[task] = value
            if done % 25 == 0 or done == len(tasks):
                print(f"[泰勒剪枝屏障] 进度 {done}/{len(tasks)}", flush=True)

    detail, pair_rows, summary_rows = {}, [], []
    for ratio in ratios:
        tag = _ratio_tag(ratio)
        for variant in variants:
            t = state_tag(ratio, variant)
            detail[f"{tag}|{variant}"] = {}
            for seed_a, seed_b in pairs:
                acc_a = results[("endpoint", t, variant, seed_a)]
                acc_b = results[("endpoint", t, variant, seed_b)]
                acc_map = results[("alphas", t, variant, seed_a, seed_b)]
                pa = {}
                for alpha in alphas:
                    acc = (acc_b if alpha <= 0.0 else acc_a if alpha >= 1.0
                           else acc_map[f"{float(alpha):.4f}"])
                    pa[f"{float(alpha):.4f}"] = {
                        "acc": acc,
                        "baseline": float(alpha) * acc_a + (1.0 - float(alpha)) * acc_b,
                        "barrier": _barrier_value(acc, acc_a, acc_b, float(alpha)),
                    }
                barrier = max(item["barrier"] for item in pa.values())
                interior = [pa[f"{float(a):.4f}"]["acc"] for a in alphas if 0.0 < a < 1.0]
                row = {
                    "prune_ratio": ratio, "variant": variant,
                    "seed_a": seed_a, "seed_b": seed_b,
                    "acc_a": acc_a, "acc_b": acc_b,
                    "interior_acc_mean": float(np.mean(interior)),
                    "interior_acc_min": float(np.min(interior)),
                    "barrier": barrier,
                }
                pair_rows.append(row)
                detail[f"{tag}|{variant}"][f"{seed_a}_vs_{seed_b}"] = {
                    **row, "per_alpha": pa,
                }
        for variant in variants:
            sub = [r for r in pair_rows
                   if r["prune_ratio"] == ratio and r["variant"] == variant]
            raw_sub = [r for r in pair_rows
                       if r["prune_ratio"] == ratio and r["variant"] == "raw"]
            b = np.asarray([r["barrier"] for r in sub], dtype=np.float64)
            a = np.asarray([r["interior_acc_mean"] for r in sub], dtype=np.float64)
            ep = np.asarray([v for r in sub for v in (r["acc_a"], r["acc_b"])], dtype=np.float64)
            rb = np.asarray([r["barrier"] for r in raw_sub], dtype=np.float64)
            ra = np.asarray([r["interior_acc_mean"] for r in raw_sub], dtype=np.float64)
            summary_rows.append({
                "prune_ratio": ratio, "variant": variant, "label": labels[variant],
                "num_pairs": len(sub),
                "endpoint_acc_mean": float(ep.mean()),
                "interior_acc_mean": float(a.mean()),
                "interior_acc_std": float(a.std(ddof=1)),
                "barrier_mean": float(b.mean()),
                "barrier_std": float(b.std(ddof=1)),
                "barrier_sem": float(b.std(ddof=1) / np.sqrt(len(b))),
                "barrier_delta_vs_raw": float(b.mean() - rb.mean()),
                "acc_delta_vs_raw": float(a.mean() - ra.mean()),
            })

    lines = [
        "=" * 112,
        "泰勒剪枝 + 同层相似分支合并：准确率与准确率屏障（CIFAR-10 全部 10000 张测试集，15 个 alpha）",
        "=" * 112,
        f"独立模型种子={seeds}；配对={pairs}；剪枝率={ratios}；校准集={args.calib_samples} 张；",
        "空缺补齐：二者皆有→alpha 插值，仅一者有→直接取该者，皆无→0；",
        "barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)",
        "",
    ]
    for ratio in ratios:
        lines.extend([
            f"--- 剪枝率 = {ratio:.2f}（每层保留约 {int(round(64*(1-ratio)))}/64 conv, "
            f"{int(round(384*(1-ratio)))}/384 fc1, {int(round(192*(1-ratio)))}/192 fc2）---",
            f"{'变体':>26} | {'端点准确率':>10} | {'插值准确率':>10} | {'准确率变化':>11} | "
            f"{'屏障均值':>9} | {'屏障std':>9} | {'屏障SEM':>9} | {'屏障变化':>10}",
            "-" * 112,
        ])
        for row in summary_rows:
            if row["prune_ratio"] != ratio:
                continue
            lines.append(
                f"{row['label'] + '(' + row['variant'] + ')':>26} | "
                f"{row['endpoint_acc_mean']:>10.5f} | {row['interior_acc_mean']:>10.5f} | "
                f"{row['acc_delta_vs_raw']:>+11.5f} | {row['barrier_mean']:>9.5f} | "
                f"{row['barrier_std']:>9.5f} | {row['barrier_sem']:>9.5f} | "
                f"{row['barrier_delta_vs_raw']:>+10.5f}"
            )
        lines.append("")
    report = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    write_csv(str(out_dir / "summary.csv"), summary_rows)
    write_csv(str(out_dir / "pairs.csv"), pair_rows)
    (out_dir / "details.json").write_text(json.dumps(
        {"seeds": seeds, "pairs": [list(p) for p in pairs],
         "prune_ratios": ratios, "alphas": [float(a) for a in alphas],
         "variants": variants, "labels": labels,
         "summary": summary_rows, "pairs_rows": pair_rows, "details": detail},
        indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
