#!/usr/bin/env python3
"""按同一个样本的激活绝对值 |a_c| 排序后，在全测试集上测量插值准确率屏障。

口径：
  - 排序依据：每类别第一个可视化样本（共 10 组），两模型对同一组样本前向，
    取各层 ReLU 激活逐通道 |a_c| 均值降序排列，同步重排生成/消费层；
  - 评估：CIFAR-10 全部 10000 张测试集，4 个模型两两组合（6 对）× 15 个 alpha；
  - 指标：barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)；
  - 多组测量：10 组排序依据 × 6 对 = 60 个屏障值，给出均值、标准差与标准误差，
    与排序前（原始参数直接插值）在同一全测试集上的结果对比。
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
from prune_motivation.model import SUPPORTED_LAYERS, build_configured_model
from prune_motivation.rank_alignment import rank_channels_descending
from prune_motivation.utils import write_csv
from run_barrier_comparison import _barrier_value, _interpolate_state_dicts, permute_state_dict
from run_norm_scoring import _discover_seeds, _load_trained_model
from run_single_sample_activation_barrier import _activation_abs_scores
from run_source_aligned_scoring import _first_sample_per_class, _load_samples

_WORKER_STATE = {}


def _init_worker(exp_dir: str, cache_path: str, model_cfg: dict,
                 sample_positions: list, batch_size: int, threads: int, device: str):
    _WORKER_STATE.clear()
    torch.set_num_threads(threads)
    data = torch.load(cache_path, map_location="cpu", weights_only=True)
    vis = torch.load(Path(exp_dir) / "visualization" / "samples" / "samples.pt",
                     map_location="cpu", weights_only=True)
    _WORKER_STATE.update({
        "exp_dir": Path(exp_dir),
        "X": data["X"], "Y": data["Y"],
        "vis_tensors": vis["tensors"],
        "sample_positions": list(sample_positions),
        "model_cfg": dict(model_cfg),
        "batch_size": int(batch_size),
        "device": torch.device(device),
        "model": build_configured_model(model_cfg).to(torch.device(device)).eval(),
        "states": {},
    })


@torch.no_grad()
def _accuracy(state_dict: dict) -> float:
    state = _WORKER_STATE
    model = state["model"]
    model.load_state_dict(state_dict)
    model.eval()
    x, y = state["X"], state["Y"]
    device, batch_size = state["device"], state["batch_size"]
    correct = 0
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size].to(device))
        correct += int((logits.argmax(dim=1) == y[start:start + batch_size].to(device)).sum().item())
    return correct / max(len(y), 1)


def _get_state(seed: int, variant: str) -> dict:
    """variant='raw' 或 'sample{位置}'（按该位置样本的激活 |a_c| 排序）。"""
    state = _WORKER_STATE
    key = (seed, variant)
    if key in state["states"]:
        return state["states"][key]
    if variant == "raw":
        model, _, _ = _load_trained_model(seed, state["exp_dir"])
        sd = model.state_dict()
    else:
        raw = _get_state(seed, "raw")
        pos = int(variant.split("sample")[1])
        sample_x = state["vis_tensors"][pos:pos + 1]
        scores = _activation_abs_scores(
            state["model"], raw, sample_x, state["device"]
        )
        orders = {
            layer: rank_channels_descending(scores[layer])[0]
            for layer in SUPPORTED_LAYERS if layer in scores
        }
        sd = permute_state_dict(raw, orders)
    state["states"][key] = {k: v.detach().cpu() for k, v in sd.items()}
    return state["states"][key]


def _run_task(task):
    if task[0] == "endpoint":
        _, seed = task
        return (task, _accuracy(_get_state(seed, "raw")))
    _, variant, seed_a, seed_b, alpha = task
    sd = _interpolate_state_dicts(
        _get_state(seed_a, variant), _get_state(seed_b, variant), alpha
    )
    return (task, _accuracy(sd))


def main():
    parser = argparse.ArgumentParser(
        description="按同一样本激活 |a_c| 排序后，全测试集插值准确率屏障多组测量。"
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--alpha-steps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    seeds = args.seeds or _discover_seeds(exp_dir)
    if len(seeds) < 2:
        raise RuntimeError("至少需要 2 个已训练模型种子。")
    device = args.device or config.get("device", "cuda:1")
    if device != "cpu" and not torch.cuda.is_available():
        print(f"警告：{device} 不可用，回退到 cpu", flush=True)
        device = "cpu"
    threads = args.threads_per_worker if device == "cpu" else 1
    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    out_dir = exp_dir / "activation_sorted_test_barrier"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = exp_dir / "barrier_comparison" / "cifar10_test_cache.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(f"未找到测试集缓存：{cache_path}")

    samples = _load_samples(exp_dir)
    positions = _first_sample_per_class(samples)
    sample_classes = [int(samples["classes"][p]) for p in positions]
    sample_indices = [int(samples["indices"][p]) for p in positions]
    alphas = np.linspace(0.0, 1.0, int(args.alpha_steps))
    pairs = list(itertools.combinations(seeds, 2))
    variants = ["raw"] + [f"sample{pos}" for pos in positions]
    print(f"[激活排序屏障] 排序依据样本={positions}（类别={sample_classes}）；"
          f"评估=CIFAR-10 全部 10000 张测试集；配对={pairs}", flush=True)

    # 端点准确率与排列无关（已验证函数等价），只评估 4 个原始端点即可。
    tasks = [("endpoint", seed) for seed in seeds]
    for variant in variants:
        for seed_a, seed_b in pairs:
            for alpha in alphas:
                if alpha <= 0.0 or alpha >= 1.0:
                    continue
                tasks.append(("alpha", variant, seed_a, seed_b, float(alpha)))
    print(f"[激活排序屏障] 变体={len(variants)}，总评估任务={len(tasks)}，"
          f"workers={args.workers}", flush=True)

    results = {}
    initargs = (
        str(exp_dir), str(cache_path),
        dict(config.get("model", {"name": "alexcifarnet", "num_classes": 10})),
        positions, args.batch_size, threads, str(device),
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=initargs,
    ) as executor:
        for done, (task, value) in enumerate(
            executor.map(_run_task, tasks, chunksize=1), start=1
        ):
            results[task] = float(value)
            if done % 100 == 0 or done == len(tasks):
                print(f"[激活排序屏障] 进度 {done}/{len(tasks)}", flush=True)

    endpoint_acc = {seed: results[("endpoint", seed)] for seed in seeds}
    detail = {}
    rows = []
    for variant in variants:
        detail[variant] = {}
        for seed_a, seed_b in pairs:
            acc_a, acc_b = endpoint_acc[seed_a], endpoint_acc[seed_b]
            per_alpha = {}
            for alpha in alphas:
                acc = (acc_b if alpha <= 0.0 else acc_a if alpha >= 1.0
                       else results[("alpha", variant, seed_a, seed_b, float(alpha))])
                per_alpha[f"{float(alpha):.4f}"] = {
                    "acc": acc,
                    "baseline": float(alpha) * acc_a + (1.0 - float(alpha)) * acc_b,
                    "barrier": _barrier_value(acc, acc_a, acc_b, float(alpha)),
                }
            barrier = max(item["barrier"] for item in per_alpha.values())
            interior_acc = float(np.mean([
                per_alpha[f"{float(a):.4f}"]["acc"] for a in alphas if 0.0 < a < 1.0
            ]))
            detail[variant][f"{seed_a}_vs_{seed_b}"] = {
                "seed_a": seed_a, "seed_b": seed_b,
                "acc_a": acc_a, "acc_b": acc_b,
                "barrier": barrier, "interior_acc": interior_acc,
                "per_alpha": per_alpha,
            }
            pos = None if variant == "raw" else int(variant.split("sample")[1])
            cls = None if pos is None else int(samples["classes"][pos])
            gidx = None if pos is None else int(samples["indices"][pos])
            rows.append({
                "variant": variant, "sample_pos": pos, "class": cls,
                "dataset_index": gidx,
                "seed_a": seed_a, "seed_b": seed_b,
                "acc_a": acc_a, "acc_b": acc_b,
                "interior_acc": interior_acc, "barrier": barrier,
            })

    sorted_rows = [r for r in rows if r["variant"] != "raw"]
    raw_rows = [r for r in rows if r["variant"] == "raw"]
    raw_b = np.asarray([r["barrier"] for r in raw_rows], dtype=np.float64)
    srt_b = np.asarray([r["barrier"] for r in sorted_rows], dtype=np.float64)
    raw_acc = np.asarray([r["interior_acc"] for r in raw_rows], dtype=np.float64)
    srt_acc = np.asarray([r["interior_acc"] for r in sorted_rows], dtype=np.float64)
    per_sample_b = np.asarray([
        np.mean([r["barrier"] for r in sorted_rows if r["sample_pos"] == pos])
        for pos in positions
    ], dtype=np.float64)
    delta_b = srt_b - float(raw_b.mean())
    delta_acc = srt_acc - float(raw_acc.mean())

    summary_rows = [
        {
            "variant": "raw", "num_measurements": len(raw_rows),
            "interior_acc_mean": float(raw_acc.mean()),
            "interior_acc_std": float(raw_acc.std(ddof=1)),
            "interior_acc_sem": float(raw_acc.std(ddof=1) / np.sqrt(len(raw_acc))),
            "barrier_mean": float(raw_b.mean()),
            "barrier_std": float(raw_b.std(ddof=1)),
            "barrier_sem": float(raw_b.std(ddof=1) / np.sqrt(len(raw_b))),
        },
        {
            "variant": "activation_abs_sorted", "num_measurements": len(sorted_rows),
            "interior_acc_mean": float(srt_acc.mean()),
            "interior_acc_std": float(srt_acc.std(ddof=1)),
            "interior_acc_sem": float(srt_acc.std(ddof=1) / np.sqrt(len(srt_acc))),
            "barrier_mean": float(srt_b.mean()),
            "barrier_std": float(srt_b.std(ddof=1)),
            "barrier_sem": float(srt_b.std(ddof=1) / np.sqrt(len(srt_b))),
            "barrier_delta_vs_raw": float(srt_b.mean() - raw_b.mean()),
            "barrier_delta_std": float(srt_b.std(ddof=1)),
            "barrier_delta_sem": float(delta_b.std(ddof=1) / np.sqrt(len(delta_b))),
            "per_sample_barrier_mean": float(per_sample_b.mean()),
            "per_sample_barrier_std": float(per_sample_b.std(ddof=1)),
            "per_sample_barrier_sem": float(per_sample_b.std(ddof=1) / np.sqrt(len(per_sample_b))),
        },
    ]

    lines = [
        "=" * 104,
        "按同一样本激活 |a_c| 排序前后：全测试集线性插值准确率屏障（多组测量）",
        "=" * 104,
        "排序依据：每类别第一个样本共 10 组，两模型用同一组样本的 ReLU 激活逐通道 |a_c| 均值排序；",
        "评估：CIFAR-10 全部 10000 张测试集，6 组种子对 × 15 个 alpha；",
        "barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)",
        "",
        f"{'变体':>22} | {'测量数':>6} | {'插值准确率均值':>14} | {'屏障均值':>10} | {'屏障std':>10} | {'屏障SEM':>10}",
        "-" * 104,
    ]
    for r in summary_rows:
        lines.append(
            f"{r['variant']:>22} | {r['num_measurements']:>6} | "
            f"{r['interior_acc_mean']:>14.6f} | {r['barrier_mean']:>10.6f} | "
            f"{r['barrier_std']:>10.6f} | {r['barrier_sem']:>10.6f}"
        )
    lines.extend([
        "-" * 104,
        f"60 次测量相对排序前：屏障变化 {srt_b.mean() - raw_b.mean():+.6f} "
        f"(std {delta_b.std(ddof=1):.6f}, SEM {delta_b.std(ddof=1)/np.sqrt(len(delta_b)):.6f})；"
        f"插值准确率变化 {srt_acc.mean() - raw_acc.mean():+.6f}",
        f"按 10 组排序样本分别平均后的屏障均值：{per_sample_b.mean():.6f} "
        f"(std {per_sample_b.std(ddof=1):.6f}, SEM {per_sample_b.std(ddof=1)/np.sqrt(len(per_sample_b)):.6f})",
        "",
        "各排序样本组的屏障均值（每组 6 对模型）：",
        f"{'位置':>4} | {'类别':>4} | {'样本编号':>7} | {'屏障均值':>10} | {'相对排序前':>12}",
        "-" * 48,
    ])
    for pos, cls, gidx, mean_b in zip(positions, sample_classes, sample_indices, per_sample_b):
        lines.append(
            f"{pos:>4} | {cls:>4} | {gidx:>7} | {mean_b:>10.6f} | {mean_b - raw_b.mean():>+12.6f}"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    write_csv(str(out_dir / "summary.csv"), summary_rows)
    write_csv(str(out_dir / "per_variant_pairs.csv"), rows)
    (out_dir / "details.json").write_text(json.dumps(
        {"positions": positions, "sample_classes": sample_classes,
         "sample_indices": sample_indices, "alphas": [float(a) for a in alphas],
         "seeds": seeds, "pairs": [list(p) for p in pairs],
         "endpoint_acc": endpoint_acc, "details": detail}, indent=2),
        encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
