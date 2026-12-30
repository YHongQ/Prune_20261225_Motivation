#!/usr/bin/env python3
"""线性模型连通性（准确率屏障）对比：排序前直接插值 vs 按剪枝评分排序后插值。

参考 2026-12_prune/barrier.py 的指标定义：
  w(alpha) = alpha * w_A + (1 - alpha) * w_B
  baseline(alpha) = alpha * acc_A + (1 - alpha) * acc_B
  barrier(alpha) = clip(1 - acc(alpha) / baseline(alpha), 0, 1)
  单对屏障 = max_alpha barrier(alpha)

4 个独立训练模型两两组合（6 对），使用 CIFAR-10 全部 10000 张测试集评估。
排序后：两模型各自按该算法在每层的评分降序排列通道 order[k]（第 k 名原通道编号），
同步重排生成层输出与消费层输入，使通道编号对齐后再做权重插值。

示例：
  python scripts/run_barrier_comparison.py --output-dir outputs --device cuda:1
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
from torchvision import datasets, transforms

from prune_motivation.config import load_config
from prune_motivation.model import SUPPORTED_LAYERS, build_configured_model
from prune_motivation.utils import write_csv
from run_norm_scoring import _discover_seeds, _load_trained_model

METHODS = ("taylor", "hrank", "group_fisher")
_WORKER_STATE = {}


def permute_state_dict(state: dict, orders: dict) -> dict:
    """按每层评分降序排列通道，同步重排生产层输出与消费层输入。

    orders[layer][k] = 排名第 k 的原通道编号；新通道 k 取原通道 order[k]。
    缺失层（如 HRank 的 fc1/fc2）使用恒等排列。
    """
    def ident(n):
        return np.arange(n, dtype=np.int64)

    p1 = np.asarray(orders.get("conv1", ident(64)), dtype=np.int64)
    p2 = np.asarray(orders.get("conv2", ident(64)), dtype=np.int64)
    pf1 = np.asarray(orders.get("fc1", ident(384)), dtype=np.int64)
    pf2 = np.asarray(orders.get("fc2", ident(192)), dtype=np.int64)
    idx = lambda p: torch.as_tensor(p, dtype=torch.long)

    out = {key: value.detach().clone() for key, value in state.items()}
    # conv1 输出通道（64）
    out["features.0.weight"] = state["features.0.weight"][idx(p1)]
    out["features.0.bias"] = state["features.0.bias"][idx(p1)]
    # conv2 输入=conv1 输出、conv2 输出=64
    out["features.4.weight"] = state["features.4.weight"][idx(p2)][:, idx(p1)]
    out["features.4.bias"] = state["features.4.bias"][idx(p2)]
    # fc1 输入=conv2 输出展平 (64×6×6=4096)，输出=384
    spatial = state["classifier.0.weight"].shape[1] // 64  # 4096 / 64 = 64 (8×8)
    w_fc1 = state["classifier.0.weight"].reshape(384, 64, spatial)
    out["classifier.0.weight"] = w_fc1[idx(pf1)][:, idx(p2)].reshape(384, -1)
    out["classifier.0.bias"] = state["classifier.0.bias"][idx(pf1)]
    # fc2 输入=fc1 输出、fc2 输出=192
    out["classifier.2.weight"] = state["classifier.2.weight"][idx(pf2)][:, idx(pf1)]
    out["classifier.2.bias"] = state["classifier.2.bias"][idx(pf2)]
    # 分类头输入=fc2 输出
    out["classifier.4.weight"] = state["classifier.4.weight"][:, idx(pf2)]
    return out


def _interpolate_state_dicts(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    """w = alpha*w_a + (1-alpha)*w_b；非浮点张量沿用 A。"""
    if set(sd_a.keys()) != set(sd_b.keys()):
        raise ValueError("state_dict key 集合不一致，无法插值")
    out = {}
    for key, va in sd_a.items():
        vb = sd_b[key]
        if not torch.is_floating_point(va):
            out[key] = va.detach().clone()
        else:
            out[key] = (float(alpha) * va.detach().float() +
                        (1.0 - float(alpha)) * vb.detach().float()).to(va.dtype)
    return out


def _load_or_create_test_cache(cache_path: Path, data_root: Path) -> Path:
    if cache_path.is_file():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = datasets.CIFAR10(root=str(data_root), train=False, download=False,
                               transform=transform)
    x = torch.stack([image for image, _ in testset])
    y = torch.tensor([label for _, label in testset], dtype=torch.long)
    torch.save({"X": x, "Y": y}, cache_path)
    return cache_path


def _init_worker(exp_dir: str, cache_path: str, model_cfg: dict, batch_size: int,
                 threads: int, device: str):
    _WORKER_STATE.clear()
    torch.set_num_threads(threads)
    data = torch.load(cache_path, map_location="cpu", weights_only=True)
    _WORKER_STATE.update({
        "exp_dir": Path(exp_dir),
        "X": data["X"], "Y": data["Y"],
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
    device = state["device"]
    batch_size = state["batch_size"]
    correct = 0
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size].to(device))
        correct += int((logits.argmax(dim=1) == y[start:start + batch_size].to(device)).sum().item())
    return correct / max(len(y), 1)


def _get_state(seed: int, variant: str) -> dict:
    key = (seed, variant)
    state = _WORKER_STATE
    if key not in state["states"]:
        exp_dir = state["exp_dir"]
        if variant == "raw":
            model, _, _ = _load_trained_model(seed, exp_dir)
            sd = model.state_dict()
        else:
            artifact = torch.load(exp_dir / "models" / f"seed_{seed}_{variant}.pt",
                                  map_location="cpu", weights_only=True)
            with np.load(exp_dir / "masks" / f"seed_{seed}_{variant}.npz") as cached:
                orders = {
                    layer: cached[f"{layer}_order"].copy()
                    for layer in SUPPORTED_LAYERS if f"{layer}_order" in cached.files
                }
            sd = permute_state_dict(artifact["model_state"], orders)
        state["states"][key] = {k: v.detach().cpu() for k, v in sd.items()}
    return state["states"][key]


def _run_task(task):
    kind = task[0]
    if kind == "endpoint":
        _, seed, variant = task
        return (task, _accuracy(_get_state(seed, variant)))
    _, variant, seed_a, seed_b, alpha = task
    sd = _interpolate_state_dicts(
        _get_state(seed_a, variant), _get_state(seed_b, variant), alpha
    )
    return (task, _accuracy(sd))


def _barrier_value(acc: float, acc_a: float, acc_b: float, alpha: float) -> float:
    baseline = alpha * acc_a + (1.0 - alpha) * acc_b
    if baseline <= 1e-8:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - acc / baseline)))


def main():
    parser = argparse.ArgumentParser(
        description="全测试集线性插值准确率屏障：排序前直接插值 vs 按三种剪枝评分排序后插值。"
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--alpha-steps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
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

    out_dir = exp_dir / "barrier_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(config["dataset"].get("root", "./data")).expanduser()
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    cache_path = _load_or_create_test_cache(out_dir / "cifar10_test_cache.pt", data_root)
    print(f"[屏障] 测试集已就绪：{cache_path}，共 10000 张 CIFAR-10 测试样本", flush=True)

    alphas = np.linspace(0.0, 1.0, int(args.alpha_steps))
    variants = ["raw"] + [str(m).lower() for m in args.methods]
    pairs = list(itertools.combinations(seeds, 2))
    tasks = []
    for variant in variants:
        for seed in seeds:
            tasks.append(("endpoint", seed, variant))
        for seed_a, seed_b in pairs:
            for alpha in alphas:
                if alpha <= 0.0 or alpha >= 1.0:
                    continue
                tasks.append(("alpha", variant, seed_a, seed_b, float(alpha)))
    print(f"[屏障] 变体={variants}，配对={pairs}，alpha点数={len(alphas)}，"
          f"评估任务={len(tasks)}，workers={args.workers}", flush=True)

    results = {}
    initargs = (
        str(exp_dir), str(cache_path),
        dict(config.get("model", {"name": "alexcifarnet", "num_classes": 10})),
        args.batch_size, threads, str(device),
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
            if done % 40 == 0 or done == len(tasks):
                print(f"[屏障] 进度 {done}/{len(tasks)}", flush=True)

    # 汇总：每对模型的 barrier = max_alpha clip(1 - acc(alpha)/baseline(alpha), 0, 1)
    detail = {}
    rows = []
    for variant in variants:
        detail[variant] = {}
        for seed_a, seed_b in pairs:
            acc_a = results[("endpoint", seed_a, variant)]
            acc_b = results[("endpoint", seed_b, variant)]
            per_alpha = {}
            for alpha in alphas:
                if alpha <= 0.0:
                    acc = acc_b
                elif alpha >= 1.0:
                    acc = acc_a
                else:
                    acc = results[("alpha", variant, seed_a, seed_b, float(alpha))]
                per_alpha[f"{float(alpha):.4f}"] = {
                    "acc": acc,
                    "baseline": float(alpha) * acc_a + (1.0 - float(alpha)) * acc_b,
                    "barrier": _barrier_value(acc, acc_a, acc_b, float(alpha)),
                }
            barrier = max(item["barrier"] for item in per_alpha.values())
            detail[variant][f"{seed_a}_vs_{seed_b}"] = {
                "seed_a": seed_a, "seed_b": seed_b,
                "acc_a": acc_a, "acc_b": acc_b,
                "barrier": barrier, "per_alpha": per_alpha,
            }
            rows.append({
                "variant": variant, "seed_a": seed_a, "seed_b": seed_b,
                "acc_a": acc_a, "acc_b": acc_b, "barrier": barrier,
            })

    summary_rows = []
    for variant in variants:
        values = np.asarray([
            detail[variant][f"{a}_vs_{b}"]["barrier"] for a, b in pairs
        ], dtype=np.float64)
        summary_rows.append({
            "variant": variant, "num_pairs": len(values),
            "barrier_mean": float(values.mean()),
            "barrier_std": float(values.std(ddof=1)),
            "barrier_sem": float(values.std(ddof=1) / np.sqrt(len(values))),
        })

    lines = [
        "=" * 92,
        "线性模型连通性：准确率屏障对比（CIFAR-10 全部 10000 张测试集）",
        "=" * 92,
        "指标：barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)",
        f"alpha 网格：{len(alphas)} 点 [0, 1]；配对：{len(pairs)} 对 {pairs}",
        "",
        f"{'变体':>14} | {'屏障均值':>10} | {'标准差(std)':>12} | {'标准误差(SEM)':>14} | {'端点准确率均值':>14}",
        "-" * 92,
    ]
    for row in summary_rows:
        endpoint_accs = [
            detail[row["variant"]][f"{a}_vs_{b}"][k]
            for a, b in pairs for k in ("acc_a", "acc_b")
        ]
        lines.append(
            f"{row['variant']:>14} | {row['barrier_mean']:>10.6f} | "
            f"{row['barrier_std']:>12.6f} | {row['barrier_sem']:>14.6f} | "
            f"{np.mean(endpoint_accs):>14.6f}"
        )
    lines.extend(["", "各配对屏障明细：",
                  f"{'种子对':>12} | " + " | ".join(f"{v:>12}" for v in variants)])
    for a, b in pairs:
        lines.append(
            f"{f'{a} vs {b}':>12} | " +
            " | ".join(f"{detail[v][f'{a}_vs_{b}']['barrier']:>12.6f}" for v in variants)
        )
    lines.append("")
    lines.append("相对排序前的屏障变化（负=屏障降低/连通性更好）：")
    for method in args.methods:
        method = str(method).lower()
        deltas = np.asarray([
            detail[method][f"{a}_vs_{b}"]["barrier"] - detail["raw"][f"{a}_vs_{b}"]["barrier"]
            for a, b in pairs
        ], dtype=np.float64)
        lines.append(
            f"  {method:>12}: 均值 {deltas.mean():+.6f}，std {deltas.std(ddof=1):.6f}，"
            f"SEM {deltas.std(ddof=1)/np.sqrt(len(deltas)):.6f}"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "barrier_summary.txt").write_text(report, encoding="utf-8")
    write_csv(str(out_dir / "barrier_pairs.csv"), rows)
    write_csv(str(out_dir / "barrier_summary.csv"), summary_rows)
    (out_dir / "barrier_details.json").write_text(
        json.dumps({"alphas": [float(a) for a in alphas], "seeds": seeds,
                    "variants": variants, "details": detail}, indent=2),
        encoding="utf-8",
    )
    print(report, flush=True)
    return summary_rows


if __name__ == "__main__":
    main()
