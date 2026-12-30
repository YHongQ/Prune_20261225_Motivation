#!/usr/bin/env python
"""阶段三启动入口：一次启动可按配置同时测量多种评分方法的准确率屏障。

基于阶段一模型与阶段二评分/掩码/状态运行；每种方法产物写入平行的 barrier_<method>/。
所有评分方法共享同一测试张量、模型与多进程工作池，避免重复加载数据集。
"""
import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prune_motivation.config import (
    load_config, run_dirs, score_methods, task_key, validate_config,
)
from prune_motivation.evaluation import eval_task, init_worker
from prune_motivation.io import load_prune_state, prune_state_path
from prune_motivation.metrics import (
    alpha_grid, build_pair_record, condition_variant, seed_pairs,
    summarize_condition,
)
from prune_motivation.pruning import pairwise_overlap_rows
from prune_motivation.registry import build_model, build_topology
from prune_motivation.reporting import write_reports
from prune_motivation.utils import RunMonitor, StageLock, StageLockSet, ensure_dir


def parse_args():
    parser = argparse.ArgumentParser(description="阶段三：准确率屏障测量与报告生成")
    parser.add_argument("--config", default="configs/cifar10_alexcifarnet.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threads-per-worker", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--score-method", default=None,
                        help="覆盖配置中的评分/剪枝方法（支持逗号分隔多种，须与阶段二一致），"
                             "决定 prune_<method> / barrier_<method> 目录")
    parser.add_argument("--wait-lock", action="store_true",
                        help="若同任务已在运行则排队等待阶段锁（默认直接报错退出）")
    parser.add_argument("--lock-timeout", type=float, default=0.0,
                        help="等待阶段锁的最长秒数，0 表示无限等待（需配合 --wait-lock）")
    return parser.parse_args()


def _variant_specs(ratios):
    conditions = [(0.0, "baseline")] + [
        (ratio, cond) for ratio in ratios if ratio > 0.0
        for cond in ("baseline", "discard", "merge")
    ]
    specs = {}
    for ratio, cond in conditions:
        variant = condition_variant(ratio, cond)
        specs[variant] = ((0.0, "baseline") if cond == "baseline" else (ratio, cond))
    return specs


def _build_tasks(prune_dir: Path, variant_specs: dict, seeds, pairs, interior_alphas):
    tasks = []
    for variant, (ratio, cond) in variant_specs.items():
        for seed in seeds:
            tasks.append({
                "kind": "endpoint", "key": ("endpoint", variant, seed),
                "variant": variant, "ratio": ratio, "condition": cond,
                "state": str(prune_state_path(str(prune_dir), seed, ratio, cond)),
            })
        for seed_a, seed_b in pairs:
            tasks.append({
                "kind": "interior", "key": ("interior", variant, seed_a, seed_b),
                "variant": variant, "ratio": ratio, "condition": cond,
                "seed_a": seed_a, "seed_b": seed_b, "alphas": interior_alphas,
                "state_a": str(prune_state_path(str(prune_dir), seed_a, ratio, cond)),
                "state_b": str(prune_state_path(str(prune_dir), seed_b, ratio, cond)),
            })
    return tasks


def _run_tasks(tasks, monitor: RunMonitor, executor: Optional[ProcessPoolExecutor]):
    """执行评估任务；workers=1 时复用已初始化的本进程，否则复用工作池。"""
    tag = "" if monitor.state.get("method_total", 1) <= 1 else f"[{monitor.state.get('score_method')}] "
    results = []
    step = max(1, len(tasks) // 10)
    if executor is None:
        iterator = map(eval_task, tasks)
    else:
        # CUDA 必须在未继承父进程 CUDA 上下文的子进程中初始化，因此使用 spawn；
        # spawn 也不会把 StageLock 文件描述符泄漏给工作进程。
        iterator = executor.map(eval_task, tasks, chunksize=1)
    for done, result in enumerate(iterator, start=1):
        results.append(result)
        if done % step == 0 or done == len(tasks):
            monitor.log_progress(done, len(tasks), f"{tag}屏障评估进度")
    return results


def run_method(config: dict, method: str, method_index: int, method_total: int,
               *, executor: Optional[ProcessPoolExecutor], device: dict,
               seeds, ratios, alphas, interior_alphas, workers, threads,
               batch_size, max_test_samples, topology):
    prune_dir = run_dirs(config, method)["prune"]
    barrier_dir = ensure_dir(run_dirs(config, method)["barrier"])
    monitor = RunMonitor(str(barrier_dir), f"stage3_barrier:{task_key(config)}")
    monitor.start(config=config["config_file"], task=task_key(config),
                  device_info=device, score_method=method,
                  score_methods=score_methods(config), method_index=method_index,
                  method_total=method_total, seeds=seeds, ratios=ratios, alphas=alphas,
                  workers=workers, prune_dir=str(prune_dir),
                  barrier_dir=str(barrier_dir))
    monitor.log(f"开始评分方法 {method_index}/{method_total}：{method} "
                f"| 种子={seeds}（{len(seed_pairs(seeds))} 对）| 剪枝率={ratios} "
                f"| α={len(alphas)} 点（内部 {len(interior_alphas)} 点）"
                f"| workers={workers}, threads={threads}, batch_size={batch_size}")

    try:
        specs = _variant_specs(ratios)
        variants = sorted(specs)
        pairs = seed_pairs(seeds)
        missing = []
        for variant, (ratio, cond) in specs.items():
            for seed in seeds:
                path = prune_state_path(str(prune_dir), seed, ratio, cond)
                if not path.is_file():
                    missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                f"[{method}] 阶段三必须基于阶段二完整评分/掩码/状态运行，缺少："
                + ", ".join(missing[:8])
                + (f" ... 共 {len(missing)} 项" if len(missing) > 8 else "")
            )

        tasks = _build_tasks(prune_dir, specs, seeds, pairs, interior_alphas)
        monitor.log(f"[{method}] 评估任务总数={len(tasks)}"
                    f"（端点 {len(seeds) * len(variants)} 项，"
                    f"逐对内部 α {len(pairs) * len(variants)} 项；"
                    f"每任务含 {len(interior_alphas)} 个 α）")
        results = _run_tasks(tasks, monitor, executor)

        endpoints = {variant: {} for variant in variants}
        interiors = {variant: {} for variant in variants}
        for result in results:
            key = result["key"]
            if key[0] == "endpoint":
                endpoints[key[1]][int(key[2])] = float(result["acc"])
            else:
                interiors[key[1]][(int(key[2]), int(key[3]))] = result["accs"]

        pair_records_by_variant = {}
        for variant in variants:
            pair_records_by_variant[variant] = [
                build_pair_record(
                    seed_a, seed_b,
                    endpoints[variant][seed_a], endpoints[variant][seed_b],
                    alphas, interiors[variant][(seed_a, seed_b)],
                )
                for seed_a, seed_b in pairs
            ]

        base_stats = summarize_condition(
            0.0, "baseline",
            pair_records_by_variant[condition_variant(0.0, "baseline")]
        )
        summary_rows, pair_rows, alpha_rows, overlap_rows = [], [], [], []
        for ratio in ratios:
            keeps = {}
            keep_ratio, keep_cond = specs[condition_variant(ratio, "discard")]
            for seed in seeds:
                _, keep, _ = load_prune_state(
                    str(prune_state_path(str(prune_dir), seed, keep_ratio, keep_cond))
                )
                keeps[seed] = keep
            overlap_by_pair = pairwise_overlap_rows(keeps, topology)

            for ratio_cond, condition in ((ratio, cond) for cond in ("baseline", "discard", "merge")):
                variant = condition_variant(ratio_cond, condition)
                records = pair_records_by_variant[variant]
                summary = summarize_condition(ratio_cond, condition, records, base_stats)
                summary_rows.append(summary)
                for rec in records:
                    pair_row = {
                        "prune_ratio": ratio_cond, "condition": condition,
                        **{k: v for k, v in rec.items() if k != "per_alpha"},
                        "endpoint_delta_vs_baseline": (
                            rec["endpoint_mean"] - base_stats["endpoint_mean"]
                        ),
                        "min_interior_acc_delta_vs_baseline": (
                            rec["min_interior_acc"] - base_stats["min_interior_acc_mean"]
                        ),
                        "max_barrier_delta_vs_baseline": (
                            rec["max_barrier"] - base_stats["max_barrier_mean"]
                        ),
                    }
                    pair_rows.append(pair_row)
                    for item in rec["per_alpha"].values():
                        alpha_rows.append({
                            "prune_ratio": ratio_cond, "condition": condition,
                            "seed_a": rec["seed_a"], "seed_b": rec["seed_b"],
                            **item,
                        })
                for row in overlap_by_pair:
                    overlap_rows.append({"prune_ratio": ratio_cond,
                                         "condition": condition, **row})

        details = {
            "task": task_key(config), "config": config["config_file"],
            "device_info": device, "score_method": method,
            "score_methods": score_methods(config),
            "seeds": seeds, "pairs": [list(p) for p in pairs], "ratios": ratios,
            "conditions": ["baseline", "discard", "merge"], "alphas": alphas,
            "alpha_interior_steps": len(interior_alphas),
            "variants": variants, "endpoints": endpoints,
            "pair_records": pair_records_by_variant,
        }
        write_reports(str(barrier_dir), details, summary_rows, pair_rows,
                      alpha_rows, overlap_rows)
        monitor.complete(method_index=method_index, method_total=method_total,
                         score_method=method, num_summary_rows=len(summary_rows),
                         num_pair_rows=len(pair_rows), num_alpha_rows=len(alpha_rows))
    except KeyboardInterrupt:
        monitor.interrupt()
        raise
    except Exception as exc:
        if type(exc).__name__ == "BrokenProcessPool":
            monitor.log("工作进程异常退出；请查看终端中 initializer/traceback 输出"
                        "（常见原因：CUDA 初始化方式、GPU 显存不足或被外部终止）。")
        monitor.fail(exc)
        raise


def torch_device_preview(device_str: str, allow_cpu: bool) -> dict:
    """仅记录文字设备信息，不在主进程触发 CUDA 初始化。"""
    import torch
    if device_str.strip().lower() == "cpu" or not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": "CPU", "torch_version": torch.__version__}
    index = int(device_str.split(":")[-1]) if ":" in device_str else 0
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"请求 {device_str}，但检测到 {torch.cuda.device_count()} 张 GPU。")
    props = torch.cuda.get_device_properties(index)
    return {"device": f"cuda:{index}", "gpu_name": props.name,
            "gpu_total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_version": torch.__version__}


def main():
    args = parse_args()
    config = load_config(args.config)
    validate_config(config)
    if args.device:
        config["device"] = args.device
    methods = score_methods(config, args.score_method)
    barrier_cfg = config["barrier"]
    seeds = [int(s) for s in config["training"]["seeds"]]
    ratios = sorted({round(float(r), 6) for r in config["pruning"]["prune_ratios"]})
    alphas = alpha_grid(
        barrier_cfg.get("alpha_interior_steps", 15),
        barrier_cfg.get("alpha_min", 0.0), barrier_cfg.get("alpha_max", 1.0),
    )
    interior_alphas = [a for a in alphas if 0.0 < a < 1.0]
    workers = max(1, int(args.workers if args.workers is not None
                         else barrier_cfg.get("workers", 1)))
    threads = max(1, int(args.threads_per_worker if args.threads_per_worker is not None
                         else barrier_cfg.get("threads_per_worker", 1)))
    batch_size = int(args.batch_size if args.batch_size is not None
                     else barrier_cfg.get("batch_size", 512))
    max_test_samples = int(args.max_test_samples if args.max_test_samples is not None
                           else barrier_cfg.get("max_test_samples", 0))
    device_str = str(config.get("device", "cuda:1"))
    device = torch_device_preview(device_str, args.allow_cpu)
    if device_str.strip().lower().startswith("cuda") and device["device"] == "cpu" and not args.allow_cpu:
        raise RuntimeError(
            f"配置请求 {device_str} 但未检测到可用 CUDA；"
            "如需 CPU 屏障测量，请显式指定 --device cpu --allow-cpu。"
        )
    topology = build_topology(build_model(config), str(config["model"]["name"]))
    print(f"[阶段三] 任务={task_key(config)} | 评分方法={methods}（共 {len(methods)} 种）"
          f" | 种子={seeds} | 设备={device['device']} ({device['gpu_name']})"
          f" | workers={workers}", flush=True)

    executor = None
    try:
        if workers == 1:
            init_worker(config, device_str, batch_size, threads, max_test_samples)
        else:
            executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=init_worker,
                initargs=(config, device_str, batch_size, threads, max_test_samples),
            )
        for method_index, method in enumerate(methods, start=1):
            run_method(
                config, method, method_index, len(methods), executor=executor,
                device=device, seeds=seeds, ratios=ratios,
                alphas=alphas, interior_alphas=interior_alphas, workers=workers,
                threads=threads, batch_size=batch_size,
                max_test_samples=max_test_samples, topology=topology,
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    _args = parse_args()
    _config = load_config(_args.config)
    _methods = score_methods(_config, _args.score_method)
    with StageLockSet([
        StageLock(str(run_dirs(_config, method)["barrier"]), f"stage3_barrier:{method}")
        for method in _methods
    ]).acquire(wait=_args.wait_lock, timeout=_args.lock_timeout):
        main()
