#!/usr/bin/env python
"""阶段二启动入口：一次启动可按配置同时执行多种评分方法。

必须在阶段一训练完成后运行；每种方法产物写入平行的 prune_<method>/ 目录。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from prune_motivation.config import (
    load_config, run_dirs, score_methods, task_key, validate_config,
)
from prune_motivation.data import calibration_data
from prune_motivation.io import (
    load_train_state, ratio_tag, save_prune_state, save_scores, save_vectors,
    train_state_path,
)
from prune_motivation.post_methods import (
    adabn_recalibrate, adabn_tensor_from_bundle, search_layer_ratios,
)
from prune_motivation.pruning import (
    build_masks, build_pruned_state, extract_probe_vectors, pairwise_overlap_rows,
)
from prune_motivation.registry import build_model, build_topology, get_dataset_spec
from prune_motivation.scoring import estimate_importance
from prune_motivation.utils import (
    RunMonitor, StageLock, StageLockSet, device_summary, ensure_dir, resolve_device,
    save_json, write_csv,
)


def parse_args():
    parser = argparse.ArgumentParser(description="阶段二：逐种子剪枝评分、掩码与合并")
    parser.add_argument("--config", default="configs/cifar10_alexcifarnet.yaml")
    parser.add_argument("--device", default=None, help="覆盖配置中的 device")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="仅处理指定随机种子")
    parser.add_argument("--score-method", default=None,
                        help="覆盖配置中的评分方法（支持逗号分隔多种，如 "
                             "taylor,hrank,group_fisher）；决定 prune_<method> 目录")
    parser.add_argument("--wait-lock", action="store_true",
                        help="若同任务已在运行则排队等待阶段锁（默认直接报错退出）")
    parser.add_argument("--lock-timeout", type=float, default=0.0,
                        help="等待阶段锁的最长秒数，0 表示无限等待（需配合 --wait-lock）")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    validate_config(config)
    if args.device:
        config["device"] = args.device
    methods = score_methods(config, args.score_method)
    seeds = [args.seed] if args.seed is not None else list(config["training"]["seeds"])

    train_dir = run_dirs(config, methods[0])["train"]
    device = resolve_device(config.get("device", "cuda:1"), allow_cpu=args.allow_cpu)
    info = device_summary(device)
    ratios = sorted({round(float(r), 6) for r in config["pruning"]["prune_ratios"]})
    calib_samples = int(config["pruning"].get("calib_samples", 500))
    calib_batch = int(config["pruning"].get("calib_batch_size", 128))
    layer_ratio_search = bool(config["pruning"].get("layer_ratio_search", False))
    recalibrate_bn = bool(config["pruning"].get("recalibrate_bn", False))
    eagleeye_candidates = int(config["pruning"].get("eagleeye_candidates", 8))
    eagleeye_max_rate = float(config["pruning"].get("eagleeye_max_rate", 0.7))
    adabn_samples = int(config["pruning"].get("adabn_samples", 256))

    missing = [str(train_state_path(str(train_dir), seed)) for seed in seeds
               if not train_state_path(str(train_dir), seed).is_file()]
    if missing:
        raise FileNotFoundError(
            "阶段二必须基于阶段一完整训练模型运行，缺少：" + ", ".join(missing)
        )

    print(f"[阶段二] 任务={task_key(config)} | 评分方法={methods}（共 {len(methods)} 种）"
          f" | 种子={seeds} | 设备={info['device']} ({info['gpu_name']})", flush=True)

    # 数据集、校准张量、模型模板与拓扑对所有评分方法共享，只构建一次
    spec = get_dataset_spec(config)
    bundle = spec.builder(config)
    calibration = calibration_data(bundle, calib_samples)
    calibration["X"] = calibration["X"][:calib_samples]
    calibration["Y"] = calibration["Y"][:calib_samples]
    calibration["obc_max_hessian_dim"] = int(config["pruning"].get("obc_max_hessian_dim", 4096))
    topology = build_topology(build_model(config), str(config["model"]["name"]))
    adabn_x = (adabn_tensor_from_bundle(bundle, adabn_samples)
               if (recalibrate_bn or layer_ratio_search) else None)

    for method_index, method in enumerate(methods, start=1):
        prune_dir = ensure_dir(run_dirs(config, method)["prune"])
        monitor = RunMonitor(str(prune_dir), f"stage2_prune:{task_key(config)}")
        monitor.start(config=config["config_file"], task=task_key(config),
                      device_info=info, seeds=seeds, score_method=method,
                      score_methods=methods, prune_ratios=ratios,
                      calib_samples=calib_samples, train_dir=str(train_dir),
                      prune_dir=str(prune_dir))
        monitor.log(f"开始评分方法 {method_index}/{len(methods)}：{method} "
                    f"| 校准样本={calib_samples} | 剪枝率={ratios}",
                    method_index=method_index, method_total=len(methods))
        try:
            save_json(str(prune_dir / "topology.json"), topology.summary())
            monitor.log(f"自动推导拓扑：{[s.name for s in topology.layers]} "
                        f"| 通道数={[s.channels for s in topology.layers]}")

            all_masks: dict = {}
            for done, seed in enumerate(seeds, start=1):
                monitor.log(f"[{method}] 开始逐种子评分 seed={seed} ({done}/{len(seeds)})")
                raw_state, _ = load_train_state(str(train_dir), seed)
                model = build_model(config)
                model.load_state_dict(raw_state)
                model.to(device).eval()

                scores = estimate_importance(model, calibration, method, device,
                                             topology, max_samples=calib_samples)
                vectors = extract_probe_vectors(model, calibration["X"], topology,
                                                device, batch_size=calib_batch)
                if layer_ratio_search:
                    masks = search_layer_ratios(
                        model, calibration, scores, vectors, topology, device,
                        ratios, seed=int(seed), candidates=eagleeye_candidates,
                        max_rate=eagleeye_max_rate, merge=True, batch_size=calib_batch,
                    )
                else:
                    masks = build_masks(scores, ratios, topology)
                all_masks[int(seed)] = masks

                score_payload = {
                    "seed": int(seed),
                    "score_method": method,
                    "ratios": ratios,
                    "layers": list(topology.layer_names),
                    "scores": {name: np.asarray(scores[name], dtype=np.float64)
                               for name in topology.layer_names},
                    "masks": {ratio_tag(r): {name: masks[r][name]
                                             for name in topology.layer_names}
                              for r in ratios},
                }
                if layer_ratio_search:
                    score_payload["layer_ratios"] = {
                        ratio_tag(r): {
                            name: float(1.0 - np.count_nonzero(masks[r][name]) /
                                        max(int(topology.layer(name).channels), 1))
                            for name in topology.layer_names
                        }
                        for r in ratios
                    }
                score_payload["scores_summary"] = {
                    name: {"mean": float(np.mean(scores[name])),
                           "min": float(np.min(scores[name])),
                           "max": float(np.max(scores[name]))}
                    for name in topology.layer_names
                }
                save_scores(str(prune_dir), seed, score_payload)
                save_vectors(str(prune_dir), seed, vectors)

                for ratio in ratios:
                    keep = masks[ratio]
                    if ratio == 0.0:
                        save_prune_state(str(prune_dir), seed, ratio, "baseline",
                                         raw_state, keep,
                                         extra={"score_method": method})
                        continue
                    discard_state, _ = build_pruned_state(
                        raw_state, scores, keep, topology, merge=False
                    )
                    merge_state, _ = build_pruned_state(
                        raw_state, scores, keep, topology, vectors=vectors, merge=True
                    )
                    if recalibrate_bn:
                        discard_state = adabn_recalibrate(
                            model, discard_state, adabn_x, device, batch_size=calib_batch
                        )
                        merge_state = adabn_recalibrate(
                            model, merge_state, adabn_x, device, batch_size=calib_batch
                        )
                    save_prune_state(str(prune_dir), seed, ratio, "discard",
                                     discard_state, keep,
                                     extra={"score_method": method})
                    save_prune_state(str(prune_dir), seed, ratio, "merge",
                                     merge_state, keep,
                                     extra={"score_method": method})
                monitor.log_progress(
                    done, len(seeds),
                    f"[{method}] seed={seed} 评分/掩码/状态已保存 | 各层保留数="
                    f"{[int(np.count_nonzero(masks[ratios[-1]][n])) for n in topology.layer_names]}",
                    last_seed=int(seed),
                )

            overlap_rows = []
            for ratio in ratios:
                for row in pairwise_overlap_rows(
                    {seed: masks[ratio] for seed, masks in all_masks.items()}, topology
                ):
                    overlap_rows.append({"prune_ratio": ratio, "ratio_tag": ratio_tag(ratio), **row})
            write_csv(str(prune_dir / "mask_overlap.csv"), overlap_rows)
            save_json(str(prune_dir / "prune_summary.json"), {
                "task": task_key(config), "config": config["config_file"],
                "device_info": info, "score_method": method,
                "score_methods": methods, "seeds": seeds,
                "ratios": ratios, "calib_samples": calib_samples,
                "layer_ratio_search": layer_ratio_search,
                "recalibrate_bn": recalibrate_bn,
                "topology": topology.summary(), "num_states": len(overlap_rows),
            })
            monitor.complete(method_index=method_index, method_total=len(methods),
                             score_method=method, seeds=seeds,
                             num_ratios=len(ratios), overlap_pairs=len(overlap_rows))
        except KeyboardInterrupt:
            monitor.interrupt()
            raise
        except Exception as exc:
            monitor.fail(exc)
            raise


if __name__ == "__main__":
    _args = parse_args()
    _config = load_config(_args.config)
    _methods = score_methods(_config, _args.score_method)
    with StageLockSet([
        StageLock(str(run_dirs(_config, method)["prune"]), f"stage2_prune:{method}")
        for method in _methods
    ]).acquire(wait=_args.wait_lock, timeout=_args.lock_timeout):
        main()
