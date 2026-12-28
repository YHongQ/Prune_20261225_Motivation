#!/usr/bin/env python3
"""单样本激活绝对值排序后的线性插值准确率与准确率屏障。

口径：
  - 对每类别第一个可视化样本（共 10 个），两个模型都前向这同一个样本；
  - 对每层取该样本 ReLU 激活的绝对值均值 |a_c| 作为通道评分，降序排列（同分按原编号升序）；
  - 按排序同步重排生成层输出与消费层输入，得到“按激活幅值排序”的模型；
  - 对 4 个模型的 6 组配对，在 15 个 alpha 点上只评估这同一个样本：
      acc(alpha) ∈ {0,1}（该样本是否分类正确）
      baseline(alpha) = alpha * acc_A + (1 - alpha) * acc_B
      barrier(alpha) = clip(1 - acc(alpha) / baseline(alpha), 0, 1)
      单样本屏障 = max_alpha barrier(alpha)

与排序前（原始参数直接插值）在同一批样本、同一批配对上对比。
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import torch

from prune_motivation.config import load_config
from prune_motivation.model import IMPORTANCE_MODULES, SUPPORTED_LAYERS, build_configured_model
from prune_motivation.rank_alignment import rank_channels_descending
from prune_motivation.utils import write_csv
from run_barrier_comparison import _barrier_value, _interpolate_state_dicts, permute_state_dict
from run_norm_scoring import _discover_seeds, _load_trained_model
from run_source_aligned_scoring import _first_sample_per_class, _load_samples

VARIANTS = ("raw", "activation_abs")


@torch.no_grad()
def _single_sample_logit(model, state_dict: dict, x: torch.Tensor,
                         label: int, device: torch.device):
    """返回该样本的正确类别 logit 差（正确 logit - 最大错误 logit）与是否预测正确。"""
    model.load_state_dict(state_dict)
    model.eval()
    logits = model(x.to(device))[0]
    masked = logits.clone()
    masked[int(label)] = -float("inf")
    margin = float(logits[int(label)] - masked.max().item())
    return margin, int(logits.argmax().item() == int(label))


@torch.no_grad()
def _activation_abs_scores(model, state_dict: dict, x: torch.Tensor,
                           device: torch.device):
    """对同一个样本，取每层 ReLU 激活的逐通道 |a_c| 均值作为评分。"""
    model.load_state_dict(state_dict)
    model.eval()
    modules = dict(model.named_modules())
    captured = {}
    handles = []
    for layer, module_name in IMPORTANCE_MODULES.items():
        def hook(_m, _i, out, key=layer):
            captured[key] = out.detach().float().cpu()
        handles.append(modules[module_name].register_forward_hook(hook))
    try:
        model(x.to(device))
    finally:
        for handle in handles:
            handle.remove()
    scores = {}
    for layer, activation in captured.items():
        flat = activation[0].reshape(activation.size(1), -1)  # [C, spatial]
        scores[layer] = flat.abs().mean(dim=1).numpy().astype(np.float64)
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="单样本激活绝对值排序后的插值准确率与准确率屏障（每类别第一个样本）。"
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "experiment1.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--alpha-steps", type=int, default=15)
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    exp_dir = output_root / "experiment1"
    out_dir = exp_dir / "single_sample_activation_barrier"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or _discover_seeds(exp_dir)
    if len(seeds) < 2:
        raise RuntimeError("至少需要 2 个已训练模型种子。")
    device = torch.device(args.device or config.get("device", "cuda:1"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    torch.set_num_threads(8 if device.type == "cpu" else 1)

    samples = _load_samples(exp_dir)
    positions = _first_sample_per_class(samples)
    alphas = np.linspace(0.0, 1.0, int(args.alpha_steps))
    pairs = list(itertools.combinations(seeds, 2))

    # 载入 4 个已训练模型的基础 state_dict
    raw_states = {}
    model_cfg = None
    for seed in seeds:
        model, loaded_cfg, _ = _load_trained_model(seed, exp_dir)
        raw_states[seed] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        model_cfg = loaded_cfg or dict(config.get("model", {"name": "alexcifarnet", "num_classes": 10}))
    model = build_configured_model(model_cfg).to(device).eval()

    # 对每个样本、每个种子，按该样本激活 |a_c| 排序得到重排后的 state_dict
    sorted_states = {}
    score_records = []
    for pos in positions:
        x = samples["tensors"][pos:pos + 1]
        cls = int(samples["classes"][pos])
        global_idx = int(samples["indices"][pos])
        for seed in seeds:
            scores = _activation_abs_scores(model, raw_states[seed], x, device)
            orders = {}
            for layer in SUPPORTED_LAYERS:
                if layer not in scores:
                    continue
                order, _ranks, sorted_scores = rank_channels_descending(scores[layer])
                orders[layer] = order
                score_records.append({
                    "sample_pos": pos, "class": cls, "dataset_index": global_idx,
                    "seed": seed, "layer": layer,
                    "top3_channels": ",".join(str(int(c)) for c in order[:3]),
                    "top3_abs_activation": ",".join(f"{v:.5f}" for v in sorted_scores[:3]),
                })
            sorted_states[(pos, seed)] = permute_state_dict(raw_states[seed], orders)

    # 对所有 (样本, 配对, 变体, alpha) 评估该单样本的正确性与 logit margin
    rows = []
    details = {}
    for pos in positions:
        x = samples["tensors"][pos:pos + 1]
        cls = int(samples["classes"][pos])
        global_idx = int(samples["indices"][pos])
        details[f"sample{pos:02d}"] = {}
        for variant in VARIANTS:
            get_state = (lambda seed: raw_states[seed]) if variant == "raw" else (
                lambda seed: sorted_states[(pos, seed)]
            )
            details[f"sample{pos:02d}"][variant] = {}
            for seed_a, seed_b in pairs:
                sa, sb = get_state(seed_a), get_state(seed_b)
                margin_a, acc_a = _single_sample_logit(model, sa, x, cls, device)
                margin_b, acc_b = _single_sample_logit(model, sb, x, cls, device)
                per_alpha = {}
                for alpha in alphas:
                    if alpha <= 0.0:
                        margin, acc = margin_b, acc_b
                    elif alpha >= 1.0:
                        margin, acc = margin_a, acc_a
                    else:
                        interp = _interpolate_state_dicts(sa, sb, float(alpha))
                        margin, acc = _single_sample_logit(model, interp, x, cls, device)
                    barrier = _barrier_value(float(acc), float(acc_a), float(acc_b), float(alpha))
                    per_alpha[f"{float(alpha):.4f}"] = {
                        "acc": acc, "margin": margin, "barrier": barrier,
                    }
                barrier_max = max(item["barrier"] for item in per_alpha.values())
                interior_items = [per_alpha[f"{float(a):.4f}"]
                                  for a in alphas if 0.0 < a < 1.0]
                interior_acc = float(np.mean([item["acc"] for item in interior_items]))
                interior_margin = float(np.mean([item["margin"] for item in interior_items]))
                details[f"sample{pos:02d}"][variant][f"{seed_a}_vs_{seed_b}"] = {
                    "acc_a": acc_a, "acc_b": acc_b,
                    "margin_a": margin_a, "margin_b": margin_b,
                    "barrier": barrier_max, "interior_acc": interior_acc,
                    "interior_margin": interior_margin, "per_alpha": per_alpha,
                }
                rows.append({
                    "sample_pos": pos, "class": cls, "dataset_index": global_idx,
                    "variant": variant, "seed_a": seed_a, "seed_b": seed_b,
                    "acc_a": acc_a, "acc_b": acc_b,
                    "interp_acc_mean": interior_acc, "interp_margin_mean": interior_margin,
                    "barrier": barrier_max,
                })

    # 汇总统计：按全部 (样本×配对) 与按样本均值两种口径
    summary_rows = []
    for variant in VARIANTS:
        sub = [r for r in rows if r["variant"] == variant]
        barriers = np.asarray([r["barrier"] for r in sub], dtype=np.float64)
        accs = np.asarray([r["interp_acc_mean"] for r in sub], dtype=np.float64)
        margins = np.asarray([r["interp_margin_mean"] for r in sub], dtype=np.float64)
        sample_means = np.asarray([
            np.mean([r["barrier"] for r in sub if r["sample_pos"] == pos])
            for pos in positions
        ], dtype=np.float64)
        summary_rows.append({
            "variant": variant, "num_evaluations": len(sub),
            "interp_acc_mean": float(accs.mean()),
            "interp_acc_std": float(accs.std(ddof=1)),
            "interp_acc_sem": float(accs.std(ddof=1) / np.sqrt(len(accs))),
            "interp_margin_mean": float(margins.mean()),
            "interp_margin_std": float(margins.std(ddof=1)),
            "interp_margin_sem": float(margins.std(ddof=1) / np.sqrt(len(margins))),
            "barrier_mean": float(barriers.mean()),
            "barrier_std": float(barriers.std(ddof=1)),
            "barrier_sem": float(barriers.std(ddof=1) / np.sqrt(len(barriers))),
            "per_sample_barrier_mean": float(sample_means.mean()),
            "per_sample_barrier_std": float(sample_means.std(ddof=1)),
            "per_sample_barrier_sem": float(sample_means.std(ddof=1) / np.sqrt(len(sample_means))),
        })

    # 配对差异（sorted - raw）
    delta_rows = []
    for pos in positions:
        for seed_a, seed_b in pairs:
            key = (pos, seed_a, seed_b)
            raw = next(r for r in rows if r["variant"] == "raw"
                       and (r["sample_pos"], r["seed_a"], r["seed_b"]) == key)
            srt = next(r for r in rows if r["variant"] == "activation_abs"
                       and (r["sample_pos"], r["seed_a"], r["seed_b"]) == key)
            delta_rows.append({
                "sample_pos": pos, "class": raw["class"], "dataset_index": raw["dataset_index"],
                "seed_a": seed_a, "seed_b": seed_b,
                "raw_interp_acc": raw["interp_acc_mean"],
                "sorted_interp_acc": srt["interp_acc_mean"],
                "acc_delta": srt["interp_acc_mean"] - raw["interp_acc_mean"],
                "raw_barrier": raw["barrier"], "sorted_barrier": srt["barrier"],
                "barrier_delta": srt["barrier"] - raw["barrier"],
            })

    lines = [
        "=" * 100,
        "单样本激活 |a_c| 排序后的线性插值准确率与准确率屏障（每类别第一个样本，共 10 个）",
        "=" * 100,
        "评分：对同一个样本，各层 ReLU 激活逐通道 |a_c| 均值降序排列，同步重排生成/消费层；",
        "评估：只在该同一个样本上计算 alpha∈[0,1]（15 点）的插值正确率与屏障；",
        "barrier = max_alpha clip(1 - acc(alpha)/(alpha*acc_A + (1-alpha)*acc_B), 0, 1)",
        "",
        f"{'变体':>14} | {'内部α准确率':>12} | {'logit余量均值':>14} | {'屏障均值':>10} | {'屏障std':>10} | {'屏障SEM':>10} | {'按样本屏障均值':>14}",
        "-" * 100,
    ]
    for r in summary_rows:
        lines.append(
            f"{r['variant']:>14} | {r['interp_acc_mean']:>12.5f} | "
            f"{r['interp_margin_mean']:>14.5f} | {r['barrier_mean']:>10.5f} | "
            f"{r['barrier_std']:>10.5f} | {r['barrier_sem']:>10.5f} | "
            f"{r['per_sample_barrier_mean']:>14.5f}"
        )
    d_barrier = np.asarray([r["barrier_delta"] for r in delta_rows], dtype=np.float64)
    d_acc = np.asarray([r["acc_delta"] for r in delta_rows], dtype=np.float64)
    lines.extend([
        "-" * 100,
        f"排序后 - 排序前（{len(delta_rows)} 个 样本×配对 评估）："
        f"准确率变化 {d_acc.mean():+.5f} (std {d_acc.std(ddof=1):.5f}, SEM {d_acc.std(ddof=1)/np.sqrt(len(d_acc)):.5f})；"
        f"屏障变化 {d_barrier.mean():+.5f} (std {d_barrier.std(ddof=1):.5f}, SEM {d_barrier.std(ddof=1)/np.sqrt(len(d_barrier)):.5f})",
        "",
        "逐样本均值（10 个样本，每个样本为 6 组配对的均值）：",
        f"{'位置':>4} | {'类别':>4} | {'样本编号':>7} | {'raw准确率':>10} | {'排序后准确率':>12} | {'raw屏障':>9} | {'排序后屏障':>11}",
        "-" * 76,
    ])
    for pos in positions:
        sub_raw = [r for r in rows if r["variant"] == "raw" and r["sample_pos"] == pos]
        sub_srt = [r for r in rows if r["variant"] == "activation_abs" and r["sample_pos"] == pos]
        lines.append(
            f"{pos:>4} | {sub_raw[0]['class']:>4} | {sub_raw[0]['dataset_index']:>7} | "
            f"{np.mean([r['interp_acc_mean'] for r in sub_raw]):>10.4f} | "
            f"{np.mean([r['interp_acc_mean'] for r in sub_srt]):>12.4f} | "
            f"{np.mean([r['barrier'] for r in sub_raw]):>9.4f} | "
            f"{np.mean([r['barrier'] for r in sub_srt]):>11.4f}"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    write_csv(str(out_dir / "summary.csv"), summary_rows)
    write_csv(str(out_dir / "per_sample_pairs.csv"), rows)
    write_csv(str(out_dir / "delta.csv"), delta_rows)
    write_csv(str(out_dir / "activation_abs_scores.csv"), score_records)
    (out_dir / "details.json").write_text(json.dumps(
        {"positions": positions, "alphas": [float(a) for a in alphas],
         "seeds": seeds, "pairs": [list(p) for p in pairs], "details": details},
        indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
