"""基于已保存的模型、剪枝掩码与原始样本，逐样本重绘按评分排序的通道特征图。

每个样本单独前向一次，只使用该样本自身的通道特征，不跨样本平均或混合。
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .model import build_configured_model
from .plotting import plot_multi_layer_channel_atlas
from .visualization import capture_probe_feature_batch

_WORKER_STATE = {}


def _load_method_artifact(exp_dir: Path, seed: int, method: str):
    model_path = exp_dir / "models" / f"seed_{seed}_{method}.pt"
    mask_path = exp_dir / "masks" / f"seed_{seed}_{method}.npz"
    if not model_path.is_file():
        raise FileNotFoundError(f"未找到最终模型：{model_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"未找到剪枝掩码：{mask_path}")
    artifact = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_configured_model(artifact.get("model_config"))
    model.load_state_dict(artifact["model_state"])
    with np.load(mask_path) as cached:
        masks = {name: cached[name].copy() for name in cached.files}
    return model, masks


def _load_samples(exp_dir: Path):
    path = exp_dir / "visualization" / "samples" / "samples.pt"
    if not path.is_file():
        raise FileNotFoundError(f"未找到已保存的可视化样本：{path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _available_combinations(exp_dir: Path):
    models = sorted((exp_dir / "models").glob("seed_*_*.pt"))
    pairs = []
    for path in models:
        parts = path.stem.split("_")
        if len(parts) >= 3:
            pairs.append((int(parts[1]), "_".join(parts[2:])))
    return pairs


def _single_sample_specs(model, masks, layers: List[str],
                         sample_tensor: torch.Tensor, channels_per_row: int,
                         prefix: str = "") -> List[dict]:
    """对单个样本前向一次，构建每个层的排序通道特征图参数。"""
    specs = []
    with torch.no_grad():
        model.eval()
        for layer in layers:
            order_key = f"{layer}_order"
            score_key = f"{layer}_scores"
            if order_key not in masks or score_key not in masks:
                continue
            activation = capture_probe_feature_batch(
                model, sample_tensor, layer, next(model.parameters()).device
            )[0]
            features = activation.cpu().numpy()
            specs.append({
                "layer": f"{prefix}{layer}" if prefix else layer,
                "features": features,
                "order": masks[order_key],
                "scores": masks[score_key],
                "channels_per_row": channels_per_row,
            })
    return specs


def _init_worker(exp_dir: str, layers: list, channels_per_row: int,
                 dpi: int, device: str, out_dir: str):
    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "exp_dir": Path(exp_dir),
        "samples": _load_samples(Path(exp_dir)),
        "layers": list(layers),
        "channels_per_row": channels_per_row,
        "dpi": dpi,
        "device": torch.device(device),
        "out_dir": Path(out_dir),
        "models": {},
    })


def _render_one_task(pos: int, seed: int, method: str) -> str:
    """工作进程：加载（并缓存）该 (seed, method) 的模型与掩码，为单个样本出一张图。"""
    state = _WORKER_STATE
    key = (seed, method)
    if key not in state["models"]:
        model, masks = _load_method_artifact(state["exp_dir"], seed, method)
        state["models"][key] = (model.to(state["device"]).eval(), masks)
    model, masks = state["models"][key]
    samples = state["samples"]
    sample_tensor = samples["tensors"][pos:pos + 1].to(state["device"])
    specs = _single_sample_specs(
        model, masks, state["layers"], sample_tensor, state["channels_per_row"]
    )
    global_idx = int(samples["indices"][pos])
    cls = int(samples["classes"][pos])
    filename = (
        f"sample{pos:02d}_class{cls}_idx{global_idx}_seed{seed}_{method}.png"
    )
    path = state["out_dir"] / filename
    plot_multi_layer_channel_atlas(
        specs, str(path),
        title=f"seed {seed} | {method} | 单样本 类别{cls} / 样本#{global_idx}"
              f" | 按剪枝评分降序（r0=最高分）",
        dpi=state["dpi"],
    )
    return str(path)


def _render_one_task_tuple(task):
    return _render_one_task(*task)


def draw_per_sample_atlases(
    exp_dir: str,
    config: dict,
    seeds: Optional[List[int]] = None,
    methods: Optional[List[str]] = None,
    layers: Optional[List[str]] = None,
    sample_positions: Optional[List[int]] = None,
    layout: str = "per_sample_seed_method",
    output_subdir: str = "visualization/sorted_channels_per_sample",
    channels_per_row: Optional[int] = None,
    dpi: int = 120,
    device: Optional[str] = None,
    workers: int = 1,
) -> List[str]:
    """逐样本绘制排序通道特征图，返回生成的文件路径列表。

    layout:
      - per_sample_seed_method：每个 (样本, 种子, 评分算法) 一张图；
      - per_sample：每个样本一张图，内含全部 (种子, 评分算法) 区块。
    """
    if layout not in ("per_sample_seed_method", "per_sample"):
        raise ValueError(f"Unknown layout {layout!r}.")
    exp_dir = Path(exp_dir)
    vis_cfg = dict(config.get("visualization", {}))
    layers = list(layers or vis_cfg.get("layers", ["conv1", "conv2", "fc1", "fc2"]))
    channels_per_row = int(channels_per_row or vis_cfg.get("channels_per_row", 16))
    target_device = str(torch.device(device or config.get("device", "cuda:1")))
    samples = _load_samples(exp_dir)
    indices = samples["indices"].tolist()
    classes = samples["classes"].tolist()
    tensors = samples["tensors"]

    if sample_positions is None:
        sample_positions = list(range(len(indices)))
    for pos in sample_positions:
        if pos < 0 or pos >= len(indices):
            raise ValueError(f"样本位置 {pos} 超出范围 [0, {len(indices) - 1}]。")

    available = _available_combinations(exp_dir)
    if seeds is not None:
        seeds = [int(value) for value in seeds]
    if methods is not None:
        methods = [str(value).lower() for value in methods]
    combinations = [
        (seed, method) for seed, method in available
        if (seeds is None or seed in seeds) and (methods is None or method in methods)
    ]
    if not combinations:
        raise RuntimeError("没有找到可用的（种子，评分算法）模型/掩码组合。")

    out_dir = exp_dir / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    if layout == "per_sample_seed_method":
        tasks = [(pos, seed, method) for pos in sample_positions for seed, method in combinations]
        if workers > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(str(exp_dir), layers, channels_per_row, dpi, target_device, str(out_dir)),
            ) as executor:
                return list(executor.map(
                    _render_one_task_tuple, tasks,
                    chunksize=max(1, len(combinations) // workers),
                ))
        _init_worker(str(exp_dir), layers, channels_per_row, dpi, target_device, str(out_dir))
        return [_render_one_task(*task) for task in tasks]

    # per_sample：每个样本一张合并图，包含所有 (种子, 评分算法) 区块。
    written = []
    grouped_specs: Dict[int, List[dict]] = {pos: [] for pos in sample_positions}
    for seed, method in combinations:
        model, masks = _load_method_artifact(exp_dir, seed, method)
        model = model.to(torch.device(target_device)).eval()
        for pos in sample_positions:
            sample_tensor = tensors[pos:pos + 1].to(torch.device(target_device))
            grouped_specs[pos].extend(_single_sample_specs(
                model, masks, layers, sample_tensor, channels_per_row,
                prefix=f"seed{seed}/{method} ",
            ))
    for pos in sample_positions:
        global_idx = indices[pos]
        cls = classes[pos]
        filename = f"sample{pos:02d}_class{cls}_idx{global_idx}_all_models.png"
        path = out_dir / filename
        plot_multi_layer_channel_atlas(
            grouped_specs[pos], str(path),
            title=f"单样本 类别{cls} / 样本#{global_idx} | 全部模型与评分算法按剪枝评分降序",
            dpi=dpi,
        )
        written.append(str(path))
    return written
