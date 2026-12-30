"""三阶段产物读写与统一命名规则。

目录结构（results/<dataset>/<model>/ 下三级平级）：
  train/    seed_<seed>.pt                        阶段一最终模型检查点
  prune/    scores/seed_<seed>.pt                 逐种子独立评分与掩码
            vectors/seed_<seed>.pt                逐种子校准激活探针向量
            states/seed_<seed>/<tag>_<cond>.pt    各剪枝率的状态字典与 keep 掩码
  barrier/  summary.csv/.txt/.xlsx, pairs.csv, alpha_details.csv, details.json
"""
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from .utils import save_json, temporary_path


def torch_load(path: str):
    """兼容 PyTorch 新旧版本读取检查点。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def torch_save(value: dict, path: str) -> None:
    """原子写入 PyTorch 状态文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    torch.save(value, temporary)
    os.replace(temporary, target)


def ratio_tag(ratio: float) -> str:
    return f"r{int(round(float(ratio) * 1000)):03d}"


def train_state_path(train_dir: str, seed: int) -> Path:
    return Path(train_dir) / f"seed_{seed}.pt"


def load_train_state(train_dir: str, seed: int) -> Tuple[Dict[str, torch.Tensor], dict]:
    """读取阶段一最终模型；缺失时给出明确的上游阶段提示。"""
    path = train_state_path(train_dir, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到阶段一训练模型：{path}；请先运行阶段一 scripts/stage1_train.py。"
        )
    checkpoint = torch_load(str(path))
    state = checkpoint.get("model_state", checkpoint)
    state = {key: value.detach().float().cpu().clone()
             for key, value in state.items() if torch.is_floating_point(value)}
    return state, checkpoint


def scores_path(prune_dir: str, seed: int) -> Path:
    return Path(prune_dir) / "scores" / f"seed_{seed}.pt"


def vectors_path(prune_dir: str, seed: int) -> Path:
    return Path(prune_dir) / "vectors" / f"seed_{seed}.pt"


def save_scores(prune_dir: str, seed: int, payload: dict) -> Path:
    path = scores_path(prune_dir, seed)
    torch_save(payload, str(path))
    save_json(str(path.with_suffix(".json")), {
        "seed": seed,
        "score_method": payload.get("score_method"),
        "ratios": payload.get("ratios"),
        "layers": payload.get("layers"),
        "scores_summary": payload.get("scores_summary"),
    })
    return path


def load_scores(prune_dir: str, seed: int) -> dict:
    path = scores_path(prune_dir, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到 seed={seed} 的评分/掩码：{path}；请先运行阶段二 scripts/stage2_prune.py。"
        )
    return torch_load(str(path))


def save_vectors(prune_dir: str, seed: int, vectors: Dict[str, "object"]) -> Path:
    path = vectors_path(prune_dir, seed)
    torch_save({"seed": seed, "vectors": vectors}, str(path))
    return path


def load_vectors(prune_dir: str, seed: int) -> Dict[str, "object"]:
    path = vectors_path(prune_dir, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到 seed={seed} 的校准探针向量：{path}；请先运行阶段二。"
        )
    return torch_load(str(path))["vectors"]


def prune_state_path(prune_dir: str, seed: int, ratio: float, condition: str) -> Path:
    tag = ratio_tag(ratio)
    return Path(prune_dir) / "states" / f"seed_{seed}" / f"{tag}_{condition}.pt"


def save_prune_state(prune_dir: str, seed: int, ratio: float, condition: str,
                     state_dict: dict, keep: Dict[str, "object"],
                     extra: Optional[dict] = None) -> Path:
    path = prune_state_path(prune_dir, seed, ratio, condition)
    payload = {
        "seed": int(seed),
        "ratio": float(ratio),
        "condition": condition,
        "state_dict": {key: value.detach().cpu() for key, value in state_dict.items()},
        "keep": keep,
    }
    if extra:
        payload.update(extra)
    torch_save(payload, str(path))
    return path


def load_prune_state(path: str) -> Tuple[dict, dict, dict]:
    """返回 (state_dict, keep, metadata)。"""
    payload = torch_load(str(path))
    return payload["state_dict"], payload["keep"], payload
