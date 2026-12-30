"""配置加载、继承合并、校验与三阶段输出路径解析。"""
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_SCORE_METHODS = ("taylor", "hrank", "group_fisher", "l1", "l2", "obc", "eagleeye")


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError("The YAML root must be a mapping.")
    parents = loaded.pop("inherit", None)
    if parents is None:
        merged = loaded
    else:
        if isinstance(parents, str):
            parents = [parents]
        merged = {}
        for parent in parents:
            parent_path = Path(parent).expanduser()
            if not parent_path.is_absolute():
                parent_path = config_path.parent / parent_path
            merged = _deep_merge(merged, load_config(str(parent_path)))
        merged = _deep_merge(merged, loaded)
    merged["config_file"] = str(config_path)
    root = Path(merged.get("project_root", ".")).expanduser()
    if not root.is_absolute():
        root = (config_path.parent.parent / root).resolve()
    merged["project_root"] = str(root)
    return merged


def resolve_path(value: str, config: Dict[str, Any]) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config.get("project_root", PROJECT_ROOT)) / path
    return path.resolve()


def task_key(config: Dict[str, Any]) -> str:
    dataset = str(config.get("dataset", {}).get("name", "")).strip().lower()
    model = str(config.get("model", {}).get("name", "")).strip().lower()
    if not dataset or not model:
        raise ValueError("配置必须包含 dataset.name 与 model.name。")
    return f"{dataset}_{model}"


def score_methods(config: Dict[str, Any], override: Any = None) -> List[str]:
    """解析本次要执行的剪枝评分方法列表（支持配置文件同时指定多种）。

    优先级：命令行 override（字符串可为逗号分隔） > pruning.score_methods（列表或字符串）
    > pruning.score_method > 默认 ["taylor"]。去重并保持配置中的顺序。
    """
    raw = override if override is not None else config.get("pruning", {}).get("score_methods")
    if raw is None:
        raw = config.get("pruning", {}).get("score_method", "taylor")
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(part).strip().lower() for part in raw if str(part).strip()]
    else:
        raise ValueError(f"pruning.score_methods 必须为字符串或字符串列表，实际为 {type(raw).__name__}")
    if not items:
        raise ValueError("pruning.score_methods 至少需要指定一种评分方法。")
    invalid = [method for method in items if method not in VALID_SCORE_METHODS]
    if invalid:
        raise ValueError(f"未知评分方法 {invalid}；可选：{list(VALID_SCORE_METHODS)}")
    return list(dict.fromkeys(items))


def run_dirs(config: Dict[str, Any], score_method: Any = None) -> Dict[str, Path]:
    """返回按评分方法隔离的目录。

    results/<dataset>/<model>/{train,prune_<score_method>,barrier_<score_method>}/
    训练模型在所有评分方法间共享；不同剪枝/屏障结果互不覆盖。
    """
    root = resolve_path(config.get("results_root", "./results"), config)
    task_root = root / str(config["dataset"]["name"]).strip().lower() / str(config["model"]["name"]).strip().lower()
    method = str(score_method if score_method is not None else
                 config.get("pruning", {}).get("score_method", "taylor")).strip().lower()
    if not method.replace("_", "").isalnum():
        raise ValueError(f"pruning.score_method 不能用于目录名：{method!r}")
    return {
        "root": task_root,
        "train": task_root / "train",
        "prune": task_root / f"prune_{method}",
        "barrier": task_root / f"barrier_{method}",
    }


def validate_config(config: Dict[str, Any]) -> None:
    for section in ("dataset", "model", "training", "pruning", "barrier"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"配置缺少 {section} 段。")
    seeds = config["training"].get("seeds", [])
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise ValueError("training.seeds 至少需要 2 个随机种子以进行两两屏障测量。")
    if int(config["barrier"].get("alpha_interior_steps", 15)) < 1:
        raise ValueError("barrier.alpha_interior_steps 必须为正整数。")
    ratios = config["pruning"].get("prune_ratios", [])
    if not ratios or any(not 0.0 <= float(r) < 1.0 for r in ratios):
        raise ValueError("pruning.prune_ratios 必须位于 [0, 1) 且非空。")
    if 0.0 not in [float(r) for r in ratios]:
        raise ValueError("pruning.prune_ratios 必须包含 0.0 作为未剪枝基线。")
    score_methods(config)
