from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping.")
    return config


def resolve_path(value: str, project_root: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(project_root) / path
    return str(path.resolve())
