import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """统一设置 Python、NumPy 和 PyTorch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str = "cuda:1") -> torch.device:
    """强制使用 CUDA；不允许自动回退到 CPU。"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "本项目要求使用 NVIDIA GPU，但当前 PyTorch 未检测到可用 CUDA。"
            "请检查 NVIDIA 驱动、CUDA 版 PyTorch 和服务器 GPU 状态。"
        )

    count = torch.cuda.device_count()
    requested = str(value or "cuda:1").strip().lower()
    if requested == "auto":
        requested = "cuda:1" if count > 1 else "cuda:0"
    elif requested == "cuda":
        requested = "cuda:1" if count > 1 else "cuda:0"

    if not requested.startswith("cuda"):
        raise ValueError(
            f"检测到 device={value!r}。实验必须使用 GPU，请设置为 cuda:0 或 cuda:1。"
        )

    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"无效的 GPU 设备配置：{value!r}") from exc

    index = torch.cuda.current_device() if device.index is None else device.index
    if index < 0 or index >= count:
        raise RuntimeError(
            f"请求使用 {requested}，但当前只检测到 {count} 张 CUDA GPU。"
            f"可选设备为 cuda:0 至 cuda:{count - 1}。"
        )

    torch.cuda.set_device(index)
    return torch.device(f"cuda:{index}")


def device_summary(device: torch.device) -> dict:
    """返回当前 GPU 的基础信息，供日志和状态文件记录。"""
    if device.type != "cuda":
        raise RuntimeError("实验设备必须为 CUDA GPU。")
    index = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {
        "device": f"cuda:{index}",
        "gpu_name": props.name,
        "gpu_total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def gpu_memory_summary(device: torch.device) -> dict:
    """读取当前进程在指定 GPU 上的显存占用。"""
    if device.type != "cuda":
        return {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.synchronize(index)
    return {
        "gpu_memory_allocated_gb": round(torch.cuda.memory_allocated(index) / (1024 ** 3), 3),
        "gpu_memory_reserved_gb": round(torch.cuda.memory_reserved(index) / (1024 ** 3), 3),
        "gpu_memory_peak_gb": round(torch.cuda.max_memory_allocated(index) / (1024 ** 3), 3),
    }


def ensure_dir(path: str) -> Path:
    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime,)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize type {type(value)!r}")


def save_json(path: str, value) -> None:
    """原子写入 JSON，避免异常退出时留下半截状态文件。"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")
        handle.flush()
    temporary.replace(output)


class RunMonitor:
    """实验级运行状态监视器：同时维护终端日志、日志文件和状态 JSON。"""

    def __init__(self, directory: str, experiment_name: str):
        self.directory = ensure_dir(directory)
        self.experiment_name = experiment_name
        self.status_path = self.directory / "run_status.json"
        self.log_path = self.directory / "run.log"
        self.state = {
            "experiment": experiment_name,
            "status": "created",
            "started_at": None,
        }

    def start(self, **fields) -> None:
        self.state.update({
            "status": "running",
            "started_at": datetime.now().astimezone().isoformat(),
        })
        self.update(**fields)
        self.log("实验启动。")

    def update(self, **fields) -> None:
        self.state.update(fields)
        self.state["updated_at"] = datetime.now().astimezone().isoformat()
        save_json(str(self.status_path), self.state)

    def log(self, message: str, **fields) -> None:
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
        line = f"[{timestamp}] [{self.experiment_name}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        if fields:
            self.update(**fields)
        else:
            self.update()

    def complete(self, **fields) -> None:
        self.update(
            status="completed",
            finished_at=datetime.now().astimezone().isoformat(),
            **fields,
        )
        self.log("实验正常完成。")

    def fail(self, error: BaseException) -> None:
        self.update(
            status="failed",
            finished_at=datetime.now().astimezone().isoformat(),
            error_type=type(error).__name__,
            error_message=str(error),
        )
        self.log(f"实验异常终止：{type(error).__name__}: {error}")

    def interrupt(self) -> None:
        self.update(
            status="interrupted",
            finished_at=datetime.now().astimezone().isoformat(),
        )
        self.log("收到中断信号；已保留最近一次检查点和当前实验状态。")


def write_csv(path: str, rows: Iterable[Mapping]) -> None:
    rows = list(rows)
    if not rows:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
    temporary.replace(output)
