import csv
import fcntl
import json
import os
import random
import time
import uuid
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


def resolve_device(value: str = "cuda:1", allow_cpu: bool = False) -> torch.device:
    """解析设备；默认强制 CUDA，显式 allow_cpu=True 时允许 CPU 冒烟测试。"""
    requested = str(value or "cuda:1").strip().lower()
    if requested == "cpu":
        if not allow_cpu:
            raise ValueError("训练阶段默认要求 CUDA GPU；CPU 仅用于显式允许的冒烟测试。")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        if allow_cpu:
            return torch.device("cpu")
        raise RuntimeError(
            "当前 PyTorch 未检测到可用 CUDA。请检查 NVIDIA 驱动、CUDA 版 PyTorch "
            "和服务器 GPU 状态，或在冒烟测试中显式允许 CPU。"
        )

    count = torch.cuda.device_count()
    if requested in ("auto", "cuda"):
        requested = "cuda:1" if count > 1 else "cuda:0"
    if not requested.startswith("cuda"):
        raise ValueError(f"无效设备配置：{value!r}，请使用 cuda:0 / cuda:1 / auto / cpu。")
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
    """返回当前设备的基础信息，供日志和状态文件记录。"""
    if device.type == "cpu":
        return {"device": "cpu", "gpu_name": "CPU", "torch_version": torch.__version__}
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


def temporary_path(path: str) -> Path:
    """为每个写入者生成唯一临时文件名，避免并发写同一 .tmp 互相覆盖。"""
    output = Path(path)
    return output.with_name(f".{output.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


class StageLock:
    """每个任务阶段目录的单实例文件锁（flock），阻止同一任务重复启动。"""

    def __init__(self, directory: str, name: str):
        self.path = ensure_dir(directory) / f".{name}.lock"
        self.fd = None

    def acquire(self, wait: bool = False, timeout: float = 0.0) -> "StageLock":
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not wait:
                    os.close(fd)
                    raise RuntimeError(
                        f"同一任务阶段已在运行：锁文件 {self.path}（持有者 PID "
                        f"{self._holder_pid()}）。请勿重复启动相同配置与阶段；"
                        "如需排队等待请使用 --wait-lock，或先结束前一个进程。"
                    )
                if time.monotonic() >= deadline and timeout > 0:
                    os.close(fd)
                    raise TimeoutError(
                        f"等待阶段锁超时（{timeout}s）：{self.path}（持有者 PID "
                        f"{self._holder_pid()}）"
                    )
                time.sleep(0.5)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        os.fsync(fd)
        self.fd = fd
        return self

    def _holder_pid(self) -> str:
        try:
            return Path(self.path).read_text(encoding="utf-8").strip() or "未知"
        except OSError:
            return "未知"

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None

    def __enter__(self) -> "StageLock":
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.release()


class StageLockSet:
    """一次启动涉及多个阶段目录时的组合文件锁；按固定顺序获取、逆序释放。"""

    def __init__(self, locks: Iterable[StageLock]):
        self.locks = sorted(locks, key=lambda item: str(item.path))

    def acquire(self, wait: bool = False, timeout: float = 0.0) -> "StageLockSet":
        acquired = []
        try:
            for lock in self.locks:
                lock.acquire(wait=wait, timeout=timeout)
                acquired.append(lock)
        except BaseException:
            for lock in reversed(acquired):
                lock.release()
            raise
        return self

    def release(self) -> None:
        for lock in reversed(self.locks):
            lock.release()

    def __enter__(self) -> "StageLockSet":
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.release()


def save_json(path: str, value) -> None:
    """原子写入 JSON，避免异常退出时留下半截状态文件。"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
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

    def log_progress(self, done: int, total: int, message: str = "", **fields) -> None:
        """打印进度并同步 ETA / 完成数到 status.json。"""
        total = max(int(total), 1)
        elapsed = (datetime.now().astimezone() - datetime.fromisoformat(
            self.state.get("started_at") or datetime.now().astimezone().isoformat()
        )).total_seconds()
        eta = max(0.0, elapsed / max(done, 1) * (total - done))
        progress = {
            "progress_done": int(done),
            "progress_total": int(total),
            "progress_ratio": round(done / total, 6),
            "eta_seconds": round(eta, 1),
        }
        progress.update(fields)
        suffix = f" | ETA={eta / 60:.1f} min" if eta > 0 else ""
        self.log(f"{message} ({done}/{total}){suffix}", **progress)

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
    temporary = temporary_path(path)
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
    temporary.replace(output)
