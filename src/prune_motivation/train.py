"""阶段一纯训练逻辑：原子检查点、断点恢复、最终模型保存（无评分/剪枝/可视化）。"""
import os
import random
import signal
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .registry import build_model
from .utils import gpu_memory_summary, save_json, seed_everything, temporary_path


def _atomic_torch_save(value: dict, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    torch.save(value, temporary)
    os.replace(temporary, target)


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _training_signature(config: dict) -> dict:
    ignored = {"seeds", "resume_from_checkpoint", "checkpoint_every_epochs", "log_every_steps"}
    return {key: value for key, value in config.items() if key not in ignored}


def _rng_state() -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _training_log(path: str, message: str) -> None:
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    if path:
        log_path = Path(path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, num_classes: int = 10) -> Dict[str, float]:
    model.eval()
    total_loss = correct = total = 0
    per_class_correct = [0] * num_classes
    per_class_total = [0] * num_classes
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += float(F.cross_entropy(logits, labels, reduction="sum").item())
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += int(labels.numel())
        for cls in range(num_classes):
            mask = labels == cls
            per_class_total[cls] += int(mask.sum().item())
            per_class_correct[cls] += int(((predictions == labels) & mask).sum().item())
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "count": total,
        "per_class_accuracy": [per_class_correct[i] / max(per_class_total[i], 1)
                               for i in range(num_classes)],
    }


def train_model(model, train_loader: DataLoader, training_config: dict,
                device: torch.device, seed: int, resume_state: dict = None,
                checkpoint_file: str = None, status_file: str = None,
                log_file: str = None, allow_cpu: bool = False) -> dict:
    """逐 epoch 原子保存检查点；中断后可从最近完整 epoch 恢复。"""
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("训练默认要求 CUDA GPU；CPU 仅用于显式允许的冒烟测试。")
    seed_everything(seed)
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(training_config.get("lr", 0.01)),
        momentum=float(training_config.get("momentum", 0.9)),
        weight_decay=float(training_config.get("weight_decay", 5e-4)),
        nesterov=bool(training_config.get("nesterov", False)),
    )
    epochs = int(training_config.get("epochs", 50))
    if epochs < 1:
        raise ValueError("training.epochs 必须大于 0。")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, start_epoch = [], 0
    if resume_state is not None:
        saved_config = resume_state.get("training_config", {})
        if _training_signature(saved_config) != _training_signature(training_config):
            raise RuntimeError("断点配置与当前训练配置不一致；请恢复原配置或 force_retrain=true。")
        if int(resume_state.get("seed", seed)) != seed:
            raise RuntimeError("断点中的随机种子与当前配置不一致。")
        model.load_state_dict(resume_state["model_state"])
        if "optimizer_state" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer_state"])
        if "scheduler_state" in resume_state:
            scheduler.load_state_dict(resume_state["scheduler_state"])
        history = list(resume_state.get("training_history", []))
        start_epoch = int(resume_state.get("completed_epoch", 0))
        _restore_rng_state(resume_state.get("rng_state", {}))
        _training_log(log_file, f"从断点恢复：seed={seed}, 已完成 epoch={start_epoch}/{epochs}")
    if len(train_loader) == 0:
        raise ValueError("训练 DataLoader 为空。")

    log_every_steps = max(1, int(training_config.get("log_every_steps", 50)))
    checkpoint_every = max(1, int(training_config.get("checkpoint_every_epochs", 1)))
    total_steps = len(train_loader)
    epoch_durations = []
    status = {"status": "running", "seed": seed, "device": str(device),
              "total_epochs": epochs, "last_completed_epoch": start_epoch,
              "started_at": datetime.now().astimezone().isoformat(),
              "checkpoint_file": checkpoint_file}
    if status_file:
        save_json(status_file, status)
    previous_sigterm = None
    try:
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(KeyboardInterrupt()))
    except (ValueError, OSError):
        previous_sigterm = None

    try:
        for epoch_index in range(start_epoch, epochs):
            epoch_number = epoch_index + 1
            epoch_start = time.perf_counter()
            model.train()
            loss_sum = correct = count = 0
            for step, (images, labels) in enumerate(train_loader, start=1):
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()
                batch_count = int(labels.size(0))
                loss_sum += float(loss.item()) * batch_count
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                count += batch_count
                if step == 1 or step % log_every_steps == 0 or step == total_steps:
                    elapsed = max(time.perf_counter() - epoch_start, 1e-9)
                    _training_log(log_file, f"seed={seed} | epoch={epoch_number}/{epochs} "
                                  f"| batch={step}/{total_steps} | loss={loss_sum/max(count,1):.5f} "
                                  f"| acc={correct/max(count,1):.4f} | speed={count/elapsed:.1f} imgs/s")
                    status.update({"current_epoch": epoch_number, "current_batch": step,
                                   "current_train_loss": loss_sum / max(count, 1),
                                   "current_train_accuracy": correct / max(count, 1),
                                   **gpu_memory_summary(device)})
                    if status_file:
                        save_json(status_file, status)
            scheduler.step()
            epoch_seconds = time.perf_counter() - epoch_start
            epoch_durations.append(epoch_seconds)
            row = {"epoch": epoch_number, "train_loss": loss_sum / max(count, 1),
                   "train_accuracy": correct / max(count, 1),
                   "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": epoch_seconds}
            history.append(row)
            checkpoint = {
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "completed_epoch": epoch_number, "seed": seed,
                "training_history": history, "training_config": dict(training_config),
                "rng_state": _rng_state(), "complete": epoch_number >= epochs,
                "saved_at": datetime.now().astimezone().isoformat(),
            }
            if checkpoint_file and (epoch_number % checkpoint_every == 0 or epoch_number >= epochs):
                _atomic_torch_save(checkpoint, checkpoint_file)
            avg = sum(epoch_durations) / len(epoch_durations)
            remaining = max(0, epochs - epoch_number) * avg
            status.update({"status": "running", "last_completed_epoch": epoch_number,
                           "current_epoch": epoch_number, "train_loss": row["train_loss"],
                           "train_accuracy": row["train_accuracy"], "learning_rate": row["lr"],
                           "epoch_seconds": epoch_seconds,
                           "estimated_remaining_seconds": remaining,
                           "updated_at": datetime.now().astimezone().isoformat(),
                           **gpu_memory_summary(device)})
            if status_file:
                save_json(status_file, status)
            _training_log(log_file, f"epoch 完成：{epoch_number}/{epochs} | loss={row['train_loss']:.5f} "
                          f"| acc={row['train_accuracy']:.4f} | 用时={epoch_seconds/60:.1f} min "
                          f"| 预计剩余={remaining/60:.1f} min")
    except KeyboardInterrupt:
        status.update({"status": "interrupted", "last_completed_epoch": len(history),
                       "interrupted_at": datetime.now().astimezone().isoformat()})
        if status_file:
            save_json(status_file, status)
        _training_log(log_file, "训练被中断；最近完整 epoch 检查点已保留。")
        raise
    except Exception as exc:
        status.update({"status": "failed", "error_type": type(exc).__name__,
                       "error_message": str(exc), "traceback": traceback.format_exc()})
        if status_file:
            save_json(status_file, status)
        _training_log(log_file, f"训练异常：{type(exc).__name__}: {exc}")
        raise
    finally:
        if previous_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm)
            except (ValueError, OSError):
                pass
    status.update({"status": "completed", "last_completed_epoch": epochs,
                   "finished_at": datetime.now().astimezone().isoformat(),
                   **gpu_memory_summary(device)})
    if status_file:
        save_json(status_file, status)
    _training_log(log_file, f"训练全部完成：seed={seed}, epochs={epochs}")
    return {"history": history}


def checkpoint_path(train_dir: str, seed: int) -> str:
    return str(Path(train_dir) / f"seed_{seed}.pt")


def latest_checkpoint_path(train_dir: str, seed: int) -> str:
    return str(Path(train_dir) / "_latest" / f"seed_{seed}_latest.pt")


def load_or_train(seed: int, train_dir: str, train_loader: DataLoader,
                  training_config: dict, device: torch.device,
                  train_if_missing: bool = True, force_retrain: bool = False,
                  model_factory: Optional[Callable] = None,
                  allow_cpu: bool = False) -> nn.Module:
    """加载已完成模型；若只有 latest 检查点则自动恢复训练。返回最终模型。"""
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("训练默认要求 CUDA GPU；CPU 仅用于显式允许的冒烟测试。")
    factory = model_factory or build_model
    final_path = checkpoint_path(train_dir, seed)
    latest_path = latest_checkpoint_path(train_dir, seed)
    Path(final_path).parent.mkdir(parents=True, exist_ok=True)
    Path(latest_path).parent.mkdir(parents=True, exist_ok=True)
    status_path = str(Path(train_dir) / "_logs" / f"seed_{seed}_status.json")
    log_path = str(Path(train_dir) / "_logs" / f"seed_{seed}.log")

    forced_resume = None
    if force_retrain:
        if os.path.isfile(latest_path):
            candidate = _torch_load(latest_path)
            compatible = (int(candidate.get("seed", seed)) == seed and
                          _training_signature(candidate.get("training_config", {})) ==
                          _training_signature(training_config))
            if compatible and (not candidate.get("complete", False) or not os.path.isfile(final_path)):
                forced_resume = candidate
                if os.path.isfile(final_path):
                    os.remove(final_path)
                _training_log(log_path, f"force_retrain：保留本次中断断点并恢复 seed={seed}")
            else:
                for path in (final_path, latest_path):
                    if os.path.exists(path):
                        os.remove(path)
                _training_log(log_path, f"force_retrain：清理 seed={seed} 旧检查点")
        elif os.path.isfile(final_path):
            os.remove(final_path)
            _training_log(log_path, f"force_retrain：删除旧检查点 {final_path}")

    if os.path.isfile(final_path) and not force_retrain:
        checkpoint = _torch_load(final_path)
        saved_config = checkpoint.get("training_config")
        if saved_config is None:
            raise RuntimeError(f"检查点缺少训练配置元数据：{final_path}；请 force_retrain=true。")
        if _training_signature(saved_config) != _training_signature(training_config):
            raise RuntimeError(f"检查点训练配置与当前不一致：{final_path}；请 force_retrain=true。")
        model = factory()
        model.load_state_dict(checkpoint.get("model_state", checkpoint))
        save_json(status_path, {"status": "loaded_existing", "seed": seed,
                                "checkpoint_file": final_path,
                                "loaded_at": datetime.now().astimezone().isoformat(),
                                "completed_epoch": checkpoint.get("completed_epoch")})
        _training_log(log_path, f"载入已有完整模型：{final_path}")
        return model.to(device)

    resume_state = forced_resume
    resume_enabled = bool(training_config.get("resume_from_checkpoint", True))
    if resume_state is None and os.path.isfile(latest_path) and not force_retrain and resume_enabled:
        resume_state = _torch_load(latest_path)
        _training_log(log_path, f"发现断点 {latest_path}，尝试恢复")
    elif resume_state is None and os.path.isfile(latest_path) and not force_retrain:
        os.remove(latest_path)
    if resume_state is None and not train_if_missing:
        raise FileNotFoundError(f"未找到完整模型：{final_path}；请启用 train_if_missing。")

    from .utils import device_summary
    gpu_info = device_summary(device)
    seed_everything(seed)
    model = factory()
    result = train_model(model, train_loader, training_config, device, seed,
                         resume_state=resume_state, checkpoint_file=latest_path,
                         status_file=status_path, log_file=log_path, allow_cpu=allow_cpu)
    final_checkpoint = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "seed": seed, "training_history": result["history"],
        "training_config": dict(training_config),
        "completed_epoch": int(training_config.get("epochs", 50)),
        "complete": True, "device": str(device), "gpu_name": gpu_info.get("gpu_name"),
        "saved_at": datetime.now().astimezone().isoformat(),
    }
    _atomic_torch_save(final_checkpoint, final_path)
    save_json(status_path, {"status": "completed", "seed": seed,
                            "checkpoint_file": final_path,
                            "completed_epoch": final_checkpoint["completed_epoch"],
                            "finished_at": datetime.now().astimezone().isoformat(), **gpu_info})
    _training_log(log_path, f"最终模型已保存：{final_path}")
    return model.to(device)
