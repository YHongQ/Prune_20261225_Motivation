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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AlexCifarNet, build_model
from .utils import gpu_memory_summary, save_json, seed_everything


def _atomic_torch_save(value: dict, path: str) -> None:
    """先写临时文件，再原子替换，降低中断造成检查点损坏的风险。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, target)


def _torch_load(path: str):
    """兼容不同 PyTorch 版本读取本项目自己生成的检查点。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _training_signature(config: dict) -> dict:
    """只比较会改变模型训练轨迹的配置，忽略种子列表和日志/检查点频率。"""
    ignored = {
        "seeds", "resume_from_checkpoint",
        "checkpoint_every_epochs", "log_every_steps",
    }
    return {key: value for key, value in config.items() if key not in ignored}


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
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


def evaluate(model: AlexCifarNet, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    per_class_correct = [0] * 10
    per_class_total = [0] * 10
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += float(loss.item())
        predictions = logits.argmax(dim=1)
        total_correct += int((predictions == labels).sum().item())
        total += int(labels.numel())
        for cls in range(10):
            mask = labels == cls
            per_class_total[cls] += int(mask.sum().item())
            per_class_correct[cls] += int(((predictions == labels) & mask).sum().item())
    result = {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
        "count": total,
    }
    result["per_class_accuracy"] = [
        per_class_correct[i] / max(per_class_total[i], 1) for i in range(10)
    ]
    return result


def train_model(model: AlexCifarNet, train_loader: DataLoader,
                training_config: dict, device: torch.device,
                seed: int, resume_state: dict = None,
                checkpoint_file: str = None, status_file: str = None,
                log_file: str = None) -> dict:
    """训练模型，并按 epoch 保存包含优化器状态的可恢复检查点。

    中断后会从最近一个完整 epoch 继续训练；当前未完成的 epoch 会在重启时重做。
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("训练阶段强制要求 CUDA GPU，禁止使用 CPU。")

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    history = []
    start_epoch = 0
    if resume_state is not None:
        saved_config = resume_state.get("training_config", {})
        if _training_signature(saved_config) != _training_signature(training_config):
            raise RuntimeError(
                "发现未完成的训练检查点，但训练配置与当前配置不一致。"
                "为避免错误恢复，请恢复原配置，或设置 force_retrain=true 重新训练。"
            )
        if int(resume_state.get("seed", seed)) != seed:
            raise RuntimeError("训练检查点中的随机种子与当前配置不一致。")
        model.load_state_dict(resume_state["model_state"])
        if "optimizer_state" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer_state"])
        if "scheduler_state" in resume_state:
            scheduler.load_state_dict(resume_state["scheduler_state"])
        history = list(resume_state.get("training_history", []))
        start_epoch = int(resume_state.get("completed_epoch", 0))
        _restore_rng_state(resume_state.get("rng_state", {}))
        _training_log(
            log_file,
            f"从检查点恢复：seed={seed}, 已完成 epoch={start_epoch}/{epochs}",
        )

    if len(train_loader) == 0:
        raise ValueError("训练 DataLoader 为空，请检查数据集拆分配置。")

    log_every_steps = max(1, int(training_config.get("log_every_steps", 50)))
    checkpoint_every = max(1, int(training_config.get("checkpoint_every_epochs", 1)))
    total_steps = len(train_loader)
    epoch_durations = []
    status = {
        "status": "running",
        "seed": seed,
        "device": str(device),
        "total_epochs": epochs,
        "last_completed_epoch": start_epoch,
        "started_at": datetime.now().astimezone().isoformat(),
        "checkpoint_file": checkpoint_file,
    }
    if status_file:
        save_json(status_file, status)

    # 将 SIGTERM 转为 KeyboardInterrupt，使程序尽量写出中断状态。
    previous_sigterm = None
    try:
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda _sig, _frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    except (ValueError, OSError):
        previous_sigterm = None

    try:
        for epoch_index in range(start_epoch, epochs):
            epoch_number = epoch_index + 1
            epoch_start = time.perf_counter()
            model.train()
            loss_sum = 0.0
            correct = 0
            count = 0

            for step, (images, labels) in enumerate(train_loader, start=1):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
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
                    message = (
                        f"seed={seed} | epoch={epoch_number}/{epochs} "
                        f"| batch={step}/{total_steps} "
                        f"| loss={loss_sum / max(count, 1):.5f} "
                        f"| accuracy={correct / max(count, 1):.4f} "
                        f"| speed={count / elapsed:.1f} images/s"
                    )
                    _training_log(log_file, message)
                    status.update({
                        "current_epoch": epoch_number,
                        "current_batch": step,
                        "total_batches": total_steps,
                        "seen_images": count,
                        "current_train_loss": loss_sum / max(count, 1),
                        "current_train_accuracy": correct / max(count, 1),
                        **gpu_memory_summary(device),
                    })
                    if status_file:
                        save_json(status_file, status)

            scheduler.step()
            epoch_seconds = time.perf_counter() - epoch_start
            epoch_durations.append(epoch_seconds)
            row = {
                "epoch": epoch_number,
                "train_loss": loss_sum / max(count, 1),
                "train_accuracy": correct / max(count, 1),
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_seconds": epoch_seconds,
            }
            history.append(row)

            completed_epoch = epoch_number
            checkpoint = {
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "completed_epoch": completed_epoch,
                "seed": seed,
                "training_history": history,
                "training_config": dict(training_config),
                "rng_state": _rng_state(),
                "complete": completed_epoch >= epochs,
                "saved_at": datetime.now().astimezone().isoformat(),
            }
            if checkpoint_file and (
                completed_epoch % checkpoint_every == 0 or completed_epoch >= epochs
            ):
                _atomic_torch_save(checkpoint, checkpoint_file)

            average_epoch_time = sum(epoch_durations) / len(epoch_durations)
            remaining_seconds = max(0, epochs - completed_epoch) * average_epoch_time
            status.update({
                "status": "running",
                "last_completed_epoch": completed_epoch,
                "current_epoch": completed_epoch,
                "current_batch": total_steps,
                "total_batches": total_steps,
                "train_loss": row["train_loss"],
                "train_accuracy": row["train_accuracy"],
                "learning_rate": row["lr"],
                "epoch_seconds": epoch_seconds,
                "estimated_remaining_seconds": remaining_seconds,
                "updated_at": datetime.now().astimezone().isoformat(),
                **gpu_memory_summary(device),
            })
            if status_file:
                save_json(status_file, status)
            _training_log(
                log_file,
                f"epoch 完成：{epoch_number}/{epochs} | "
                f"loss={row['train_loss']:.5f} | acc={row['train_accuracy']:.4f} "
                f"| lr={row['lr']:.6g} | 用时={epoch_seconds / 60:.1f} min "
                f"| 预计剩余={remaining_seconds / 60:.1f} min",
            )

    except KeyboardInterrupt:
        status.update({
            "status": "interrupted",
            "last_completed_epoch": len(history),
            "interrupted_at": datetime.now().astimezone().isoformat(),
            "message": "训练被中断；恢复时从最近一个完整 epoch 的检查点继续。",
        })
        if status_file:
            save_json(status_file, status)
        _training_log(log_file, "训练被中断；最近一个完整 epoch 的检查点已保留。")
        raise
    except Exception as exc:
        status.update({
            "status": "failed",
            "last_completed_epoch": int(status.get("last_completed_epoch", start_epoch)),
            "failed_at": datetime.now().astimezone().isoformat(),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
        })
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

    status.update({
        "status": "completed",
        "last_completed_epoch": epochs,
        "finished_at": datetime.now().astimezone().isoformat(),
        **gpu_memory_summary(device),
    })
    if status_file:
        save_json(status_file, status)
    _training_log(log_file, f"训练全部完成：seed={seed}, epochs={epochs}")
    return {"history": history}


def checkpoint_path(output_dir: str, seed: int) -> str:
    return str(Path(output_dir) / "checkpoints" / f"alexcifarnet_seed_{seed}.pt")


def latest_checkpoint_path(output_dir: str, seed: int) -> str:
    return str(Path(output_dir) / "checkpoints" / f"alexcifarnet_seed_{seed}_latest.pt")


def load_or_train(seed: int, output_dir: str, train_loader: DataLoader,
                  training_config: dict, device: torch.device,
                  train_if_missing: bool = True,
                  force_retrain: bool = False,
                  model_factory: Optional[Callable[[], AlexCifarNet]] = None) -> AlexCifarNet:
    """加载已完成模型；若只有 latest 检查点，则自动从中断处恢复。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("load_or_train 强制要求 CUDA GPU，禁止使用 CPU。")

    factory = model_factory or build_model
    final_path = checkpoint_path(output_dir, seed)
    latest_path = latest_checkpoint_path(output_dir, seed)
    checkpoint_dir = Path(final_path).parent
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    status_path = str(checkpoint_dir / f"training_seed_{seed}_status.json")
    log_path = str(checkpoint_dir / f"training_seed_{seed}.log")

    forced_resume_state = None
    if force_retrain:
        # 首次强制重训时清理旧模型；若这次重训曾被中断，则保留当前配置下的 latest 检查点。
        if os.path.isfile(latest_path):
            candidate = _torch_load(latest_path)
            compatible = (
                int(candidate.get("seed", seed)) == seed
                and _training_signature(candidate.get("training_config", {}))
                == _training_signature(training_config)
            )
            is_incomplete = not bool(candidate.get("complete", False))
            if compatible and (is_incomplete or not os.path.isfile(final_path)):
                forced_resume_state = candidate
                if os.path.isfile(final_path):
                    os.remove(final_path)
                _training_log(log_path, "检测到本次强制重训的中断检查点，保留并继续恢复。")
            else:
                for path in (final_path, latest_path):
                    if os.path.exists(path):
                        os.remove(path)
                _training_log(log_path, f"force_retrain=true：清理 seed={seed} 的旧检查点。")
        elif os.path.isfile(final_path):
            os.remove(final_path)
            _training_log(log_path, f"force_retrain=true：删除旧的完整模型检查点：{final_path}")

    if os.path.isfile(final_path) and not force_retrain:
        checkpoint = _torch_load(final_path)
        saved_config = checkpoint.get("training_config")
        if saved_config is None:
            raise RuntimeError(
                f"已有完整模型检查点缺少训练配置元数据：{final_path}。"
                "为避免误用旧模型，请设置 force_retrain=true 重新训练。"
            )
        if _training_signature(saved_config) != _training_signature(training_config):
            raise RuntimeError(
                f"已有模型的训练配置与当前配置不一致：{final_path}。"
                "如果需要按新配置（例如 100 epochs）训练，请设置 force_retrain=true。"
            )
        model = factory()
        state = checkpoint.get("model_state", checkpoint)
        model.load_state_dict(state)
        save_json(status_path, {
            "status": "loaded_existing",
            "seed": seed,
            "device": str(device),
            "checkpoint_file": final_path,
            "loaded_at": datetime.now().astimezone().isoformat(),
            "completed_epoch": checkpoint.get("completed_epoch"),
            "training_config": saved_config,
        })
        _training_log(log_path, f"载入已有完整模型：{final_path}")
        return model.to(device)

    resume_state = forced_resume_state
    resume_enabled = bool(training_config.get("resume_from_checkpoint", True))
    if resume_state is None and os.path.isfile(latest_path) and not force_retrain and resume_enabled:
        resume_state = _torch_load(latest_path)
        _training_log(
            log_path,
            f"发现训练检查点：{latest_path}；将自动尝试恢复训练。",
        )
    elif resume_state is None and os.path.isfile(latest_path) and not force_retrain and not resume_enabled:
        os.remove(latest_path)
        _training_log(log_path, "resume_from_checkpoint=false：移除旧断点并从头训练。")

    if resume_state is None and not train_if_missing:
        raise FileNotFoundError(
            f"未找到完整模型检查点：{final_path}。"
            f"请启用 train_if_missing，或先运行 scripts/train_models.py。"
        )

    from .utils import device_summary
    gpu_info = device_summary(device)
    _training_log(
        log_path,
        f"开始准备训练：seed={seed}, device={device}, GPU={gpu_info['gpu_name']}, "
        f"epochs={training_config.get('epochs', 50)}",
    )
    seed_everything(seed)
    model = factory()
    result = train_model(
        model, train_loader, training_config, device, seed,
        resume_state=resume_state,
        checkpoint_file=latest_path,
        status_file=status_path,
        log_file=log_path,
    )
    final_checkpoint = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "seed": seed,
        "training_history": result["history"],
        "training_config": dict(training_config),
        "completed_epoch": int(training_config.get("epochs", 50)),
        "complete": True,
        "device": str(device),
        "gpu_name": gpu_info["gpu_name"],
        "saved_at": datetime.now().astimezone().isoformat(),
    }
    _atomic_torch_save(final_checkpoint, final_path)
    _training_log(log_path, f"最终模型已保存：{final_path}")
    save_json(status_path, {
        "status": "completed",
        "seed": seed,
        "device": str(device),
        "checkpoint_file": final_path,
        "latest_checkpoint_file": latest_path,
        "completed_epoch": final_checkpoint["completed_epoch"],
        "total_epochs": int(training_config.get("epochs", 50)),
        "finished_at": datetime.now().astimezone().isoformat(),
        **gpu_info,
    })
    return model.to(device)
