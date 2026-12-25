import os
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AlexCifarNet, build_model
from .utils import seed_everything


@torch.no_grad()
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
                seed: int) -> dict:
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    history = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        correct = 0
        count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += int(labels.size(0))
        scheduler.step()
        history.append({
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(count, 1),
            "train_accuracy": correct / max(count, 1),
            "lr": optimizer.param_groups[0]["lr"],
        })
    return {"history": history}


def checkpoint_path(output_dir: str, seed: int) -> str:
    return str(Path(output_dir) / "checkpoints" / f"alexcifarnet_seed_{seed}.pt")


def load_or_train(seed: int, output_dir: str, train_loader: DataLoader,
                  training_config: dict, device: torch.device,
                  train_if_missing: bool = True,
                  force_retrain: bool = False) -> AlexCifarNet:
    path = checkpoint_path(output_dir, seed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.isfile(path) and not force_retrain:
        checkpoint = torch.load(path, map_location="cpu")
        model = build_model(num_classes=10)
        state = checkpoint.get("model_state", checkpoint)
        model.load_state_dict(state)
        return model.to(device)

    if not os.path.isfile(path) and not train_if_missing:
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Set train_if_missing=true or train it first."
        )
    seed_everything(seed)
    model = build_model(num_classes=10)
    train_result = train_model(model, train_loader, training_config, device, seed)
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "seed": seed,
        "training_history": train_result["history"],
        "training_config": training_config,
    }, path)
    return model.to(device)
