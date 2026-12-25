from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def _quotas(total: int, classes: int) -> List[int]:
    base, remainder = divmod(total, classes)
    return [base + (1 if index < remainder else 0) for index in range(classes)]


def stratified_split(labels: Sequence[int], train_size: int, score_size: int,
                     match_size: int, seed: int, num_classes: int = 10) -> Dict[str, List[int]]:
    total = len(labels)
    if train_size + score_size + match_size > total:
        raise ValueError(
            "train_samples + score_samples + match_samples exceeds the CIFAR-10 train set."
        )
    rng = np.random.default_rng(seed)
    labels_array = np.asarray(labels, dtype=np.int64)
    train_q = _quotas(train_size, num_classes)
    score_q = _quotas(score_size, num_classes)
    match_q = _quotas(match_size, num_classes)
    groups = {"train": [], "score": [], "match": []}
    for cls in range(num_classes):
        indices = np.flatnonzero(labels_array == cls)
        rng.shuffle(indices)
        need = train_q[cls] + score_q[cls] + match_q[cls]
        if need > len(indices):
            raise ValueError(f"Not enough CIFAR-10 examples for class {cls}: need {need}.")
        groups["train"].extend(indices[:train_q[cls]].tolist())
        groups["score"].extend(indices[train_q[cls]:train_q[cls] + score_q[cls]].tolist())
        start = train_q[cls] + score_q[cls]
        groups["match"].extend(indices[start:start + match_q[cls]].tolist())

    # Interleave classes so prefixes of calibration pools remain approximately balanced.
    for key in groups:
        by_class = []
        for cls in range(num_classes):
            class_ids = [idx for idx in groups[key] if labels_array[idx] == cls]
            by_class.append(class_ids)
        interleaved = []
        max_len = max((len(x) for x in by_class), default=0)
        for pos in range(max_len):
            for class_ids in by_class:
                if pos < len(class_ids):
                    interleaved.append(class_ids[pos])
        groups[key] = interleaved
    rng.shuffle(groups["train"])
    return groups


def _loader(dataset, indices, batch_size: int, shuffle: bool,
            num_workers: int, pin_memory: bool):
    subset = Subset(dataset, list(indices))
    return DataLoader(
        subset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def build_cifar10_bundle(config: dict, split_seed: int = 2026) -> dict:
    root = Path(config.get("root", "./data")).expanduser()
    download = bool(config.get("download", False))
    if not download:
        dataset_dir = root / "cifar-10-batches-py"
        required_files = [
            "data_batch_1", "data_batch_2", "data_batch_3",
            "data_batch_4", "data_batch_5", "test_batch", "batches.meta",
        ]
        missing = [name for name in required_files if not (dataset_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"未在 {dataset_dir} 找到完整的 CIFAR-10 文件：{missing}。"
                "当前配置 download=false，不会自动联网下载。请确认 data.root 指向 CIFAR-10 数据目录。"
            )
    print(
        f"[数据集] CIFAR-10 root={root.resolve()} | download={download} "
        "| split_seed={split_seed}",
        flush=True,
    )
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    train_aug = datasets.CIFAR10(root=str(root), train=True, download=download,
                                 transform=train_transform)
    train_eval = datasets.CIFAR10(root=root, train=True, download=download,
                                  transform=eval_transform)
    test_set = datasets.CIFAR10(root=str(root), train=False, download=download,
                                transform=eval_transform)
    train_samples = int(config.get("train_samples", 45000))
    score_samples = int(config.get("score_samples", 2500))
    match_samples = int(config.get("match_samples", 2500))
    indices = stratified_split(
        train_aug.targets, train_samples, score_samples, match_samples,
        seed=split_seed, num_classes=10,
    )
    batch_size = int(config.get("batch_size", 128))
    num_workers = int(config.get("num_workers", 4))
    pin_memory = bool(config.get("pin_memory", True))
    print(
        f"[数据拆分] train={len(indices['train'])} | score={len(indices['score'])} "
        f"| match={len(indices['match'])} | test={len(test_set)} "
        f"| batch_size={batch_size} | workers={num_workers} | pin_memory={pin_memory}",
        flush=True,
    )
    return {
        "train_loader": _loader(train_aug, indices["train"], batch_size, True,
                                num_workers, pin_memory),
        "score_dataset": train_eval,
        "score_indices": indices["score"],
        "match_dataset": train_eval,
        "match_indices": indices["match"],
        "test_loader": DataLoader(
            test_set, batch_size=int(config.get("test_batch_size", batch_size)),
            shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        ),
        "num_classes": 10,
    }


def subset_loader(dataset, indices: Sequence[int], batch_size: int,
                  num_workers: int = 0, pin_memory: bool = False):
    selected = list(indices)
    if not selected:
        raise ValueError("Cannot create a DataLoader from an empty index list.")
    return _loader(dataset, selected, batch_size, False, num_workers, pin_memory)
