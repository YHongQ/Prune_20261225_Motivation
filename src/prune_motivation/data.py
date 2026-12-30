"""数据集划分与加载：CIFAR-10 / CIFAR-100 / TinyImageNet / FashionMNIST / SVHN。

预处理口径参考 Code11/2026-11-25NewProj/experiment/src/data_loader.py，
并按本工程需要额外提供无增强的确定性校准划分（score）与测试张量读取。
"""
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .config import resolve_path

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5, 0.5, 0.5)
CIFAR100_STD = (0.5, 0.5, 0.5)
FASHION_MEAN = (0.2860,)
FASHION_STD = (0.3530,)
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)


def _quotas(total: int, classes: int) -> List[int]:
    base, remainder = divmod(total, classes)
    return [base + (1 if index < remainder else 0) for index in range(classes)]


def _proportional_quotas(total: int, capacities: Sequence[int]) -> List[int]:
    """按各类可用容量比例分配 total，单类不超过其容量（最大余数法补齐）。"""
    capacities = [max(0, int(cap)) for cap in capacities]
    usable = min(max(0, int(total)), sum(capacities))
    if usable == 0:
        return [0] * len(capacities)
    raw = [usable * cap / sum(capacities) for cap in capacities]
    quotas = [min(int(value), cap) for value, cap in zip(raw, capacities)]
    remaining = usable - sum(quotas)
    order = sorted(range(len(capacities)),
                   key=lambda i: (-(raw[i] - int(raw[i])),
                                  -(capacities[i] - quotas[i]), i))
    for idx in order:
        if remaining <= 0:
            break
        if quotas[idx] < capacities[idx]:
            quotas[idx] += 1
            remaining -= 1
    return quotas


def stratified_split(labels: Sequence[int], train_size: int, score_size: int,
                     match_size: int, seed: int, num_classes: int = 10) -> Dict[str, List[int]]:
    """按类别分层抽样为 train / score（校准）/ match 三个互不重叠子集。

    均衡数据集沿用每类均匀配额；类别严重不均衡（如 SVHN 最少类仅 4659 张）时，
    均匀配额不可行，自动改为按各类真实容量比例分配，避免人为丢弃大量训练样本。
    """
    total = len(labels)
    if train_size + score_size + match_size > total:
        raise ValueError("train_samples + score_samples + match_samples 超过可用训练样本数。")
    rng = np.random.default_rng(seed)
    labels_array = np.asarray(labels, dtype=np.int64)
    per_class = [np.flatnonzero(labels_array == cls) for cls in range(num_classes)]
    for indices in per_class:
        rng.shuffle(indices)
    train_q = _quotas(train_size, num_classes)
    score_q = _quotas(score_size, num_classes)
    match_q = _quotas(match_size, num_classes)
    if any(train_q[c] + score_q[c] + match_q[c] > len(per_class[c])
           for c in range(num_classes)):
        capacities = [len(indices) for indices in per_class]
        score_q = _proportional_quotas(score_size, capacities)
        match_q = _proportional_quotas(
            match_size, [capacities[c] - score_q[c] for c in range(num_classes)]
        )
        train_q = _proportional_quotas(
            train_size,
            [capacities[c] - score_q[c] - match_q[c] for c in range(num_classes)],
        )
    groups = {"train": [], "score": [], "match": []}
    for cls, indices in enumerate(per_class):
        need = train_q[cls] + score_q[cls] + match_q[cls]
        if need > len(indices):
            raise ValueError(f"类别 {cls} 样本不足：需要 {need}，实际 {len(indices)}。")
        groups["train"].extend(indices[:train_q[cls]].tolist())
        groups["score"].extend(indices[train_q[cls]:train_q[cls] + score_q[cls]].tolist())
        start = train_q[cls] + score_q[cls]
        groups["match"].extend(indices[start:start + match_q[cls]].tolist())
    for key in groups:
        by_class = [[idx for idx in groups[key] if labels_array[idx] == cls]
                    for cls in range(num_classes)]
        interleaved = []
        for pos in range(max((len(x) for x in by_class), default=0)):
            for class_ids in by_class:
                if pos < len(class_ids):
                    interleaved.append(class_ids[pos])
        groups[key] = interleaved
    rng.shuffle(groups["train"])
    return groups


def _loader(dataset, indices: Sequence[int], batch_size: int, shuffle: bool,
            num_workers: int, pin_memory: bool):
    return DataLoader(
        Subset(dataset, list(indices)), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def _assemble_bundle(name: str, root, train_aug, train_eval, test_set,
                     targets: Sequence[int], num_classes: int,
                     image_shape: Tuple[int, int, int],
                     mean: Sequence[float], std: Sequence[float],
                     data_cfg: dict) -> dict:
    indices = stratified_split(
        targets,
        int(data_cfg.get("train_samples", 45000)),
        int(data_cfg.get("score_samples", 500)),
        int(data_cfg.get("match_samples", 500)),
        seed=int(data_cfg.get("split_seed", 20261225)),
        num_classes=num_classes,
    )
    batch_size = int(data_cfg.get("batch_size", 128))
    num_workers = int(data_cfg.get("num_workers", 4))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and num_workers > 0
    print(f"[数据集] {name} root={root} | train={len(indices['train'])} "
          f"| score={len(indices['score'])} | match={len(indices['match'])} "
          f"| test={len(test_set)}", flush=True)
    return {
        "name": name,
        "num_classes": num_classes,
        "image_shape": image_shape,
        "mean": tuple(mean),
        "std": tuple(std),
        "train_loader": _loader(train_aug, indices["train"], batch_size, True,
                                num_workers, pin_memory),
        "eval_dataset": train_eval,
        "score_indices": indices["score"],
        "match_indices": indices["match"],
        "test_dataset": test_set,
        "test_loader": DataLoader(
            test_set, batch_size=int(data_cfg.get("test_batch_size", batch_size)),
            shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        ),
        "split_summary": {key: len(value) for key, value in indices.items()},
    }


class _SVHNNoIntegrityCheck(datasets.SVHN):
    """跳过 MD5 完整性检查，兼容预置 train_32x32.mat / test_32x32.mat。"""

    def _check_integrity(self):
        return True


class _TinyImageNetVal(torch.utils.data.Dataset):
    """Tiny ImageNet val split：图像平铺在 val/images/，标签来自 val_annotations.txt。"""

    def __init__(self, root: str, wnid_to_idx: Dict[str, int],
                 transform=None, preload: bool = True):
        ann_path = os.path.join(root, "val", "val_annotations.txt")
        if not os.path.isfile(ann_path):
            raise FileNotFoundError(f"Tiny ImageNet 标注文件不存在：{ann_path}")
        self.samples = []
        with open(ann_path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                img_name, wnid = parts[0], parts[1]
                if wnid not in wnid_to_idx:
                    raise ValueError(f"val 标注中的 wnid {wnid} 不在 wnids.txt 中")
                self.samples.append(
                    (os.path.join(root, "val", "images", img_name), wnid_to_idx[wnid])
                )
        self.labels = [lbl for _, lbl in self.samples]
        self.targets = list(self.labels)
        self.transform = transform
        self._images = None
        if preload:
            self._images = []
            for path, _ in self.samples:
                with Image.open(path) as image:
                    self._images.append(image.convert("RGB"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self._images is not None:
            image = self._images[index]
        else:
            path, _ = self.samples[index]
            with Image.open(path) as raw:
                image = raw.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


class _PreloadedDataset(torch.utils.data.Dataset):
    """一次性预载 PIL RGB 图像，避免 TinyImageNet 训练中反复 JPEG 解码。"""

    def __init__(self, samples: List[tuple], transform=None,
                 class_to_idx: Optional[Dict[str, int]] = None):
        self.samples = list(samples)
        self.imgs = self.samples
        self.labels = [lbl for _, lbl in self.samples]
        self.targets = list(self.labels)
        self.class_to_idx = class_to_idx or {}
        self.classes = sorted(self.class_to_idx, key=lambda k: self.class_to_idx[k])
        self.transform = transform
        self.images = []
        for path, _ in self.samples:
            with Image.open(path) as image:
                self.images.append(image.convert("RGB"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def _prepare_tiny_imagenet(root) -> str:
    tiny_root = root / "tiny-imagenet-200"
    if (tiny_root / "train").is_dir():
        return str(tiny_root)
    zip_path = root / "tiny-imagenet-200.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Tiny ImageNet 数据未就绪：{root} 下既无 tiny-imagenet-200/ 解压目录，"
            "也无 tiny-imagenet-200.zip；请先放置官方数据包。"
        )
    import zipfile
    print(f"[数据集] 首次运行自动解包 Tiny ImageNet：{zip_path}", flush=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(str(root))
    if not (tiny_root / "train").is_dir():
        raise RuntimeError(f"解压后仍未找到 {tiny_root}/train，请检查 zip 内容")
    return str(tiny_root)


def build_cifar10_bundle(config: dict) -> dict:
    """构建 CIFAR-10 的训练增强划分、确定性校准划分与官方测试集。"""
    data_cfg = dict(config.get("dataset", {}))
    root = resolve_path(data_cfg.get("root", "./data"), config)
    download = bool(data_cfg.get("download", False))
    mean = tuple(data_cfg.get("mean", CIFAR10_MEAN))
    std = tuple(data_cfg.get("std", CIFAR10_STD))
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    if not download:
        required = ["data_batch_1", "data_batch_2", "data_batch_3",
                    "data_batch_4", "data_batch_5", "test_batch", "batches.meta"]
        missing = [name for name in required if not (root / "cifar-10-batches-py" / name).is_file()]
        if missing:
            raise FileNotFoundError(f"未在 {root} 找到完整 CIFAR-10 文件：{missing}")
    train_aug = datasets.CIFAR10(root=str(root), train=True, download=download,
                                 transform=train_transform)
    train_eval = datasets.CIFAR10(root=str(root), train=True, download=download,
                                  transform=eval_transform)
    test_set = datasets.CIFAR10(root=str(root), train=False, download=download,
                                transform=eval_transform)
    return _assemble_bundle(
        "cifar10", root, train_aug, train_eval, test_set, train_aug.targets,
        int(config.get("model", {}).get("num_classes", 10)), (3, 32, 32),
        mean, std, data_cfg,
    )


def build_cifar100_bundle(config: dict) -> dict:
    """CIFAR-100（32×32×3，100 类）：训练增强与归一化对齐参考工程。"""
    data_cfg = dict(config.get("dataset", {}))
    root = resolve_path(data_cfg.get("root", "./data"), config)
    download = bool(data_cfg.get("download", False))
    mean = tuple(data_cfg.get("mean", CIFAR100_MEAN))
    std = tuple(data_cfg.get("std", CIFAR100_STD))
    if not download and not (root / "cifar-100-python" / "train").is_file():
        raise FileNotFoundError(f"未在 {root} 找到 CIFAR-100 数据目录 cifar-100-python/")
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    train_aug = datasets.CIFAR100(root=str(root), train=True, download=download,
                                  transform=train_transform)
    train_eval = datasets.CIFAR100(root=str(root), train=True, download=download,
                                   transform=eval_transform)
    test_set = datasets.CIFAR100(root=str(root), train=False, download=download,
                                 transform=eval_transform)
    return _assemble_bundle(
        "cifar100", root, train_aug, train_eval, test_set, train_aug.targets,
        int(config.get("model", {}).get("num_classes", 100)), (3, 32, 32),
        mean, std, data_cfg,
    )


def build_tinyimagenet_bundle(config: dict) -> dict:
    """Tiny ImageNet-200（64×64×3，200 类）：train split 训练，val split 作测试集。

    训练增强与无 Normalize 口径对齐参考工程；校准与测试使用确定性 ToTensor。
    """
    data_cfg = dict(config.get("dataset", {}))
    root = resolve_path(data_cfg.get("root", "./data"), config)
    tiny_root = _prepare_tiny_imagenet(root)
    with open(os.path.join(tiny_root, "wnids.txt"), "r", encoding="utf-8") as handle:
        wnids = [line.strip() for line in handle if line.strip()]
    wnid_to_idx = {w: i for i, w in enumerate(sorted(wnids))}
    if len(wnid_to_idx) != 200:
        raise ValueError(f"wnids.txt 应含 200 个类别，实际 {len(wnid_to_idx)}")

    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))
    train_transform = transforms.Compose([
        to_rgb,
        transforms.ColorJitter(hue=0.05, saturation=0.05),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    eval_transform = transforms.Compose([to_rgb, transforms.ToTensor()])
    preload = bool(data_cfg.get("preload", True))

    folder = datasets.ImageFolder(root=os.path.join(tiny_root, "train"), transform=None)
    if folder.class_to_idx != wnid_to_idx:
        raise ValueError("ImageFolder 类别映射与 wnids.txt 不一致，请检查数据目录")
    train_aug = (_PreloadedDataset(folder.samples, transform=train_transform,
                                   class_to_idx=folder.class_to_idx)
                 if preload else
                 datasets.ImageFolder(root=os.path.join(tiny_root, "train"),
                                      transform=train_transform))
    # 校准划分使用无增强、非预载的 train ImageFolder（只读 500 张）
    train_eval = datasets.ImageFolder(root=os.path.join(tiny_root, "train"),
                                      transform=eval_transform)
    test_set = _TinyImageNetVal(tiny_root, wnid_to_idx, transform=eval_transform,
                                preload=preload)
    return _assemble_bundle(
        "tinyimagenet", root, train_aug, train_eval, test_set, train_aug.targets,
        int(config.get("model", {}).get("num_classes", 200)), (3, 64, 64),
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), data_cfg,
    )


def build_fashionmnist_bundle(config: dict) -> dict:
    """FashionMNIST（28×28×1，10 类）→ LeNet，归一化对齐参考工程。"""
    data_cfg = dict(config.get("dataset", {}))
    root = resolve_path(data_cfg.get("root", "./data"), config)
    download = bool(data_cfg.get("download", False))
    mean = tuple(data_cfg.get("mean", FASHION_MEAN))
    std = tuple(data_cfg.get("std", FASHION_STD))
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    train_aug = datasets.FashionMNIST(root=str(root), train=True, download=download,
                                      transform=transform)
    train_eval = datasets.FashionMNIST(root=str(root), train=True, download=download,
                                       transform=transform)
    test_set = datasets.FashionMNIST(root=str(root), train=False, download=download,
                                     transform=transform)
    return _assemble_bundle(
        "fashionmnist", root, train_aug, train_eval, test_set, train_aug.targets,
        int(config.get("model", {}).get("num_classes", 10)), (1, 28, 28),
        mean, std, data_cfg,
    )


def build_svhn_bundle(config: dict) -> dict:
    """SVHN（32×32×3，10 类）：直接使用根目录下的 train_32x32.mat / test_32x32.mat。"""
    data_cfg = dict(config.get("dataset", {}))
    root = resolve_path(data_cfg.get("root", "./data"), config)
    download = bool(data_cfg.get("download", False))
    mean = tuple(data_cfg.get("mean", SVHN_MEAN))
    std = tuple(data_cfg.get("std", SVHN_STD))
    if not download:
        missing = [f for f in ("train_32x32.mat", "test_32x32.mat")
                   if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"未在 {root} 找到 SVHN 文件：{missing}")
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    train_aug = _SVHNNoIntegrityCheck(root=str(root), split="train",
                                      download=False, transform=transform)
    train_eval = _SVHNNoIntegrityCheck(root=str(root), split="train",
                                       download=False, transform=transform)
    test_set = _SVHNNoIntegrityCheck(root=str(root), split="test",
                                     download=False, transform=transform)
    targets = np.asarray(train_aug.labels).reshape(-1).tolist()
    return _assemble_bundle(
        "svhn", root, train_aug, train_eval, test_set, targets,
        int(config.get("model", {}).get("num_classes", 10)), (3, 32, 32),
        mean, std, data_cfg,
    )


@torch.no_grad()
def calibration_data(bundle: dict, max_samples: int = 500) -> Dict[str, torch.Tensor]:
    """从 held-out score 划分取出确定性（无增强）校准张量与标签。"""
    dataset = bundle["eval_dataset"]
    indices = bundle["score_indices"]
    max_samples = max(1, min(int(max_samples), len(indices)))
    x = torch.stack([dataset[i][0] for i in indices[:max_samples]])
    y = torch.tensor([int(dataset[i][1]) for i in indices[:max_samples]], dtype=torch.long)
    return {"X": x, "Y": y}


@torch.no_grad()
def calibration_tensor(bundle: dict, max_samples: int = 500) -> torch.Tensor:
    """从 held-out score 划分取出确定性（无增强）校准张量 [N, C, H, W]。"""
    return calibration_data(bundle, max_samples)["X"]


@torch.no_grad()
def test_tensors(bundle: dict, max_samples: int = 0) -> Dict[str, torch.Tensor]:
    """取出测试集张量（max_samples<=0 表示全部测试样本）。"""
    dataset = bundle["test_dataset"]
    count = len(dataset) if int(max_samples) <= 0 else min(int(max_samples), len(dataset))
    x = torch.stack([dataset[i][0] for i in range(count)])
    y = torch.tensor([int(dataset[i][1]) for i in range(count)], dtype=torch.long)
    return {"X": x, "Y": y}
