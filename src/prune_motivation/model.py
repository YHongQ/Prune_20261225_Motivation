"""模型定义；模型注册表与拓扑推导见 registry.py。

包含 AlexCifarNet（SVHN/CIFAR-10 的 CIFAR 适配 AlexNet）、LeNet、ResNet50（CIFAR stem）、
VGG11、VGG16，结构与初始化口径参考 Code11/2026-11-25NewProj/experiment/src/models.py；
SVHNCNN 参考 Code11/2026-12_prune/models.py 中的同名轻量 CNN。
"""
import torch
import torch.nn as nn
from torchvision import models as tv_models


class AlexCifarNet(nn.Module):
    """CIFAR/SVHN 32×32 适配 AlexNet（参考工程 AlexCifarNet）。

    Conv(3,64,5) -> ReLU -> Pool -> LRN -> Conv(64,64,5) -> ReLU -> LRN
    -> Pool -> FC(4096,384) -> ReLU -> FC(384,192) -> ReLU -> FC(192,num_classes)。
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.LocalResponseNorm(4, alpha=0.001 / 9.0, beta=0.75, k=1),
            nn.Conv2d(64, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=False),
            nn.LocalResponseNorm(4, alpha=0.001 / 9.0, beta=0.75, k=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4096, 384),
            nn.ReLU(inplace=False),
            nn.Linear(384, 192),
            nn.ReLU(inplace=False),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(x), start_dim=1))


class LeNet(nn.Module):
    """28×28 灰度数据集（FashionMNIST/MNIST/EMNIST）用 LeNet，~61K 参数。"""

    def __init__(self, num_classes: int = 10, in_channels: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.conv1(x))
        out = torch.max_pool2d(out, 2)
        out = torch.relu(self.conv2(out))
        out = torch.max_pool2d(out, 2)
        out = torch.flatten(out, start_dim=1)
        out = torch.relu(self.fc1(out))
        out = torch.relu(self.fc2(out))
        return self.fc3(out)


def _xavier_init(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def build_resnet50(num_classes: int = 100, in_channels: int = 3,
                   image_dim: int = 32) -> nn.Module:
    """torchvision ResNet50 (weights=None)，32×32 输入使用参考工程 CIFAR stem。

    CIFAR stem: conv1 改为 3×3/s1/p1 + maxpool=Identity，避免把 32×32 压到 1×1；
    ImageNet stem (image_dim>=64) 保持原样。Xavier 初始化与参考工程一致。
    """
    model = tv_models.resnet50(weights=None)
    if image_dim is not None and image_dim <= 32:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1,
                                padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif in_channels != 3:
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                                padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, int(num_classes))
    _xavier_init(model)
    return model


def build_vgg(num_classes: int, in_channels: int = 3,
              variant: str = "vgg16") -> nn.Module:
    """torchvision VGG (weights=None)，纯串行结构、无残差连接。

    保留默认 kaiming 初始化（参考工程结论：对 VGG 分类头做 Xavier 会导致初始
    loss 过大且难恢复）。32×32 输入由 avgpool=AdaptiveAvgPool2d((7,7)) 自动适配。
    """
    variant = str(variant).strip().lower()
    factory = getattr(tv_models, variant, None)
    if factory is None or not callable(factory):
        raise ValueError(f"不支持的 VGG 变体：{variant!r}")
    model = factory(weights=None)
    if in_channels != 3:
        first_conv = nn.Conv2d(in_channels, 3, kernel_size=3, stride=1,
                               padding=1, dilation=1, groups=1, bias=True)
        model.features = nn.Sequential(first_conv, *list(model.features))
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, int(num_classes))
    return model


def build_vgg11(num_classes: int = 100, in_channels: int = 3) -> nn.Module:
    """torchvision VGG11 (weights=None)，比 VGG16 少 5 层卷积的纯串行模型。"""
    return build_vgg(num_classes=num_classes, in_channels=in_channels, variant="vgg11")


def build_vgg16(num_classes: int = 200, in_channels: int = 3) -> nn.Module:
    """torchvision VGG16 (weights=None)，保留默认 kaiming 初始化（参考工程结论）。"""
    return build_vgg(num_classes=num_classes, in_channels=in_channels, variant="vgg16")


class SVHNCNN(nn.Module):
    """SVHN 轻量 CNN（3 个卷积层 + BN + 全局平均池化，约 9.5 万参数）。

    结构与 Code11/2026-12_prune/models.py 的 SVHNCNN 一致：去掉参考 CNN 的大卷积
    与大 FC，保留 SVHN（32×32×3, 10 类）所需的基本层次特征，输出 raw logits。
    """

    supported_dims = {32}

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 16 -> 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(self.pool(self.features(x)), start_dim=1))


def build_configured_model(model_config: dict = None) -> nn.Module:
    from .registry import build_model
    return build_model({"model": dict(model_config or {})})


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
