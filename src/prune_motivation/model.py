from typing import Dict

import torch
import torch.nn as nn


class AlexCifarNet(nn.Module):
    """参考原项目改写的 CIFAR-10 AlexNet 变体。

    原始网络结构：
      Conv(3,64,5) -> ReLU -> Pool -> LRN -> Conv(64,64,5) -> ReLU
      -> LRN -> Pool -> FC(4096,384) -> ReLU -> FC(384,192)
      -> ReLU -> FC(192,10).

    展平维度由实际特征图动态决定，因此结构化删除卷积通道时，
    可以同步删除后续全连接层中对应的输入权重块。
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
        out = self.features(x)
        out = torch.flatten(out, start_dim=1)
        return self.classifier(out)

    def forward_with_features(self, x: torch.Tensor):
        out = torch.flatten(self.features(x), start_dim=1)
        hidden = out
        for layer in self.classifier[:-1]:
            hidden = layer(hidden)
        return self.classifier[-1](hidden), hidden


# 重要性在 ReLU 后的激活上计算；重构实验使用的探测层位于相应池化/LRN 操作之后。
IMPORTANCE_MODULES: Dict[str, str] = {
    "conv1": "features.1",
    "conv2": "features.5",
    "fc1": "classifier.1",
    "fc2": "classifier.3",
}
PROBE_MODULES: Dict[str, str] = {
    "conv1": "features.3",   # 位于池化与 LRN 之后
    "conv2": "features.7",   # 位于 LRN 与池化之后、展平之前
    "fc1": "classifier.1",
    "fc2": "classifier.3",
}
PRODUCER_MODULES: Dict[str, str] = {
    "conv1": "features.0",
    "conv2": "features.4",
    "fc1": "classifier.0",
    "fc2": "classifier.2",
}
SUPPORTED_LAYERS = tuple(IMPORTANCE_MODULES.keys())


MODEL_REGISTRY = {
    "alexcifarnet": lambda num_classes=10: AlexCifarNet(num_classes=num_classes),
}


def build_model(num_classes: int = 10) -> AlexCifarNet:
    return AlexCifarNet(num_classes=num_classes)


def build_configured_model(model_config: dict = None) -> AlexCifarNet:
    """根据配置文件中的 model 字段构建模型。"""
    config = dict(model_config or {})
    name = str(config.get("name", "alexcifarnet")).lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model {name!r}; available models: {tuple(MODEL_REGISTRY)}."
        )
    return MODEL_REGISTRY[name](num_classes=int(config.get("num_classes", 10)))


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def model_macs(model: AlexCifarNet, input_size: int = 32) -> int:
    """针对当前 AlexCifarNet 固定结构估算乘加运算量（MACs）。"""
    conv1 = model.features[0]
    conv2 = model.features[4]
    fc1, fc2, fc3 = model.classifier[0], model.classifier[2], model.classifier[4]
    h1 = input_size
    h2 = (h1 + 2 * conv1.padding[0] - conv1.dilation[0] *
          (conv1.kernel_size[0] - 1) - 1) // conv1.stride[0] + 1
    h2 = (h2 + 2 * 1 - 3) // 2 + 1  # 第一个 3×3、步长为 2 的池化层
    h3 = (h2 + 2 * conv2.padding[0] - conv2.dilation[0] *
          (conv2.kernel_size[0] - 1) - 1) // conv2.stride[0] + 1
    h3 = (h3 + 2 * 1 - 3) // 2 + 1  # 第二个池化层
    conv1_macs = conv1.out_channels * input_size * input_size * (
        conv1.in_channels * conv1.kernel_size[0] * conv1.kernel_size[1]
    )
    conv2_macs = conv2.out_channels * h2 * h2 * (
        conv2.in_channels * conv2.kernel_size[0] * conv2.kernel_size[1]
    )
    fc1_macs = fc1.in_features * fc1.out_features
    fc2_macs = fc2.in_features * fc2.out_features
    fc3_macs = fc3.in_features * fc3.out_features
    return int(conv1_macs + conv2_macs + fc1_macs + fc2_macs + fc3_macs)
