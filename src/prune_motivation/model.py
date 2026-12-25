from typing import Dict

import torch
import torch.nn as nn


class AlexCifarNet(nn.Module):
    """AlexNet variant for CIFAR-10, adapted from the original project.

    Original layout:
      Conv(3,64,5) -> ReLU -> Pool -> LRN -> Conv(64,64,5) -> ReLU
      -> LRN -> Pool -> FC(4096,384) -> ReLU -> FC(384,192)
      -> ReLU -> FC(192,10).

    The flatten operation is dynamic so structurally pruned convolutional
    channels can be removed together with their downstream FC input blocks.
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


# Importance is measured on post-ReLU outputs. The probe layer used for
# activation reconstruction is downstream of pooling/LRN where applicable.
IMPORTANCE_MODULES: Dict[str, str] = {
    "conv1": "features.1",
    "conv2": "features.5",
    "fc1": "classifier.1",
    "fc2": "classifier.3",
}
PROBE_MODULES: Dict[str, str] = {
    "conv1": "features.3",   # after pool + LRN
    "conv2": "features.7",   # after LRN + pool, before flatten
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


def build_model(num_classes: int = 10) -> AlexCifarNet:
    return AlexCifarNet(num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def model_macs(model: AlexCifarNet, input_size: int = 32) -> int:
    """Approximate MACs for this fixed AlexCifarNet topology."""
    conv1 = model.features[0]
    conv2 = model.features[4]
    fc1, fc2, fc3 = model.classifier[0], model.classifier[2], model.classifier[4]
    h1 = input_size
    h2 = (h1 + 2 * conv1.padding[0] - conv1.dilation[0] *
          (conv1.kernel_size[0] - 1) - 1) // conv1.stride[0] + 1
    h2 = (h2 + 2 * 1 - 3) // 2 + 1  # first 3x3, stride-2 pool
    h3 = (h2 + 2 * conv2.padding[0] - conv2.dilation[0] *
          (conv2.kernel_size[0] - 1) - 1) // conv2.stride[0] + 1
    h3 = (h3 + 2 * 1 - 3) // 2 + 1  # second pool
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
