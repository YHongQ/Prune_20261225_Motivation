"""数据集、模型注册与拓扑构建（串行模型自动推导，残差模型显式构建）。

扩展新任务只需在 DATASET_REGISTRY / MODEL_REGISTRY 注册一项；非串行拓扑
（如 ResNet50 的残差 stage）在 CUSTOM_TOPOLOGY_BUILDERS 中提供构建函数。
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .data import (
    CIFAR10_MEAN, CIFAR10_STD, CIFAR100_MEAN, CIFAR100_STD,
    FASHION_MEAN, FASHION_STD, SVHN_MEAN, SVHN_STD,
    build_cifar10_bundle, build_cifar100_bundle, build_fashionmnist_bundle,
    build_svhn_bundle, build_tinyimagenet_bundle,
)
from .model import AlexCifarNet, LeNet, SVHNCNN, build_resnet50, build_vgg11, build_vgg16


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    image_channel: int
    image_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    builder: Callable[[dict], dict]


@dataclass(frozen=True)
class LayerSpec:
    name: str
    kind: str                       # "conv" 或 "fc"
    producer: str                   # 主生产权重模块路径
    consumer: Optional[str]         # 主消费权重模块路径（最终分类头为 None 时用 head_module）
    channels: int                   # 输出通道/神经元数
    consumer_block: int             # 消费层每个通道对应的展平输入维度
    importance_module: str          # 计算重要性评分的激活钩子模块
    probe_module: str               # 计算通道激活相似度的探针钩子模块
    weight_key: str
    bias_key: Optional[str]
    consumer_weight_key: str
    extra_producers: Tuple[str, ...] = ()                  # 同组其余生产权重 key（dim0=channels）
    extra_consumers: Tuple[Tuple[str, int], ...] = ()      # 同组其余消费 (权重 key, block)
    affine_keys: Tuple[str, ...] = ()                      # 同组 BN affine 等 dim0=channels 的 key

    @property
    def producer_keys(self) -> Tuple[str, ...]:
        return (self.weight_key,) + tuple(self.extra_producers)

    @property
    def consumer_entries(self) -> Tuple[Tuple[str, int], ...]:
        return ((self.consumer_weight_key, int(self.consumer_block)),) + tuple(self.extra_consumers)

    def dim0_keys(self, state_keys: Optional[set] = None) -> Tuple[str, ...]:
        """dim0 与该层通道对齐的全部 state_dict key；给定 state_keys 时过滤无 bias 的卷积。"""
        keys = list(self.producer_keys)
        for key in keys:
            bias = key[:-len(".weight")] + ".bias" if key.endswith(".weight") else None
            if bias:
                keys.append(bias)
        keys.extend(self.affine_keys)
        if state_keys is not None:
            keys = [key for key in keys if key in state_keys]
        return tuple(dict.fromkeys(keys))


@dataclass(frozen=True)
class ModelTopology:
    model_name: str
    layers: Tuple[LayerSpec, ...]
    head_module: Optional[str]
    dim0_layers: Dict[str, str]                 # state_dict key -> 输出通道所属层名
    dim1_specs: Dict[str, Tuple[str, int]]      # state_dict key -> (输入通道所属层名, 每通道展平块大小)
    producer_modules: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.producer_modules:
            object.__setattr__(self, "producer_modules", {
                spec.name: (spec.producer,) + tuple(
                    key[:-len(".weight")] for key in spec.extra_producers
                    if key.endswith(".weight")
                )
                for spec in self.layers
            })

    def layer(self, name: str) -> LayerSpec:
        for spec in self.layers:
            if spec.name == name:
                return spec
        raise KeyError(f"拓扑中不存在层 {name!r}；可用层：{[s.name for s in self.layers]}")

    @property
    def layer_names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.layers)

    def summary(self) -> dict:
        return {
            "model": self.model_name,
            "layers": [
                {
                    "name": s.name, "kind": s.kind, "producer": s.producer,
                    "consumer": s.consumer, "channels": s.channels,
                    "consumer_block": s.consumer_block,
                    "importance_module": s.importance_module,
                    "probe_module": s.probe_module,
                    "producer_keys": list(s.producer_keys),
                    "consumer_entries": [list(item) for item in s.consumer_entries],
                    "affine_keys": list(s.affine_keys),
                }
                for s in self.layers
            ],
        }

    def availability_mask(self, keep: Dict[str, "torch.Tensor"], weight_key: str,
                          shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        """构造与权重张量可广播的布尔可用性掩码（True=该通道在模型中存在）。"""
        mask = torch.ones(shape, dtype=torch.bool, device=device)
        ndim = len(shape)
        if weight_key in self.dim0_layers:
            channel_mask = torch.as_tensor(
                keep[self.dim0_layers[weight_key]], dtype=torch.bool, device=device
            )
            view = [1] * ndim
            view[0] = int(channel_mask.numel())
            mask = mask & channel_mask.reshape(view)
        if weight_key in self.dim1_specs:
            layer_name, block = self.dim1_specs[weight_key]
            channel_mask = torch.as_tensor(
                keep[layer_name], dtype=torch.bool, device=device
            )
            if block > 1:
                channel_mask = torch.repeat_interleave(channel_mask, block)
            view = [1] * ndim
            view[1] = int(channel_mask.numel())
            mask = mask & channel_mask.reshape(view)
        return mask


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec(
        name="cifar10", num_classes=10, image_channel=3, image_size=32,
        mean=CIFAR10_MEAN, std=CIFAR10_STD, builder=build_cifar10_bundle,
    ),
    "cifar100": DatasetSpec(
        name="cifar100", num_classes=100, image_channel=3, image_size=32,
        mean=CIFAR100_MEAN, std=CIFAR100_STD, builder=build_cifar100_bundle,
    ),
    "tinyimagenet": DatasetSpec(
        name="tinyimagenet", num_classes=200, image_channel=3, image_size=64,
        mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), builder=build_tinyimagenet_bundle,
    ),
    "fashionmnist": DatasetSpec(
        name="fashionmnist", num_classes=10, image_channel=1, image_size=28,
        mean=(FASHION_MEAN[0], FASHION_MEAN[0], FASHION_MEAN[0]),
        std=(FASHION_STD[0], FASHION_STD[0], FASHION_STD[0]),
        builder=build_fashionmnist_bundle,
    ),
    "svhn": DatasetSpec(
        name="svhn", num_classes=10, image_channel=3, image_size=32,
        mean=SVHN_MEAN, std=SVHN_STD, builder=build_svhn_bundle,
    ),
}

MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "alexcifarnet": lambda num_classes=10, in_channels=3, image_dim=32: AlexCifarNet(num_classes=num_classes),
    "alexnet": lambda num_classes=10, in_channels=3, image_dim=32: AlexCifarNet(num_classes=num_classes),
    "lenet": lambda num_classes=10, in_channels=1, image_dim=28: LeNet(num_classes=num_classes, in_channels=in_channels),
    "resnet50": lambda num_classes=100, in_channels=3, image_dim=32: build_resnet50(
        num_classes=num_classes, in_channels=in_channels, image_dim=image_dim
    ),
    "vgg11": lambda num_classes=100, in_channels=3, image_dim=32: build_vgg11(
        num_classes=num_classes, in_channels=in_channels
    ),
    "vgg16": lambda num_classes=200, in_channels=3, image_dim=64: build_vgg16(
        num_classes=num_classes, in_channels=in_channels
    ),
    "svhncnn": lambda num_classes=10, in_channels=3, image_dim=32: SVHNCNN(
        num_classes=num_classes, in_channels=in_channels
    ),
}


def build_model(config: dict) -> nn.Module:
    name = str(config.get("model", {}).get("name", "alexcifarnet")).strip().lower()
    if name not in MODEL_REGISTRY:
        raise KeyError(f"未知模型 {name!r}；已注册：{sorted(MODEL_REGISTRY)}")
    spec = get_dataset_spec(config)
    model_cfg = config.get("model", {})
    num_classes = int(model_cfg.get("num_classes", spec.num_classes))
    in_channels = int(model_cfg.get("in_channels", spec.image_channel))
    image_dim = model_cfg.get("image_dim", spec.image_size)
    return MODEL_REGISTRY[name](num_classes=num_classes, in_channels=in_channels,
                                image_dim=image_dim)


def get_dataset_spec(config: dict) -> DatasetSpec:
    name = str(config.get("dataset", {}).get("name", "")).strip().lower()
    if name not in DATASET_REGISTRY:
        raise KeyError(f"未知数据集 {name!r}；已注册：{sorted(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[name]


def infer_topology(model: nn.Module, model_name: str = "custom") -> ModelTopology:
    """从串行 nn.Sequential / 线性堆叠中自动推导逐层剪枝拓扑与 state_dict 映射。

    最后一个带权重的模块默认视为分类头（只消费剪枝层，不作为剪枝目标）。
    非串行拓扑（如残差连接）需在 CUSTOM_TOPOLOGY_BUILDERS 中提供自定义 topology。
    """
    named = list(model.named_modules())
    order = {path: idx for idx, (path, _) in enumerate(named)}
    weighted = [(path, mod) for path, mod in named
                if isinstance(mod, (nn.Conv2d, nn.Linear))]
    if len(weighted) < 2:
        raise ValueError("模型至少需要两个带权重的 Conv2d/Linear 模块才能推导剪枝拓扑。")
    head_path, head_module = weighted[-1]
    producer_list = weighted[:-1]

    activations = (nn.ReLU, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU, nn.Tanh, nn.Sigmoid)
    layers = []
    conv_idx = fc_idx = 0
    for index, (path, module) in enumerate(producer_list):
        consumer_path, consumer_module = producer_list[index + 1] if index + 1 < len(producer_list) else (head_path, head_module)
        if isinstance(module, nn.Conv2d):
            conv_idx += 1
            name, kind, channels = f"conv{conv_idx}", "conv", int(module.out_channels)
        else:
            fc_idx += 1
            name, kind, channels = f"fc{fc_idx}", "fc", int(module.out_features)
        if isinstance(consumer_module, nn.Conv2d):
            if int(consumer_module.in_channels) != channels:
                raise ValueError(f"{path} 输出 {channels} 与 {consumer_path} 输入不匹配。")
            consumer_block = 1
        elif isinstance(consumer_module, nn.Linear):
            if int(consumer_module.in_features) % channels != 0:
                raise ValueError(f"{consumer_path} 输入维度无法按 {channels} 通道分块。")
            consumer_block = int(consumer_module.in_features) // channels
        else:
            raise ValueError(f"不支持的消费模块类型：{type(consumer_module).__name__}")
        # 只考虑叶子模块，避免把 nn.Sequential 容器（如 classifier）误当作探针，
        # 否则容器输出是最终 logits 而非该层通道激活。
        middle = [(p, m) for p, m in named
                  if order[path] < order[p] < order[consumer_path]
                  and len(list(m.children())) == 0]
        act = next((p for p, m in middle if isinstance(m, activations)), path)
        probe = middle[-1][0] if middle else act
        layers.append(LayerSpec(
            name=name, kind=kind, producer=path, consumer=consumer_path,
            channels=channels, consumer_block=consumer_block,
            importance_module=act, probe_module=probe,
            weight_key=f"{path}.weight",
            bias_key=f"{path}.bias" if module.bias is not None else None,
            consumer_weight_key=f"{consumer_path}.weight",
        ))

    state_keys = set(model.state_dict())
    dim0_layers: Dict[str, str] = {}
    dim1_specs: Dict[str, Tuple[str, int]] = {}
    for index, spec in enumerate(layers):
        for key in spec.dim0_keys(state_keys):
            dim0_layers[key] = spec.name
        # 消费层输入对应上一生产层输出（含分类头）
        dim1_specs[spec.consumer_weight_key] = (spec.name, spec.consumer_block)
        # 生产层自身输入对应更上一层的输出
        if index > 0:
            prev = layers[index - 1]
            dim1_specs[spec.weight_key] = (prev.name, prev.consumer_block)
    return ModelTopology(
        model_name=model_name, layers=tuple(layers), head_module=head_path,
        dim0_layers=dim0_layers, dim1_specs=dim1_specs,
    )


_RESNET50_STAGES = (
    # (拓扑层名, layer 前缀, block 数, 下一 stage 前缀, stage 输出通道数)
    ("stage1", "layer1", 3, "layer2", 256),
    ("stage2", "layer2", 4, "layer3", 512),
    ("stage3", "layer3", 6, "layer4", 1024),
    ("stage4", "layer4", 3, None, 2048),
)


def build_resnet50_topology(model: nn.Module, model_name: str = "resnet50") -> ModelTopology:
    """ResNet50 残差 stage 分组拓扑。

    一个 stage 的所有输出通道（bottleneck conv3 + 首块 downsample conv）视为同一组
    剪枝通道，保证残差相加两侧通道索引一致：
      - 生产侧：stage 内全部 conv3.weight、首块 downsample.0.weight 与对应 BN affine；
      - 消费侧：stage 内后续块 conv1、下一 stage 首块 conv1/downsample.0、末级 fc；
      - 评分/探针：stage 末块 bn3 输出（与 stage 残差流同通道数、同索引）。
    """
    modules = dict(model.named_modules())
    states = dict(model.state_dict())
    stem_channels = int(modules["conv1"].out_channels)
    stem_consumers = (("layer1.0.conv1.weight", 1), ("layer1.0.downsample.0.weight", 1))
    for key, _ in stem_consumers:
        if key not in states or int(states[key].shape[1]) != stem_channels:
            raise ValueError(f"ResNet50 stem 消费层 {key} 的输入通道与 {stem_channels} 不符")
    stem = LayerSpec(
        name="stem", kind="conv", producer="conv1", consumer="layer1.0.conv1",
        channels=stem_channels, consumer_block=1,
        importance_module="bn1", probe_module="bn1",
        weight_key="conv1.weight", bias_key=None,
        consumer_weight_key=stem_consumers[0][0],
        extra_consumers=stem_consumers[1:],
    )
    layers: List[LayerSpec] = [stem]
    for name, prefix, nblocks, next_prefix, channels in _RESNET50_STAGES:
        producer_keys = [f"{prefix}.{b}.conv3.weight" for b in range(nblocks)]
        affine_keys = [k for b in range(nblocks)
                       for k in (f"{prefix}.{b}.bn3.weight", f"{prefix}.{b}.bn3.bias")]
        downsample = f"{prefix}.0.downsample"
        if f"{downsample}.0" in modules:
            producer_keys.append(f"{downsample}.0.weight")
            affine_keys.extend([f"{downsample}.1.weight", f"{downsample}.1.bias"])
        consumers: List[Tuple[str, int]] = [
            (f"{prefix}.{b}.conv1.weight", 1) for b in range(1, nblocks)
        ]
        if next_prefix is not None:
            consumers.append((f"{next_prefix}.0.conv1.weight", 1))
            if f"{next_prefix}.0.downsample.0" in modules:
                consumers.append((f"{next_prefix}.0.downsample.0.weight", 1))
        else:
            consumers.append(("fc.weight", 1))
        for key in producer_keys + affine_keys:
            if key not in states:
                raise KeyError(f"ResNet50 拓扑期望 state_dict 中存在 {key}")
            if int(states[key].shape[0]) != channels:
                raise ValueError(f"{key} 的 dim0={tuple(states[key].shape)} 与 stage 通道 {channels} 不符")
        for key, block in consumers:
            if key not in states:
                raise KeyError(f"ResNet50 拓扑期望 state_dict 中存在 {key}")
            if int(states[key].shape[1]) != channels * block:
                raise ValueError(f"{key} 的 dim1={tuple(states[key].shape)} 与 stage 通道 {channels}×{block} 不符")
        layers.append(LayerSpec(
            name=name, kind="conv", producer=f"{prefix}.0.conv3",
            consumer=consumers[0][0][:-len(".weight")],
            channels=channels, consumer_block=consumers[0][1],
            importance_module=f"{prefix}.{nblocks - 1}.bn3",
            probe_module=f"{prefix}.{nblocks - 1}.bn3",
            weight_key=producer_keys[0], bias_key=None,
            consumer_weight_key=consumers[0][0],
            extra_producers=tuple(producer_keys[1:]),
            extra_consumers=tuple(consumers[1:]),
            affine_keys=tuple(affine_keys),
        ))

    dim0_layers: Dict[str, str] = {}
    dim1_specs: Dict[str, Tuple[str, int]] = {}
    for spec in layers:
        for key in spec.dim0_keys(states):
            dim0_layers[key] = spec.name
        for key, block in spec.consumer_entries:
            dim1_specs[key] = (spec.name, block)
    # 注意：bottleneck 内 conv1/conv3 的输入通道数为内部压缩宽度（64/128/256/512），
    # 并非上一 stage 的输出通道，故不写入 dim1_specs，避免错误约束其内部输入维度。
    return ModelTopology(
        model_name=model_name, layers=tuple(layers), head_module="fc",
        dim0_layers=dim0_layers, dim1_specs=dim1_specs,
    )


def build_svhncnn_topology(model: nn.Module, model_name: str = "svhncnn") -> ModelTopology:
    """SVHNCNN 的 3 组卷积通道剪枝拓扑（含 BN 仿射参数分组）。

    每个 Conv2d 与其后的 BatchNorm2d / ReLU 属于同一剪枝组：
      - 生产侧：conv.weight 与对应 BN 的 weight/bias（affine_keys，被剪通道须一并置零）；
      - 消费侧：下一层 conv.weight，末组经 GAP 后由 fc.weight 消费（每通道 1 块）；
      - 评分/探针：各组 ReLU 输出，与输出通道数和索引一一对应。
    """
    modules = dict(model.named_modules())
    state_dict = dict(model.state_dict())
    states = set(state_dict)
    groups = (
        ("features.0", "features.1", "features.2", "features.4"),
        ("features.4", "features.5", "features.6", "features.8"),
        ("features.8", "features.9", "features.10", "fc"),
    )
    layers: List[LayerSpec] = []
    for idx, (producer, bn, relu, consumer) in enumerate(groups, start=1):
        conv, next_mod = modules[producer], modules[consumer]
        channels = int(conv.out_channels)
        affine = tuple(f"{bn}.{suffix}" for suffix in ("weight", "bias"))
        for key in affine:
            if key not in states or int(state_dict[key].shape[0]) != channels:
                raise ValueError(f"SVHNCNN 拓扑期望 {key} 的 dim0 等于 {channels}")
        if isinstance(next_mod, nn.Conv2d):
            if int(next_mod.in_channels) != channels:
                raise ValueError(f"{consumer} 输入通道与 {producer} 输出通道不匹配。")
            consumer_block = 1
        elif isinstance(next_mod, nn.Linear):
            if int(next_mod.in_features) % channels != 0:
                raise ValueError(f"{consumer} 输入维度无法按 {channels} 通道分块。")
            consumer_block = int(next_mod.in_features) // channels
        else:
            raise ValueError(f"不支持的消费模块类型：{type(next_mod).__name__}")
        layers.append(LayerSpec(
            name=f"conv{idx}", kind="conv", producer=producer, consumer=consumer,
            channels=channels, consumer_block=consumer_block,
            importance_module=relu, probe_module=relu,
            weight_key=f"{producer}.weight",
            bias_key=f"{producer}.bias" if conv.bias is not None else None,
            consumer_weight_key=f"{consumer}.weight",
            affine_keys=affine,
        ))
    dim0_layers: Dict[str, str] = {}
    dim1_specs: Dict[str, Tuple[str, int]] = {}
    for index, spec in enumerate(layers):
        for key in spec.dim0_keys(states):
            dim0_layers[key] = spec.name
        dim1_specs[spec.consumer_weight_key] = (spec.name, spec.consumer_block)
        if index > 0:
            prev = layers[index - 1]
            dim1_specs[spec.weight_key] = (prev.name, prev.consumer_block)
    return ModelTopology(
        model_name=model_name, layers=tuple(layers), head_module="fc",
        dim0_layers=dim0_layers, dim1_specs=dim1_specs,
    )


CUSTOM_TOPOLOGY_BUILDERS: Dict[str, Callable[[nn.Module, str], ModelTopology]] = {
    "resnet50": build_resnet50_topology,
    "svhncnn": build_svhncnn_topology,
}


def build_topology(model: nn.Module, model_name: str) -> ModelTopology:
    """按模型名返回拓扑：自定义优先，否则自动推导串行拓扑。"""
    key = str(model_name).strip().lower()
    builder = CUSTOM_TOPOLOGY_BUILDERS.get(key)
    return builder(model, key) if builder else infer_topology(model, key)
