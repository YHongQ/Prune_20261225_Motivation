# 三阶段实验流程说明

本仓库主流程由三个相互独立、顺序依赖的启动入口组成。所有产物按
`results/<dataset>/<model>/{train,prune_<score_method>,barrier_<score_method>}/` 组织：
训练目录在所有评分方法间共享，剪枝与屏障结果按评分方法分目录存放，互不覆盖。

## 配置与扩展

- 公共配置：`configs/base.yaml`；任务配置通过 `inherit: base.yaml` 覆写，如
  `configs/cifar10_alexcifarnet.yaml`。`run.txt` 中 5 个正式任务均为纯串行模型
  （无残差连接），另有 2 个可选/历史配置：

  | 配置文件 | 数据集 | 模型 | 剪枝拓扑 | 类别 / 输入 |
  |---|---|---|---|---|
  | `configs/cifar100_vgg11.yaml` | CIFAR-100 | VGG11 | 串行 10 层（8 conv + 2 fc，末层 classifier.6 为分类头） | 100 / 3×32×32 |
  | `configs/tinyimagenet_vgg16.yaml` | Tiny ImageNet-200 | VGG16 | 串行 15 层（13 conv + 2 fc，末层 classifier.6 为分类头） | 200 / 3×64×64 |
  | `configs/fashionmnist_lenet.yaml` | FashionMNIST | LeNet | 串行 4 层（conv1/conv2/fc1/fc2） | 10 / 1×28×28 |
  | `configs/svhn_alexnet.yaml` | SVHN | AlexNet（AlexCifarNet 32×32 适配） | 串行 4 层（conv1/conv2/fc1/fc2） | 10 / 3×32×32 |
  | `configs/svhn_cnn.yaml` | SVHN | CNN（3 卷积 + BN + GAP，~95K 参数） | 串行 3 组（conv1/conv2/conv3，含 BN 仿射分组） | 10 / 3×32×32 |
  | `configs/svhn_cnn_post.yaml` | SVHN | CNN（后训练扩展：OBC / EagleEye 得分） | 同 svhn_cnn，复用阶段一训练模型 | 10 / 3×32×32 |
  | `configs/tinyimagenet_vgg16_post.yaml` | Tiny ImageNet-200 | VGG16（后训练扩展：OBC / EagleEye 得分） | 同 tinyimagenet_vgg16，复用阶段一训练模型 | 200 / 3×64×64 |
  | `configs/cifar10_alexcifarnet.yaml` | CIFAR-10 | AlexCifarNet | 串行 4 层（conv1/conv2/fc1/fc2） | 10 / 3×32×32 |
  | `configs/cifar100_resnet50.yaml` | CIFAR-100 | ResNet50（可选，残差结构） | 残差 stage 5 组（stem/stage1–4） | 100 / 3×32×32 |

  预处理与模型结构对齐 `Code11/2026-11-25NewProj`：CIFAR-100 归一化 `[0.5]/[0.5]`
  + `RandomCrop(32,padding=4)`；Tiny ImageNet 用 train 训练、val 作测试，仅
  `ColorJitter + RandomHorizontalFlip + RandomRotation(20)` 无 Normalize；
  FashionMNIST 归一化 `(0.2860,)/(0.3530,)`；SVHN 归一化 `(0.4377,0.4438,0.4728)/`
  `(0.1980,0.2010,0.1970)`；ResNet50 在 32×32 上用 `3×3/s1/p1 + maxpool=Identity`
  CIFAR stem 与 Xavier 初始化；VGG11/VGG16 保留 torchvision 默认 kaiming 初始化；
  SVHNCNN 参考 `Code11/2026-12_prune/models.py`，3 个 Conv2d(3/32/64→32/64/128)
  各接 BatchNorm2d + ReLU，末尾 GAP + Linear(128,10)。SVHN 训练集类别不均衡
  （最少类 4659 张、类别 0 为 4948 张），`stratified_split()` 对该数据集自动从
  均匀配额切换为按各类容量比例分层分配，支持 `train_samples: 72000`
  （配 `score_samples: 500` 与 `match_samples: 500` 共 73000 张）；均衡数据集的
  划分结果与旧实现完全一致。
- 关键字段：`training.seeds`（默认 5 个随机种子）、`training.epochs`、
  `pruning.score_methods`（一次启动同时执行多种评分方法，如
  `[taylor, hrank, group_fisher]`；单个方法可写 `pruning.score_method: taylor`，
  可选值 `taylor` / `hrank` / `group_fisher` / `l1` / `l2` / `obc` / `eagleeye`；
  阶段二、三可用 `--score-method taylor,hrank,group_fisher` 覆盖）、
  `pruning.prune_ratios`（必须包含 `0.0`）、`pruning.calib_samples`、
  `barrier.alpha_interior_steps`（默认 15）。
- **多评分方法一次启动**：阶段二与阶段三会自动遍历配置中 `pruning.score_methods`
  的全部方法，每种方法独立写 `prune_<method>/` 与 `barrier_<method>/`；数据集、
  校准张量、模型拓扑与阶段三多进程工作池在方法间复用，只需各执行一次阶段二/三
  启动命令；阶段锁按方法目录分别持有，防止同方法重复启动。
- 扩展新数据集：在 `src/prune_motivation/registry.py` 的 `DATASET_REGISTRY`
  注册 `DatasetSpec`（含 builder）；`build_model()` 会自动按数据集类别数、通道数与
  图像边长填充模型构造参数。
- 扩展新模型：在 `MODEL_REGISTRY` 注册模型工厂；若模型是串行 `Conv2d/Linear`
  堆叠，`infer_topology()` 会自动推导逐层剪枝拓扑与 state_dict 映射；
  非串行结构（如残差连接）需在 `CUSTOM_TOPOLOGY_BUILDERS` 提供自定义 `ModelTopology`，
  并通过 `build_topology()` 派发（`LayerSpec` 支持 `extra_producers` 多生产权重、
  `extra_consumers` 多消费权重与 `affine_keys` BN 仿射参数分组）。

### ResNet50 残差 stage 分组口径

ResNet50 的残差相加要求左右两侧通道索引严格对齐，因此不逐 conv 剪枝，而以每个
stage 的输出通道（256/512/1024/2048，加 stem 64 共 5 组）为剪枝单元：

- 生产侧：stage 内全部 bottleneck `conv3.weight`、首块 `downsample.0.weight`，
  以及对应 `bn3.{weight,bias}`、`downsample.1.{weight,bias}` 仿射参数；
- 消费侧：stage 内后续块 `conv1`、下一 stage 首块 `conv1` 与 `downsample.0`、
  末 stage 的 `fc.weight`；`downsample.0.weight` 同时消费上一 stage 并生产下一 stage，
  可用性掩码同时受两侧通道 keep 约束；
- 重要性评分：Taylor 对该 stage 全部生产权重 `(w * dL/dw)^2` 求和；
  评分/探针钩子挂在 stage 末块 `bn3` 输出（通道数与索引与残差流一致）。

### SVHNCNN 的 BN 仿射分组口径

SVHNCNN 为 3 组 `Conv2d(bias=False) -> BatchNorm2d -> ReLU` 加 GAP 与分类头。
每组作为一个剪枝层（conv1/conv2/conv3）：生产侧包含 conv 权重与对应 BN 的
`weight/bias`（`affine_keys`），消费侧为下一 conv 或 `fc.weight`（每通道 1 块）；
评分/探针钩子挂在各组 ReLU 输出。BN 仿射参数必须随通道一起置零，否则被剪通道
的 BN `beta` 仍会产生非零激活，故通过 `build_svhncnn_topology()` 显式构建拓扑。

### 后训练方法适配（OBC / EagleEye，`post-pruning-methods` 分支）

`src/prune_motivation/post_methods.py` 复用三阶段「按激活相似度多对一合并 + 按得分加权聚合
+ 形状保持/并集插值」契约，仅移植与逐通道得分相关的核心：

- **`obc`**：参考 `PruneSource-Post/OBC-main/OBC-main/trueobs.py`，在 eval 模式、无标签
  无反向条件下用校准集输入激活累加 `H=2/N Σxxᵀ`（double），阻尼 + Cholesky 逆后按输入
  通道块求 OBS 删除误差 `w_block·inv((H⁻¹)_block)·w_blockᵀ`，映射并汇总为各生产层输出
  通道得分。**不执行 Hessian 逆的权重补偿**（避免与得分加权合并重复补偿），也不做
  非结构化/2:4 稀疏；`H⁻¹` 的内存约为 `4·(C_in·kH·kW)²` 字节（如 4608 列约 85MB）。
  当消费层输入维度超过 `pruning.obc_max_hessian_dim`（默认 4096，如 VGG 分类头 25088）时，
  自动退化为对角 Hessian 近似 `w²/diag(H)`，避免 O(D²) 显存与 O(D³) 求逆开销。
- **`eagleeye`**：层内滤波器得分与 EagleEye 的 `L1RankedStructureParameterPruner`
  同口径（复用 `scoring._estimate_weight_norm(..., "l1", ...)`）；可选
  `pruning.layer_ratio_search: true` 启用逐层剪枝率随机搜索（在合并状态上按校准子集
  准确率筛选，`eagleeye_candidates` / `eagleeye_max_rate` 控制候选数与上限），
  `pruning.recalibrate_bn: true` 启用 Adaptive-BN（仅前向重估 BN running stats，
  `adabn_samples` 从训练划分取无增强子集，避免与 held-out 校准集重叠）。
  **不使用 EagleEye 的物理 thinning**，否则会破坏跨种子形状一致的并集插值。
- ToMe 计算的不是逐通道 importance 分数（仅 token 相似度与 `size` 计数），与得分加权
  合并设想不兼容，故未适配。

以上选项默认关闭，不改变原有五种评分方法的任何结果。已为 6 个任务分别提供
`configs/*_post.yaml`（`cifar10_alexcifarnet` / `cifar100_vgg11` /
`cifar100_resnet50` / `fashionmnist_lenet` / `svhn_cnn` / `tinyimagenet_vgg16`），
均继承原任务配置，复用 `results/<dataset>/<model>/train/` 中的 5 个种子模型
（Tiny ImageNet 若尚未训练则先补跑阶段一，`train_if_missing: true` 会自动跳过已有种子）；
`run.txt` 末段给出每种任务的阶段二/三命令，产物自动写入平行目录
`prune_obc` / `prune_eagleeye` 与 `barrier_obc` / `barrier_eagleeye`
（含 `summary.csv/.txt/.xlsx`、`pairs.csv`、`alpha_details.csv`、`mask_overlap.csv`）。

## 五个任务的启动命令（与 `run.txt` 一致）

五个任务均内置 `score_methods: [taylor, hrank, group_fisher]`，每行一条命令串行完成
阶段一训练 → 阶段二三种评分/掩码 → 阶段三三种准确率屏障：

```bash
cd /mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/1225_Assumption/Prune_20261225_Motivation
PY=/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/miniconda3/envs/Py310/bin/python

# 1) CIFAR-100 + VGG11
$PY scripts/stage1_train.py --config configs/cifar100_vgg11.yaml && $PY scripts/stage2_prune.py --config configs/cifar100_vgg11.yaml && $PY scripts/stage3_barrier.py --config configs/cifar100_vgg11.yaml

# 2) Tiny ImageNet-200 + VGG16
$PY scripts/stage1_train.py --config configs/tinyimagenet_vgg16.yaml && $PY scripts/stage2_prune.py --config configs/tinyimagenet_vgg16.yaml && $PY scripts/stage3_barrier.py --config configs/tinyimagenet_vgg16.yaml

# 3) FashionMNIST + LeNet
$PY scripts/stage1_train.py --config configs/fashionmnist_lenet.yaml && $PY scripts/stage2_prune.py --config configs/fashionmnist_lenet.yaml && $PY scripts/stage3_barrier.py --config configs/fashionmnist_lenet.yaml

# 4) SVHN + AlexNet
$PY scripts/stage1_train.py --config configs/svhn_alexnet.yaml && $PY scripts/stage2_prune.py --config configs/svhn_alexnet.yaml && $PY scripts/stage3_barrier.py --config configs/svhn_alexnet.yaml

# 5) SVHN + CNN
$PY scripts/stage1_train.py --config configs/svhn_cnn.yaml && $PY scripts/stage2_prune.py --config configs/svhn_cnn.yaml && $PY scripts/stage3_barrier.py --config configs/svhn_cnn.yaml
```

CIFAR-10 + AlexCifarNet 与可选的 CIFAR-100 + ResNet50 仍可分别按三阶段启动。

如需临时切换评分方法，阶段二、三同时追加相同 `--score-method`（支持逗号分隔多种，
如 `--score-method hrank,group_fisher`），产物自动写入对应 `prune_<method>/` 与
`barrier_<method>/`，不覆盖已有结果；训练模型在 `train/` 中共享。阶段三可另加
`--workers` / `--threads-per-worker` / `--batch-size` / `--device` 覆盖配置。
三个启动脚本已加可执行权限，也可直接用 `nohup scripts/stage1_train.py --config ... > log.log &`
启动；更推荐显式指定解释器 `$PY scripts/stage1_train.py ...` 以避免环境差异。

## 阶段一：独立随机种子训练

```bash
python scripts/stage1_train.py --config configs/cifar10_alexcifarnet.yaml
```

- 只负责训练并保存 `train/seed_<seed>.pt` 与训练日志 `train/_logs/`、
  总状态 `train/run_status.json`、`train/run.log`。
- 逐 epoch 原子写入 `_latest/seed_<seed>_latest.pt`，支持断点恢复；
  每个种子的测试准确率写入 `train/train_summary.csv/.json`。
- 默认要求 CUDA；仅冒烟测试可加 `--allow-cpu --device cpu`。

## 阶段二：逐种子独立评分、掩码与状态生成

```bash
python scripts/stage2_prune.py --config configs/cifar10_alexcifarnet.yaml
```

- 强制检查阶段一所有 `train/seed_<seed>.pt` 已存在，否则直接报错提示先跑阶段一。
- **不同随机种子各自独立评分与掩码**：按 `score_method`（默认 taylor）在 held-out
  校准集上逐层计算通道重要性，按 `round(C * (1 - r))` 保留高分通道；每层统一剪枝率。
- 提取同层校准激活向量，计算通道余弦相似度，用于把低分通道合并到自身模型同层
  最相似保留通道（生产层按重要性分数加权平均，消费层贡献累加到接收通道）。
- 评分口径：`hrank` 对卷积层用特征图矩阵秩均值，对全连接层因单样本激活秩恒为 1
  而回退为 `group_fisher` 激活梯度评分，保证四层均有独立分数。
- 产物（与 `train/` 平行）：
  - `prune_<method>/scores/seed_<seed>.pt/.json`：各层评分与各剪枝率独立 keep 掩码；
  - `prune_<method>/vectors/seed_<seed>.pt`：通道探针向量；
  - `prune_<method>/states/seed_<seed>/rXXX_{baseline,discard,merge}.pt`：保持原张量形状的状态；
  - `prune_<method>/mask_overlap.csv`：逐对掩码 both/only_a/only_b/xor/none 统计；
  - `prune_<method>/topology.json`、`prune_<method>/prune_summary.json`、`prune_<method>/run_status.json`、`prune_<method>/run.log`。

## 阶段三：跨全部模型对的准确率屏障测量

```bash
python scripts/stage3_barrier.py --config configs/cifar10_alexcifarnet.yaml
```

- 强制检查阶段二状态文件完整性；插值网格为 `[0, 15 个严格内部点, 1]` 共 17 点。
- 多进程工作端使用 `spawn` 启动方式（CUDA 不能在 `fork` 出的子进程中重新初始化），
  每个工作进程独立加载测试张量与模型并在 `run.log` 打印实际设备信息。
- 对每个剪枝率 `r` 与三种条件：
  - `baseline`：`r = 0` 未剪枝基线；
  - `discard`：按该种子独立掩码直接置零低分通道；
  - `merge`：先验合并到同层最相似保留分支，再做跨模型并集聚合。
  其中 `r = 0` 时三者等价，统一复用 `r000_baseline`。
- 异质掩码并集规则（通道槽位级）：
  - A、B 都保留：`alpha * A + (1 - alpha) * B`；
  - 仅 A 或仅 B 保留：直接取有该分支的模型参数；
  - **A、B 都没有该分支：相关参数全补 0**（含生产层输出/偏置与消费层输入块）。
- 端点准确率、最低内部插值准确率及其 α、最大屏障及其 α 均按全部两两模型对计算
  均值与样本标准差（`ddof=1`）：
  `barrier(alpha) = clip(1 - acc(alpha) / (alpha * acc_A + (1 - alpha) * acc_B), 0, 1)`。
- 产物 `barrier_<score_method>/`：
  `summary.xlsx`（口径说明/汇总表/逐对明细/逐α明细/空缺重合统计，含 Excel 公式）、
  `summary.csv`、`summary.txt`、`pairs.csv`、`alpha_details.csv`、
  `mask_overlap.csv`、`details.json`、`run_status.json`、`run.log`。

## 状态监控

每个入口启动时都会创建 `RunMonitor`，持续更新对应阶段的 `run_status.json`
（进度、ETA、完成/失败状态、错误类型与信息）并追加 `run.log` 到终端与文件，
便于后台运行时观察状态变化。

**重复启动保护**：每个阶段在对应目录下持有 `flock` 单实例锁
（`train/.stage1_train.lock`、`prune_<method>/.stage2_prune.lock`、`barrier_<method>/.stage3_barrier.lock`），
同一任务重复启动时立即报错并指出持锁 PID，不会并发写同一目录；若需排队执行可加
`--wait-lock`（可配 `--lock-timeout`）。所有状态/CSV/权重文件均使用带 PID 与随机串的
唯一临时文件原子替换，避免不同写入者互相覆盖 `.tmp`。

## 历史代码

重构前的脚本与模块完整保留在 `legacy/`，仅用于论文撰写与数字核对；
主实验以本流程为准。旧实验输出保留在 `outputs/` 未改动。
