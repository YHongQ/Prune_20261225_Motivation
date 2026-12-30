# Prune_20261225_Motivation

**基于 CIFAR-10 与 AlexCifarNet 的剪枝重要性一致性、通道冗余及合并实验。**

本仓库实现两项可以分别启动、分别配置的观察实验：

1. **实验一：独立模型的剪枝评分排序可视化与掩码/模型留存（Score-Ranked Channel Visualization）**  
   独立初始化并训练多个 AlexCifarNet，按类别抽取并保存原始可视化样本；训练完成后只计算每层的剪枝重要性评分、**不做任何剪枝**，每个模型针对每种评分算法各输出一张按评分排序、标注「原通道编号 + 得分」的通道特征图，并保存每个（种子，算法）的剪枝掩码与最终模型。相似度由 `scripts/compute_similarity.py` 单独计算。
2. **实验二：直接剪枝与冗余分支合并对比（Redundancy-Aware Structured Pruning）**  
   在同一个训练完成的模型内，选择重要性较低的通道/神经元，比较直接删除、重要性加权参数合并、激活重构合并以及随机合并对模型准确率和特征表示的影响。

这是一个独立、精简的研究实验仓库。模型结构和 CIFAR-10 预处理参考原项目 [Permutation-DFL](https://github.com/YHongQ/Permutation-DFL)，没有复制原项目中的联邦学习模拟器、通信机制和无关实验代码。

---

## 1. 环境准备

建议使用 Python 3.10 或 3.11，以及 PyTorch 2.x。正式训练建议使用具有 CUDA 支持的 GPU。

```bash
git clone https://github.com/YHongQ/Prune_20261225_Motivation.git
cd Prune_20261225_Motivation

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows 环境激活虚拟环境的命令：

```powershell
.venv\\Scripts\\activate
```

当前服务器配置默认 data.download: false，会直接读取 YAML 中指定的本地 CIFAR-10 数据目录，不会重复下载。请确保 data.root/cifar-10-batches-py/ 下已有 CIFAR-10 解压文件。数据集、模型权重、实验结果均不会提交到 Git。

## 2. 模型和数据集

### 2.1 AlexCifarNet 结构

模型沿用原项目中的 CIFAR-10 AlexNet 变体：

| 模块 | 结构 | 输出分支数 |
|---|---|---:|
| Conv1 | Conv2d(3, 64, 5) + ReLU | 64 个卷积通道 |
| Conv2 | Conv2d(64, 64, 5) + ReLU | 64 个卷积通道 |
| FC1 | Linear(4096, 384) + ReLU | 384 个神经元 |
| FC2 | Linear(384, 192) + ReLU | 192 个神经元 |
| FC3 | Linear(192, 10) | 10 个分类输出 |

卷积层之间保留原模型中的 MaxPool 与 Local Response Normalization（LRN）。输入为 3×32×32 的 CIFAR-10 图片。

### 2.2 CIFAR-10 数据拆分

默认将 CIFAR-10 官方训练集按类别均衡拆分为三个互不重叠的子集：

| 子集 | 默认图片数 | 用途 |
|---|---:|---|
| 模型训练集 | 45,000 | 训练多个独立模型 |
| 评分校准集 | 500 | 估计剪枝重要性 |
| 匹配/重构集 | 500 | 跨模型激活匹配、单模型激活重构 |
| 官方测试集 | 10,000 | 最终准确率及损失评估 |

三部分训练集子集由 `data.split_seed` 控制，且按类别分层抽样。评分集与匹配集互相独立，以减少评分和相似性匹配之间的数据选择泄漏。官方测试集只用于最终评估。

训练预处理与原项目保持一致：随机水平翻转、随机裁剪（padding=4）、ToTensor 和 CIFAR-10 通道均值/标准差归一化。验证与测试使用确定性预处理，不进行随机增强。

注意：`train_samples + score_samples + match_samples` 不能超过 CIFAR-10 官方训练集的 50,000 张图片；建议每个类别的分配数量保持均衡。

---

## 3. 实验一：独立模型的剪枝评分排序可视化与掩码/模型留存

### 3.1 启动命令

```bash
python scripts/run_experiment1.py --config configs/experiment1.yaml
```

默认使用随机种子 11、22、33、44 独立初始化并训练 AlexCifarNet，网络结构、训练数据拆分和训练超参数保持一致；检查点保存在 `outputs/checkpoints/`，不存在时若 `training.train_if_missing=true` 会自动训练，`training.force_retrain=true` 则覆盖重训。

训练完成后**不剪枝、也不计算相似度**：对每层计算剪枝重要性评分，按评分从高到低独立排序全部通道；**每个样本单独前向一次**，为每个（样本，模型，评分算法）输出一张排序通道特征图，并保存剪枝掩码与最终模型。

### 3.2 评分算法

配置文件中 `scoring.available_methods` 列出可选算法，`scoring.methods` 指定本次执行算法（默认三种都执行，因此每个独立训练模型输出三张图）：

| 算法 | 主要依据 | 本项目中的评分解释 | 适用层 |
|---|---|---|---|
| Taylor Importance | 权重一阶泰勒项 `(W · ∂L/∂W)²` | 对齐 `Taylor_pruning-master/pruning_engine.py` method 0：逐权重元素平方后按输出滤波器求和，取校准样本均值 | Conv、FC |
| HRank | 卷积 ReLU 特征图的矩阵秩 | 对齐 `HRank-master/rank_generation.py`：逐通道 `matrix_rank` 的样本均值 | Conv |
| Group Fisher | 通道门控上的经验 Fisher 信息 | 对齐 `FisherPruning-main/.../fisher_pruning.py`：`F_c = Σ_b (Σ_spatial a_c · ∂L/∂a_c)²`，沿校准样本求和 | Conv、FC |
| L1 Norm | 输出滤波器/神经元权重向量的 L1 范数 | 权重绝对值之和越大，评分越高；无需校准数据 | Conv、FC |
| L2 Norm | 输出滤波器/神经元权重向量的 L2 范数 | 权重欧氏范数越大，评分越高；无需校准数据 | Conv、FC |

HRank 的空间矩阵秩定义面向卷积特征图，因此不扩展到全连接层（该算法的图中只包含卷积层）。
Group Fisher 原源码在 Conv2d **输入通道**上估计 Fisher 并用 `fisher/delta`（FLOPs/激活代价）跨层选通道；本实现将同一经验 Fisher 估计量作用于逐层输出通道门控，以保持与通道排序和特征图编号一致（单层内 `delta` 为常数，不影响层内排序）。
L1 / L2 仅使用生产层权重（不含偏置），可直接在已训练好的模型上增量计算。

### 3.3 按类别选样与原始样本保存

`visualization.classes` 指定类别（默认 `[0, 1, 2, 3]`），`visualization.samples_per_class` 指定每类样本数；程序从 held-out 的 `match` 划分中按 `class_sample_seed` 确定性抽取，避免与训练/评分校准样本重叠。抽取出的**原始 CIFAR-10 图片**保存为 `visualization/samples/class{类别}_idx{编号}.png`，精确输入张量及类别/全局编号保存于 `samples.pt` 与 `samples.json`。如需手动指定样本，可用 `visualization.sample_indices` 覆盖按类别选样。

### 3.4 排序通道特征图、掩码与最终模型

对每个模型、每种评分算法、每层，按剪枝评分从高到低独立排序全部通道（同分按原通道编号升序）：

1. `visualization/sorted_channels_per_sample/sample{位置}_class{类别}_idx{全局编号}_seed{seed}_{method}.png`：**每个样本单独前向一次**、单独出图，不使用多样本平均或混合特征；一张图涵盖所有层，每个格子是该通道在该样本上的特征图（卷积层为该样本 `[C, H, W]` 特征图，FC 层为该样本神经元激活值），统一层内色彩范围，并标注 `r{排名} #{原通道编号}` 与 `score={剪枝评分}`。预设 N 个样本、S 个种子、M 种算法时共生成 `N × S × M` 张图。
   若已有历史输出（模型、掩码与样本缓存）需要按此方式重绘，无需重跑实验一：
```bash
python scripts/redraw_channel_atlases.py --output-dir output1 --device cuda:1
# 只画部分样本/种子：--sample-count 3 --seeds 11
# 每个样本合并为一张图：--layout per_sample
```
2. `masks/seed_{seed}_{method}.npz`：每层保存 `*_order`（排名到原通道编号）、`*_ranks`、`*_scores`、`*_sorted_scores`、`*_keep_mask`（按 `pruning.keep_ratio` 得到的布尔保留掩码）。
3. `models/seed_{seed}_{method}.pt`：保存该（种子，算法）对应的最终训练模型权重与模型/训练配置。
4. `score_rankings.csv`：完整排名、原通道编号、得分与是否保留。

#### 3.4.1 按三份原始源码对齐的精简评分与出图

`scripts/run_source_aligned_scoring.py` 直接读取 `checkpoints/` 中已训练好的模型，使用训练集前 640 张增强样本（与 HRank `--limit 5 × 128` 一致）按上述源码公式重算 Taylor / HRank / Group Fisher 评分、掩码、排名与新旧排序对比报告（`corrected_scoring_report.txt`、`fc_masks/*_fc_masks.txt`）；可视化仅取每类别第一个样本，只对 conv1 / conv2 绘制 1:1 正方形的单样本通道特征图；fc1 / fc2 不出现在图中，其剪枝掩码只保存于 `masks/` 与 `fc_masks/`：

```bash
python scripts/run_source_aligned_scoring.py --output-dir outputs --device cuda:1
# 只调整掩码保留比例（不改动模型权重）：--keep-ratio 0.5
# 仅用已保存掩码重绘：--visualization-only
```

输出目录为 `visualization/corrected_channels_per_sample/`；旧评分与掩码备份于 `scores_legacy/`、`masks_legacy/`。

#### 3.4.2 线性模型连通性：准确率屏障对比

参考 `2026-12_prune/barrier.py`，用 CIFAR-10 全部 10000 张测试集评估 4 个独立模型两两组合（6 对）的权重插值屏障：`barrier = max_α clip(1 - acc(α)/(α·acc_A + (1-α)·acc_B), 0, 1)`（15 个 α 点）。排序前直接插值；排序后按各算法每层的评分降序同步重排生成层输出与消费层输入，再插值，端点准确率保持不变。

```bash
python scripts/run_barrier_comparison.py --output-dir outputs --device cuda:1
```

结果保存在 `outputs/experiment1/barrier_comparison/`：`barrier_summary.txt/.csv`（均值、标准差、标准误差、逐对明细）、`barrier_pairs.csv`、`barrier_details.json`（逐 α 准确率与屏障）、`cifar10_test_cache.pt`。

#### 3.4.3 激活绝对值排序的全测试集插值屏障（多组测量）

`scripts/run_activation_sorted_test_barrier.py` 以每类别第一个样本（共 10 组）作为排序依据：两模型对同一组样本前向，按各层 ReLU 激活逐通道绝对值均值 `|a_c|` 降序排序并同步重排权重；随后在 **CIFAR-10 全部 10000 张测试集**上评估 6 组模型配对 × 15 个 α 的插值准确率与屏障。10 组 × 6 对共 60 次测量给出平均屏障、标准差与标准误差，与排序前直接插值对比：

```bash
python scripts/run_activation_sorted_test_barrier.py --output-dir outputs --device cuda:1
```

结果写入 `outputs/experiment1/activation_sorted_test_barrier/`。若需单样本（0/1 正确率与 logit 余量）视角，可另运行 `scripts/run_single_sample_activation_barrier.py`。

### 3.5 单独计算排序前/排序后余弦相似度

```bash
python scripts/compute_similarity.py --method taylor --seed-a 11 --seed-b 22
```

只需指定剪枝评分算法（`taylor` / `hrank` / `group_fisher` / `l1` / `l2`）与两个独立训练种子，脚本会加载已保存的两个最终模型、剪枝掩码和原始样本，按余弦相似度计算：

- **排序前**：原始通道编号对齐的对角线 `S[i, i]` 均值。
- **排序后**：两模型各自按评分降序第 k 名对齐的 `S[orderA[k], orderB[k]]` 均值。

结果输出到 `outputs/experiment1/similarity_{method}_{seedA}_vs_{seedB}.txt`（同时生成同名 CSV/JSON），含逐层与总体两个指标值及差值。可选 `--device cpu`、`--layers`、`--keep-ratio`。

### 3.6 对已训练模型增量执行 L1 / L2 范数评分与出图

无需重新训练，直接读取 `checkpoints/alexcifarnet_seed_*.pt`，对全部已发现种子计算 L1/L2 范数评分、保存 `scores/`、`masks/`、`models/` 并追加 `score_rankings.csv`，最后执行与实验一相同的逐样本可视化：

```bash
python scripts/run_norm_scoring.py --output-dir outputs --methods l1 l2 --device cuda:1
```

只重绘已有 L1/L2 产物时可单独运行 `scripts/redraw_channel_atlases.py --output-dir outputs --methods l1 l2`。

### 3.7 默认配置与输出

```yaml
dataset:
  name: cifar10
  train_samples: 45000
  score_samples: 500          # 评分校准样本数
model:
  name: alexcifarnet
training:
  seeds: [11, 22, 33, 44]
scoring:
  available_methods: [taylor, hrank, group_fisher, l1, l2]
  methods: [taylor, hrank, group_fisher, l1, l2]
  score_samples: 500
pruning:
  keep_ratio: 1.0             # 1.0=不剪枝，仅留存掩码与排名
visualization:
  classes: [0, 1, 2, 3]
  samples_per_class: 1
  class_sample_seed: 20261225
```

结果保存在 `outputs/experiment1/`：

- `visualization/sorted_channels_per_sample/*.png`：每个样本、每个模型、每种算法一张排序通道特征图。
- `visualization/samples/`：原始样本 PNG、`samples.json`、`samples.pt`。
- `masks/seed_{seed}_{method}.npz`：剪枝掩码、排序、得分。
- `models/seed_{seed}_{method}.pt`：最终模型权重与配置。
- `scores/seed_{seed}_{method}.npz`、`score_rankings.csv`：评分与排名明细。
- `similarity_{method}_{seedA}_vs_{seedB}.txt`：由独立脚本计算生成的相似度对比。
- `baseline_metrics.csv`、`baseline_seed_*.json`、`run_config.json`、`run_status.json`、`run.log`：基线与运行状态。

---

## 4. 实验二：直接剪枝与相似分支合并对比

### 4.1 启动命令

```bash
python scripts/run_experiment2.py --config configs/experiment2.yaml
```

实验二不依赖先执行实验一。若指定的模型检查点不存在，且 `experiment2.train_if_missing=true`，会自动训练相应 seed 的 AlexCifarNet。

默认使用 seed 11，分析 Conv2、FC1、FC2。为了隔离卷积阶段 LRN 的跨通道影响，默认暂不包含 Conv1；可以通过配置将其加入单独的消融实验。

### 4.2 对照方法

实验二在同一个已训练模型内，按重要性从低到高选择待删除分支，保证各对照方法删除相同数量的通道/神经元。

| 策略名 | 方法 | 研究目的 |
|---|---|---|
| `direct_prune` | 直接删除低评分分支 | 作为基准，测量剪枝本身造成的性能损失 |
| `parameter_weighted` | 根据激活相似度寻找保留分支，再按重要性评分加权平均生产层参数，并转移后续层权重 | 验证提出的评分加权参数合并思路 |
| `activation_reconstruction` | 使用相似的保留分支，通过 Ridge 回归重构待删除分支激活，再将其后续权重贡献转移到保留分支 | 验证低评分分支的信息是否能由其他分支近似表示 |
| `random_merge` | 随机选择保留分支作为重构基底 | 排除“只要合并就有效”的解释，验证相似性选择的价值 |

### 4.3 激活重构合并

假设待删除分支为 (j)，用于重构的保留分支集合为 (R)，先求解：

```
h_j ≈ sum_r alpha[j,r] * h_r
```

通过带 Ridge 正则项的最小二乘估计系数：

```
alpha* = argmin ||h_j - sum_r alpha[j,r] h_r||^2
         + lambda * ||alpha||^2
```

再将待删除分支对下一层的权重贡献转移到保留分支：

```
W_consumer[:, r] += alpha[j,r] * W_consumer[:, j]
```

最后物理删除待删除分支对应的生产层输出维度，以及下一层相应输入维度。

这一过程属于局部线性近似，不能保证经过 ReLU、LRN 等非线性操作后的网络函数严格等价。重构 R² 用来衡量待删除激活在校准样本上的可重构程度。

### 4.4 评分加权参数合并

`parameter_weighted` 选择与待删除分支激活最相似的保留分支，将生产层对应滤波器/神经元参数按重要性评分进行加权平均，并将待删除分支的下游权重贡献累计到接收分支。

这是一项用于直接检验原始想法的启发式基线，不是严格保持网络函数不变的代数变换。参数平均和激活重构是两个不同机制，结果应分别分析。

### 4.5 默认剪枝参数

```yaml
experiment2:
  model_seeds: [11]
  scoring_methods: [taylor, hrank, group_fisher]
  target_layers: [conv2, fc1, fc2]
  prune_ratios: [0.10, 0.20, 0.30, 0.40]
  strategies:
    - direct_prune
    - parameter_weighted
    - activation_reconstruction
    - random_merge
  score_samples: 500
  merge_samples: 500
  merge_top_k: 3
  ridge: 0.001
  finetune_epochs: 0
  finetune_lr: 0.001
  visualize: true
  max_visualizations: 8
  save_pruned_models: false
```

`prune_ratios` 表示需要物理删除的输出通道/神经元比例。比如某层有 64 个通道，剪枝率为 25%，则删除 16 个，保留 48 个。

### 4.6 评估指标

| 指标 | 含义 |
|---|---|
| Accuracy | 剪枝或合并后的测试集准确率 |
| Pre-finetune accuracy | 微调前的准确率，反映剪枝/合并操作本身的影响 |
| Loss | 测试集交叉熵损失 |
| Per-class accuracy | CIFAR-10 每个类别的分类准确率 |
| Parameters | 剪枝后模型参数量 |
| MACs | 当前 AlexCifarNet 结构的近似乘加运算量 |
| Parameter/MAC reduction | 相对原始模型的参数量/MACs 减少比例 |
| Reconstruction R² | 待删除分支激活由保留分支重构的拟合程度 |

`finetune_epochs=0` 表示不进行微调；设置为正数时，会以配置的微调轮数和学习率继续训练。对比不同合并方法时，应保持微调设置相同，并同时报告微调前和微调后结果。

### 4.7 特征图可视化

对卷积层的激活重构合并，会尝试保存以下对照：

1. 待删除通道的原始特征图。
2. 与之匹配的保留通道在合并前的特征图。
3. 合并后对应保留通道的特征图。

特征图图像保存在 `outputs/experiment2/visualizations/`。重构系数、待删除通道、目标保留通道和拟合结果保存在 `metadata/`。

注意：这里展示的是目标保留通道的前后变化，并不意味着模型中新建了一个实际的“重构通道”。FC 层没有二维空间特征图，因此其分析主要依靠神经元激活向量和重构指标。

---

## 5. 配置文件说明

实验一和实验二有各自的独立配置文件：

- `configs/experiment1.yaml`
- `configs/experiment2.yaml`

可以复制配置文件并修改参数，创建不同实验组，不需要修改 Python 代码。

### 5.1 通用配置

| 配置字段 | 作用 |
|---|---|
| `device` | GPU 设备，只支持 CUDA，例如 `cuda:1` 或 `cuda:0`；不可用时会直接报错，不会回退 CPU |
| `output_dir` | 实验结果根目录 |
| `dataset.name` | 数据集名称（`cifar10`） |
| `dataset.root` | CIFAR-10 数据集缓存目录 |
| `dataset.download` | 数据不存在时是否允许下载 |
| `dataset.split_seed` | 训练集、评分集和匹配集拆分随机种子 |
| `dataset.train_samples` | 模型训练样本数 |
| `dataset.score_samples` | 评分校准池样本总数 |
| `dataset.match_samples` | 匹配/重构池样本总数 |
| `dataset.batch_size` | 模型训练 batch size |
| `data.*` | 实验二沿用旧键名 `data`，含义同上 |
| `model.name` / `model.num_classes` | 模型结构名称与类别数 |
| `training.epochs` | 模型训练轮数 |
| `training.lr` | SGD 初始学习率 |
| `training.momentum` | SGD momentum |
| `training.weight_decay` | 权重衰减 |
| `training.seeds` | 实验一独立模型随机种子列表 |

### 5.2 实验一配置

| 配置字段 | 作用 |
|---|---|
| `scoring.available_methods` | 可选的剪枝评分算法列表（文档与校验） |
| `scoring.methods` | 本次实验启用的评分算法 |
| `scoring.score_samples` | 用于估计剪枝评分的校准样本数 |
| `scoring.score_batch_size` | 评分数据 batch size |
| `visualization.classes` | 可视化样本按哪些类别抽取（CIFAR-10 类别编号） |
| `visualization.samples_per_class` | 每个类别抽取的样本数 |
| `visualization.class_sample_seed` | 按类别选样的随机种子 |
| `visualization.sample_indices` | 可选：手动指定全局样本编号，覆盖按类别选样 |
| `visualization.layers` | 参与评分排序与出图的网络层 |
| `visualization.spatial_pool` | 卷积通道特征图池化后的空间尺寸 |
| `visualization.channels_per_row` | 通道特征图每行格子数 |
| `pruning.keep_ratio` | 保存掩码时保留的通道比例（`1.0` 表示不剪枝） |
| `training.train_if_missing` | 检查点缺失时是否自动训练 |
| `training.force_retrain` | 是否强制覆盖已有检查点重新训练 |

### 5.3 实验二配置

| 配置字段 | 作用 |
|---|---|
| `experiment2.model_seeds` | 要进行剪枝的模型种子 |
| `experiment2.resume_results` | 是否读取已有结果 CSV 并跳过已完成的剪枝组合 |
| `experiment2.scoring_methods` | 剪枝评分算法 |
| `experiment2.target_layers` | 要进行结构化剪枝的层 |
| `experiment2.prune_ratios` | 剪枝比例列表 |
| `experiment2.strategies` | 要对比的剪枝/合并策略 |
| `experiment2.score_samples` | 重要性评分使用的样本数 |
| `experiment2.merge_samples` | 激活重构使用的样本数 |
| `experiment2.merge_top_k` | 每个待删除分支使用多少个保留分支作为重构基底 |
| `experiment2.ridge` | Ridge 正则化系数 |
| `experiment2.finetune_epochs` | 剪枝后微调轮数，0 表示不微调 |
| `experiment2.finetune_lr` | 剪枝后微调学习率 |
| `experiment2.visualize` | 是否生成特征图可视化 |
| `experiment2.max_visualizations` | 最多生成多少张合并可视化 |
| `experiment2.save_pruned_models` | 是否保存每个剪枝后的模型检查点 |
| `experiment2.force_retrain` | 是否强制重新训练指定 seed 的模型 |

---

## 6. 快速运行与正式运行建议

### 6.1 先运行快速配置

快速配置用于检查模型、评分、通道维度修改和结果文件流程。它们读取 data.root 指向的本地 CIFAR-10，不会下载数据；仍强制使用 CUDA，只训练较少样本和较少轮数，**不能用于正式实验结论**。

```bash
python scripts/run_experiment1.py --config configs/quick_experiment1.yaml
python scripts/run_experiment2.py --config configs/quick_experiment2.yaml
```

### 6.2 正式运行

确认快速实验通过后，再运行默认配置：

```bash
python scripts/run_experiment1.py --config configs/experiment1.yaml
python scripts/run_experiment2.py --config configs/experiment2.yaml
```

实验一默认训练 4 个独立模型，每个模型执行 3 种评分算法并各出一张排序通道特征图，保存掩码与最终模型；相似度在需要时用 `scripts/compute_similarity.py` 指定算法与两个种子单独计算。实验二默认使用一个模型 seed，扫描多个评分算法、层、剪枝比例和合并方法。正式实验会产生较多计算开销，建议先在副本 YAML 中减少参数组合试跑，再运行完整配置。



### 6.4 GPU 选择、运行状态与断点续训

正式配置默认使用 cuda:1，如需改用第一张卡，只需将 YAML 顶层的 device 改成：

~~~yaml
device: cuda:0
~~~

也可以在预训练脚本中指定：

~~~bash
python scripts/train_models.py --config configs/experiment1.yaml --device cuda:0
~~~

实验一、实验二也支持命令行切换 GPU，不必修改 YAML：

~~~bash
python scripts/run_experiment1.py --config configs/experiment1.yaml --device cuda:0
python scripts/run_experiment2.py --config configs/experiment2.yaml --device cuda:0
~~~

程序启动时会输出 GPU 型号、显存容量、数据拆分和设备信息。训练期间会定期打印当前 seed、epoch/batch、loss、accuracy、学习率、吞吐速度、显存占用和预计剩余时间。

**训练检查点每个 epoch 原子写入一次**，包括模型参数、优化器、学习率调度器、训练历史和随机数状态。正常完成后会保存最终模型；中断后再次运行相同命令，若最终模型尚未生成而 latest 检查点存在，则会自动从最近一个完整 epoch 恢复。正在执行但尚未完成的 epoch 会重新执行。

检查点与审查文件位于 outputs/checkpoints/：

~~~text
outputs/checkpoints/
├── alexcifarnet_seed_11.pt                 # 完整训练模型
├── alexcifarnet_seed_11_latest.pt          # 最近一次 epoch 检查点（含优化器状态）
├── training_seed_11_status.json           # 当前状态、epoch、指标、GPU 信息
└── training_seed_11.log                   # 逐步训练日志
~~~

实验级状态与日志分别写入：

~~~text
outputs/experiment1/run_status.json
outputs/experiment1/run.log
outputs/experiment2/run_status.json
outputs/experiment2/run.log
~~~

训练期间可在另一个终端查看实时日志、状态和 GPU：

~~~bash
tail -f outputs/checkpoints/training_seed_11.log
cat outputs/checkpoints/training_seed_11_status.json
tail -f outputs/experiment1/run.log
nvidia-smi
~~~

实验二的 pruning_results.csv 会在每个试验完成后立即刷新；重启时会读取已有结果并跳过已经完成的 seed/评分方法/层/剪枝率/策略组合。实验一会缓存已经完成的重要性评分和匹配激活，避免重复计算。

run_status.json 中的 status 可能为 running、completed、failed 或 interrupted。训练状态为 interrupted 时，优先查看对应的 training_seed_<seed>_status.json 和最新检查点；若状态为 failed，查看 error_message 与训练日志定位异常。若修改了训练超参数或数据拆分设置而检查点配置不一致，程序会拒绝错误恢复；确认需要替换旧模型时，可在首次启动时将对应实验的 force_retrain 设为 true。若实验尚未全部结束就中断，准备续跑前应先将 force_retrain 改回 false：这样已完成 seed 会复用最终模型，正在训练的 seed 会从 latest 检查点恢复，实验二也会继续读取已完成的结果行。不要在续跑时继续保持 force_retrain=true，否则已完成 seed 会再次被强制重训。全部 seed 成功训练后也应将其设为 false；以后确实需要整体重训时，再次将它设为 true。

### 6.3 单独预训练模型

也可以先显式训练模型并保存检查点：

```bash
python scripts/train_models.py --config configs/experiment1.yaml
python scripts/train_models.py --config configs/experiment1.yaml --seeds 11,22,33
```

默认检查点位置：

```
outputs/checkpoints/alexcifarnet_seed_<seed>.pt
```

实验脚本会自动复用已有检查点，除非配置了 `force_retrain: true`。

---

## 7. 结果目录与文件解释

### 7.1 实验一

```
outputs/
├── checkpoints/
└── experiment1/
    ├── baseline_seed_*.json
    ├── baseline_metrics.csv
    ├── score_rankings.csv
    ├── similarity_<method>_<seedA>_vs_<seedB>.txt   # 独立相似度脚本生成
    ├── run_config.json
    ├── run_status.json
    ├── run.log
    ├── scores/                # seed_<seed>_<method>.npz
    ├── masks/                 # seed_<seed>_<method>.npz（排序、得分、保留掩码）
    ├── models/                # seed_<seed>_<method>.pt（最终模型权重）
    └── visualization/
        ├── sorted_channels/   # seed_<seed>_<method>.png（每模型每算法一张）
        └── samples/           # 原始样本 PNG、samples.json、samples.pt
```

建议分析顺序：

1. 先看 `baseline_metrics.csv`，确认独立训练的模型都完成了训练，基线准确率没有明显异常。
2. 查看 `visualization/samples/`，确认按类别抽取的原始样本图片与编号。
3. 查看 `visualization/sorted_channels_per_sample/`，逐样本比较同一模型在不同剪枝评分算法下按评分排序的通道特征图、编号与得分；历史输出可用 `scripts/redraw_channel_atlases.py` 直接重绘。
4. 需要量化排序前后特征相似度时，运行 `python scripts/compute_similarity.py --method <算法> --seed-a <种子> --seed-b <种子>`。

### 7.2 实验二

```
outputs/
└── experiment2/
    ├── baseline_seed_*.json
    ├── pruning_results.csv       # 每完成一组剪枝试验即刷新
    ├── run_status.json
    ├── run.log
    ├── run_config.json
    ├── metadata/
    ├── plots/
    ├── visualizations/
    └── pruned_models/       # save_pruned_models=true 时生成
```

建议重点比较相同 seed、评分方法、目标层和剪枝率下的四种策略，尤其是：

- `pre_finetune_accuracy`：观察合并或删除本身的影响。
- `accuracy`：观察经过可选微调后的最终性能。
- `parameter_reduction` 与 `mac_reduction`：确认压缩程度是否一致。
- `mean_reconstruction_r2`：分析被删除分支是否能够由保留分支近似重构。
- `per_class_accuracy`：检查是否对特定类别造成明显损害。

---

## 8. 实现边界与实验注意事项

1. **HRank 只用于卷积层。** HRank 的矩阵秩定义针对二维空间特征图，不直接用于 FC 神经元向量。
2. **Group Fisher 是当前网络的通道门控特化实现。** 对当前串行 AlexCifarNet，每个输出滤波器/神经元作为一个门控组；不应将它描述成完整复现原论文在复杂计算图上的所有分组机制。
3. **排序前后相似度由独立脚本计算。** 实验一本身只输出排序通道特征图、剪枝掩码和最终模型；`scripts/compute_similarity.py` 用余弦相似度给出排序前/排序后两个指标，避免把模型对比较耦合进训练与可视化流程。
4. **LRN 会跨通道耦合。** AlexCifarNet 的卷积输出后存在 Local Response Normalization。物理删除通道会改变保留通道的归一化上下文，因此卷积层剪枝精度变化不仅来自权重转移。默认先分析 Conv2、FC1、FC2，Conv1 作为独立消融。
5. **激活重构属于局部线性近似。** 重构系数在独立的匹配/重构样本上估计，再转移后续层权重。经过激活函数和 LRN 等非线性操作后，不保证网络输出严格不变。
6. **参数加权平均是启发式基线。** 它用于验证按评分加权合并参数的想法，并非保持函数等价的严格合并规则。
7. **MACs 是固定 AlexCifarNet 的分析估计。** 当前估计主要统计卷积与全连接矩阵乘加，不包含 LRN、池化和激活等操作；不能将其直接等同于真实设备上的延迟加速。
8. **正式结论需要多随机种子。** 快速配置只用于流程检查。正式比较应增加独立训练种子，报告模型对/种子之间的均值与方差，并确保各对照使用相同的训练模型、样本拆分与剪枝比例。

---

## 9. 测试

安装依赖后执行：

```bash
pytest -q
```

当前测试覆盖：

- 原始 AlexCifarNet 的前向输出尺寸。
- Conv1、Conv2、FC1、FC2 结构化剪枝后的维度闭合。
- 激活重构合并及评分加权合并的前向检查。
- Taylor、Group Fisher 评分向量维度。
- HRank 卷积层评分输出。
- GPU 选择策略与实验运行状态文件写入。
- 实验一按类别选样、按评分降序排序、剪枝掩码生成与多层级联通道特征图绘制。
- 独立相似度脚本的排序前/排序后余弦相似度计算。

GitHub Actions 会在向 `main` 推送或提交 Pull Request 时自动运行 CPU 冒烟测试。测试通过与否请以仓库 Actions 页面中的实际运行状态为准。

## 10. 参考论文

- Molchanov et al., *Importance Estimation for Neural Network Pruning*, CVPR 2019.  
  https://openaccess.thecvf.com/content_CVPR_2019/papers/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.pdf
- Lin et al., *HRank: Filter Pruning Using High-Rank Feature Map*, CVPR 2020.  
  https://openaccess.thecvf.com/content_CVPR_2020/papers/Lin_HRank_Filter_Pruning_Using_High-Rank_Feature_Map_CVPR_2020_paper.pdf
- Liu et al., *Group Fisher Pruning for Practical Network Compression*, ICML 2021.  
  https://proceedings.mlr.press/v139/liu21ab.html
