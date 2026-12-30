# 剪枝重要性一致性与冗余分支合并：实验计划

**项目：** Prune_20261225_Motivation  
**数据集：** CIFAR-10  
**模型：** AlexCifarNet（原 Permutation-DFL 项目中的 CIFAR-10 AlexNet 变体）  
**实验组成：** 实验一与实验二分别启动、独立配置、结果分开保存。

---

## 一、研究背景与目标

本项目围绕结构化剪枝中的两个问题展开。

### 研究问题 RQ1：按剪枝评分独立排序后，通道特征是否能够对齐？

对于相同数据集、相同网络结构，但独立初始化和独立训练的两个模型，在训练完成后，使用同一种剪枝重要性估计算法进行通道/神经元评分（**只评分，不剪枝**）：

- 两个模型各自按评分从高到低独立排序同一层的所有通道后，第 k 名与第 k 名的特征相似度是否显著高于按原始通道编号对齐？
- 高评分排名段与低评分排名段的特征相似度是否不同？
- 这种对齐程度是否会受到剪枝评分算法和网络层的影响？

### 研究问题 RQ2：低重要性分支能否合并到相似的保留分支？

在同一个训练完成的模型内部：

- 低评分通道/神经元是否能够被一个或多个高相似度的保留分支重构？
- 与直接删除相比，将分支信息转移到相似保留分支是否能减少准确率损失？
- 被删除分支的特征结构能否在合并后的保留分支中得到近似保留？

两项研究相互关联，但不能预先把 RQ1 的结论当成 RQ2 成立的证据。跨模型一致性和模型内部冗余是两个需要分别验证的性质。

---

## 二、待验证假设

- **H1：** 按剪枝评分独立排序后，同排名通道的特征相似度高于按原始编号直接对齐。
- **H2：** 排序后高评分排名段的特征相似度高于低评分排名段。
- **H3：** 上述现象可以在多种重要性估计算法下观察到，并且接近匈牙利匹配给出的上界。
- **H4：** 部分低重要性分支能被少数保留分支的线性组合较好地重构。
- **H5：** 在相同结构化剪枝比例下，基于激活重构的分支合并比直接删除保留更多测试准确率。
- **H6：** 激活重构 R² 与合并后的模型性能保留程度存在一定关联，但这种关联可能依赖网络层和评分方法。

以上均是研究假设，不是预先设定的实验结论。

---

## 三、模型与数据集

### 3.1 AlexCifarNet

模型结构如下：

| 层 | 输入/输出 | 结构化分支数 |
|---|---|---:|
| Conv1 | 3 → 64，卷积核 5×5 | 64 |
| Conv2 | 64 → 64，卷积核 5×5 | 64 |
| FC1 | 4096 → 384 | 384 |
| FC2 | 384 → 192 | 192 |
| FC3 | 192 → 10 | 分类输出，不作为隐藏层剪枝目标 |

保留原模型中的 ReLU、MaxPool、Local Response Normalization（LRN）及分类结构。模型实现位于 `src/prune_motivation/model.py`。

### 3.2 CIFAR-10 数据划分

默认使用 CIFAR-10 官方训练集进行类别均衡拆分：

| 子集 | 样本数 | 用途 |
|---|---:|---|
| 训练集 | 45,000 | 训练独立模型 |
| 评分校准集 | 2,500 | 估计重要性评分 |
| 匹配/重构集 | 2,500 | 激活匹配和重构 |
| 官方测试集 | 10,000 | 最终模型评估 |

数据拆分由 `data.split_seed` 控制。模型训练数据、评分校准数据和匹配/重构数据互不重叠。类别均衡抽样，避免样本类别组成不均衡影响通道评分与相似性估计。

训练预处理参考原项目：随机水平翻转、32×32 随机裁剪（padding=4）、ToTensor、CIFAR-10 均值和标准差归一化。评分、匹配和测试使用确定性预处理。

---

## 四、实验一：独立模型的剪枝评分排序可视化与掩码/模型留存

### 4.1 实验目的

为每个独立训练模型输出按剪枝评分独立排序的通道特征图与对应剪枝掩码、最终模型；**不在实验一内做剪枝或模型对相似度计算**。相似度比较解耦为独立脚本 `scripts/compute_similarity.py`，按需指定评分算法和两个种子计算排序前/排序后的余弦相似度。

### 4.2 独立模型训练与按类别选样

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
  keep_ratio: 1.0
visualization:
  classes: [0, 1, 2, 3]
  samples_per_class: 1
  class_sample_seed: 20261225
```

每个种子独立初始化并训练一个 AlexCifarNet，检查点保存在 `outputs/checkpoints/`。可视化样本按 `classes` 与 `samples_per_class` 从 held-out 的 `match` 划分中确定性抽取，原始图片、类别、全局编号和归一化张量统一保存在 `visualization/samples/`，避免只留编号而无法确认样本内容。

### 4.3 重要性评分算法

评分在训练完成后计算，输出每层每个通道/神经元的得分，不删减网络结构。三种算法公式严格对齐 `PruneSourceCode/` 下的三份原始源码：

- `Taylor`：`Taylor_pruning-master/pruning_engine.py` method 0，`(W · ∂L/∂W)²` 逐权重元素平方后按输出滤波器求和并取校准样本均值；
- `HRank`（仅卷积层）：`HRank-master/rank_generation.py`，ReLU 输出逐通道特征图矩阵秩的样本均值；
- `Group Fisher`：`FisherPruning-main/.../fisher_pruning.py`，`F_c = Σ_b (Σ_spatial a_c · ∂L/∂a_c)²`（输出通道门控上的经验 Fisher，沿样本求和）。

另提供常用权重范数评分 `L1` / `L2`（仅权重、不含偏置，无需校准数据）。4 个独立模型 × 3 种原始算法产生 12 组评分/掩码/最终模型；对已有检查点可通过 `scripts/run_norm_scoring.py` 增量补算 L1/L2，通过 `scripts/run_source_aligned_scoring.py` 按源码公式重算三种评分并生成精简可视化（每类别仅第一个样本、只画 conv1/conv2 特征、fc1/fc2 仅输出剪枝掩码）。每个样本单独前向出图，N 个样本 × S 个种子 × M 种算法共产生 N·S·M 张排序通道特征图。

### 4.4 独立评分排序与通道特征图

对某模型某算法某层，按评分从高到低排列原始通道编号得到 `order[k]`（同分按原编号升序）。绘图内容：

- **每个样本单独前向一次**，按 `visualization/sorted_channels_per_sample/sample{位置}_class{类别}_idx{全局编号}_seed_{seed}_{method}.png` 输出该样本、该模型、该算法的排序通道特征图（N 个样本 × S 个种子 × M 种算法共 N·S·M 张），涵盖所有层；每格标注 `r{排名} #{原通道编号}` 与 `score={得分}`。
- 卷积层显示该样本的 `[C, H, W]` 通道特征图，FC 层显示该样本各神经元激活值，层内统一色彩范围；不对多样本做平均或混合。
- 对已保存的模型/掩码/样本缓存，可用 `scripts/redraw_channel_atlases.py --output-dir <输出根目录>` 直接重绘，无需重新训练或重新评分。

### 4.5 剪枝掩码与最终模型留存

对每个（种子，评分算法）保存：

- `masks/seed_{seed}_{method}.npz`：每层 `*_order`、`*_ranks`、`*_scores`、`*_sorted_scores`、`*_keep_mask`（按 `pruning.keep_ratio` 取前 k 名得到的布尔掩码）。
- `models/seed_{seed}_{method}.pt`：最终训练模型权重及模型/训练配置。
- `score_rankings.csv`：排名、原通道编号、得分与是否保留。

### 4.6 独立相似度计算

```bash
python scripts/compute_similarity.py --method taylor --seed-a 11 --seed-b 22
```

脚本加载两个种子在指定算法下保存的最终模型、掩码与样本，按余弦相似度 `S[i, j] = cosine(activation_A[i], activation_B[j])` 输出两个指标值：

| 指标 | 定义 |
|---|---|
| 排序前余弦均值 | `mean_i S[i, i]`（原始编号对齐） |
| 排序后余弦均值 | `mean_k S[orderA[k], orderB[k]]`（各自按评分降序对齐） |

结果写入 `similarity_<method>_<seedA>_vs_<seedB>.txt`（含逐层与总体两个指标及差值），并生成同名 CSV/JSON。

### 4.7 实验一输出

目录：`outputs/experiment1/`

- `visualization/sorted_channels_per_sample/*.png`：每样本、每模型、每算法一张排序通道特征图。
- `visualization/samples/`：原始样本 PNG、`samples.json`、`samples.pt`。
- `masks/seed_{seed}_{method}.npz`、`models/seed_{seed}_{method}.pt`：剪枝掩码与最终模型。
- `scores/seed_{seed}_{method}.npz`、`score_rankings.csv`：评分与排名。
- `similarity_<method>_<seedA>_vs_<seedB>.txt`：独立脚本生成的排序前/排序后指标。
- `baseline_metrics.csv`、`baseline_seed_*.json`、`run_config.json`、`run_status.json`、`run.log`：基线与运行状态。

建议分析顺序：基线模型表现 → 原始样本图片与类别 → 各模型各算法的排序通道特征图 → 按需运行独立相似度脚本比较排序前后指标。

---

## 五、实验二：低重要性分支的冗余与可合并性

### 5.1 实验目的

在同一个已训练模型内部，按重要性评分选择待删除分支。保持不同方法删除的结构分支数量相同，比较直接删除和信息合并对测试性能、模型规模以及特征表示的影响。

### 5.2 剪枝比例和目标层

默认剪枝比例：

```yaml
prune_ratios: [0.10, 0.20, 0.30, 0.40]
```

默认分析层为：

```yaml
target_layers: [conv2, fc1, fc2]
```

例如 64 通道层剪枝率为 25%，应删除 16 个通道并保留 48 个。所有对照方法必须使用同一个模型、同一评分数组和相同删除数量。

Conv1 默认不纳入主实验，建议作为单独消融。原因是 AlexCifarNet 在卷积阶段使用 LRN，LRN 在通道维度存在局部耦合，物理移除通道会改变其他通道的归一化上下文。

### 5.3 对照方法

#### A. Direct Pruning

直接删除评分最低的指定比例分支，同时移除下一层对应输入维度。作为剪枝基准。

#### B. Parameter-Weighted Merging

先根据激活相似度，为每个待删除分支寻找一个最相似的保留分支。再将生产层对应滤波器/神经元的参数按重要性评分进行加权平均，并把待删除分支对消费者层的权重贡献转移至目标保留分支。

该方法直接检验原始提出的“按评分加权平均”思路，但它不是严格的函数保持变换。

#### C. Activation-Reconstruction Merging

对每个待删除分支 (j)，选择 Top-k 个与其激活最相似的保留分支 (R)，求解带 Ridge 正则项的线性重构：

```
h_j ≈ sum_r alpha[j,r] * h_r

alpha* = argmin ||h_j - sum_r alpha[j,r] h_r||^2
         + lambda * ||alpha||^2
```

将系数转移至消费者层：

```
W_consumer[:, r] += alpha[j,r] * W_consumer[:, j]
```

然后物理删除待删除分支。该方法保留的是下游网络对该分支线性贡献的近似，不保证经过所有非线性算子后函数严格等价。

#### D. Random-Merge Control

随机选择保留分支作为重构基底，并执行相同形式的线性重构与权重转移，用于验证相似性选择是否优于随机选择。

### 5.4 结构化删除与维度同步

程序会同时修改生产层输出和消费者层输入：

| 被剪枝层 | 同步修改的下一层 |
|---|---|
| Conv1 | Conv2 输入通道 |
| Conv2 | FC1 展平后的通道空间块 |
| FC1 | FC2 输入神经元 |
| FC2 | FC3 输入神经元 |

Conv2 到 FC1 的维度修改尤其需要注意：一个卷积通道经过池化后对应一组连续的空间展平元素，剪枝时必须将这一整组输入维度一并切除，而不是只删除单个 FC 输入元素。

### 5.5 评价指标

| 指标 | 含义 |
|---|---|
| Accuracy | 剪枝/合并后测试准确率 |
| Pre-finetune accuracy | 微调前测试准确率，体现剪枝/合并操作本身的影响 |
| Loss | 测试集交叉熵 |
| Per-class accuracy | CIFAR-10 十个类别各自的准确率 |
| Parameters | 物理结构变更后的参数量 |
| MACs | 对该 AlexCifarNet 拓扑计算的近似乘加运算量 |
| Parameter reduction | 参数量相对原模型的减少比例 |
| MAC reduction | MACs 相对原模型的减少比例 |
| Reconstruction R² | 删除分支激活在校准集上被保留分支重构的拟合程度 |

默认 `finetune_epochs=0`，即不进行微调。需要分析实际剪枝流程中的恢复能力时，可以设置统一的微调轮数和学习率，并同时报告微调前后的指标。

### 5.6 特征图可视化

对于卷积层激活重构合并，保存：

1. 待删除通道的原始特征图。
2. 目标保留通道合并前的特征图。
3. 目标保留通道合并后的特征图。

目录为 `outputs/experiment2/visualizations/`。

注意，特征图对照展示的是目标保留通道的变化；拟合得到的 `h_j` 是对待删除通道的近似重构，并不是在网络中生成了一个物理的新通道。FC 层没有二维空间特征图，主要使用神经元向量和重构统计分析。

### 5.7 实验二输出

目录：`outputs/experiment2/`

- `pruning_results.csv`：各方法的主要实验结果。
- `baseline_seed_*.json`：原始模型基线表现。
- `metadata/*.json`：待删除索引、保留索引、合并目标、重构系数和诊断指标。
- `plots/`：不同剪枝率下各方法的准确率变化曲线。
- `visualizations/`：卷积通道合并前后特征图对照。
- `pruned_models/`：当 `save_pruned_models=true` 时保存物理结构剪枝模型。

---

## 六、实验控制与公平性

为确保结果能够支撑研究判断，建议遵循以下控制原则：

1. 不同模型使用完全相同的网络结构、训练集划分和训练超参数，只改变随机初始化种子。
2. 评分校准集与可视化/相似度样本分离，避免同一批样本既用于计算评分，又用于报告相似度。
3. 所有模型对使用相同图片进行激活匹配，保证输入一致。
4. 对不同评分算法，分别报告适用层；HRank 不应与 FC 层评分做不公平的空值比较。
5. 实验二同一组对照必须使用同一训练模型、相同评分算法、相同目标层、相同剪枝比例和相同测试集。
6. 如开启微调，各方法必须使用相同训练数据、优化器、微调轮数和学习率；同时保留微调前结果。
7. 正式研究应使用多个独立训练随机种子，报告种子/模型对层面的均值和离散程度。快速配置只做流程检查，不作为正式研究数据。

---

## 七、实现边界与风险

### 7.1 LRN 通道耦合

原 AlexCifarNet 在卷积阶段使用 Local Response Normalization。LRN 对邻近通道做局部归一化，通道物理删除后，剩余通道的归一化上下文会改变。这可能使卷积剪枝精度变化不仅来自权重合并本身。主实验默认先分析 Conv2、FC1、FC2；Conv1 与其他卷积剪枝结果作为单独消融解释。

### 7.2 激活重构不保证函数等价

线性重构是在校准样本上对某层激活进行拟合。虽然将拟合系数转移到下一层权重具有明确的线性近似依据，但网络中存在 ReLU、LRN 和池化等操作，剪枝后函数仍可能发生变化。因此需要通过测试集准确率、损失及重构 R² 共同评估。

### 7.3 匈牙利算法的解释

匈牙利算法找到的是全局一对一相似度最大匹配，不意味着所有分支都有唯一语义概念。需要同时展示相似度矩阵和相似度分布，不能只把最佳映射本身当作语义相同性的证明。

### 7.4 MACs 与实际推理速度

当前 MACs 是按照 AlexCifarNet 的卷积和 FC 计算结构进行的估计，不包括 LRN、池化、激活等操作，也不是实测硬件延迟。因此只作为模型计算量变化的比较指标，不应直接宣称等比例加速。

### 7.5 评分算法复现范围

Taylor、HRank、Group Fisher 的实现细节需结合本项目结构解释。特别是当前 Group Fisher 属于串行网络上的门控 Fisher 特化；若后续研究需要严格对齐论文中的完整分组策略和资源归一化，需单独增加复现与验证。

---

## 八、推荐执行顺序

### 阶段 1：流程检查

运行 quick 配置，验证：

- CIFAR-10 数据可正常加载。
- AlexCifarNet 前向传播和训练可执行。
- Taylor、HRank、Group Fisher 输出评分维度正确。
- 跨模型激活匹配和指标文件能够生成。
- 四种剪枝/合并策略修改网络维度后能够正常前向传播。
- 结果 CSV、JSON 和可视化能够保存。

### 阶段 2：正式实验一

按配置中的随机种子独立训练模型（复用已有检查点），按类别抽取并保存原始样本；每层只计算剪枝评分不剪枝，每个模型按三种算法各生成一张标注编号与得分的排序通道特征图，并保存掩码与最终模型。需要比较模型对时，再运行 `scripts/compute_similarity.py` 指定算法与两个种子单独计算排序前/排序后的余弦相似度。

### 阶段 3：正式实验二

先对 Conv2、FC1、FC2 执行单层结构化剪枝对照，扫描多个评分算法和剪枝比例。先报告未经微调的结果，再增加统一微调设置。

### 阶段 4：结果分析与消融

重点分析：

- 高、低重要性分支的跨模型相似度差异。
- 评分排序一致性是否随校准样本数改变。
- 被删除分支的可重构程度是否与重要性评分相关。
- 激活重构合并是否优于直接剪枝和随机合并。
- 不同网络层是否表现出不同的冗余特性。
- LRN 对卷积通道剪枝结果的影响。

---

## 九、参考论文

1. Molchanov et al., *Importance Estimation for Neural Network Pruning*, CVPR 2019.  
   https://openaccess.thecvf.com/content_CVPR_2019/papers/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.pdf
2. Lin et al., *HRank: Filter Pruning Using High-Rank Feature Map*, CVPR 2020.  
   https://openaccess.thecvf.com/content_CVPR_2020/papers/Lin_HRank_Filter_Pruning_Using_High-Rank_Feature_Map_CVPR_2020_paper.pdf
3. Liu et al., *Group Fisher Pruning for Practical Network Compression*, ICML 2021.  
   https://proceedings.mlr.press/v139/liu21ab.html
