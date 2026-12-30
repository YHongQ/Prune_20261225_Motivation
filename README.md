# 逐种子剪枝掩码与准确率屏障实验

系统性重构后的三阶段实验工程：训练 → 逐种子剪枝评分/掩码 → 跨模型准确率屏障。
详细口径与扩展方式见 `docs/PIPELINE.md`；历史代码保留在 `legacy/`，旧结果在 `outputs/`。

## 目录结构

```
configs/
  base.yaml                     公共配置（种子、剪枝率、α 网格、设备等）
  cifar10_alexcifarnet.yaml     CIFAR-10 + AlexCifarNet
  cifar100_vgg11.yaml           CIFAR-100 + VGG11（纯串行，run.txt 使用）
  cifar100_resnet50.yaml        CIFAR-100 + ResNet50（可选，残差 stage 拓扑）
  tinyimagenet_vgg16.yaml       Tiny ImageNet-200 + VGG16
  fashionmnist_lenet.yaml       FashionMNIST + LeNet
  svhn_alexnet.yaml             SVHN + AlexNet
  svhn_cnn.yaml                 SVHN + CNN（3 卷积层 + BN，run.txt 使用）
scripts/
  stage1_train.py               阶段一启动入口
  stage2_prune.py               阶段二启动入口
  stage3_barrier.py             阶段三启动入口
src/prune_motivation/
  config.py registry.py data.py model.py scoring.py
  train.py io.py pruning.py metrics.py evaluation.py reporting.py utils.py
results/<dataset>/<model>/
  train/                                       共享训练模型
  prune_<score_method>/ barrier_<score_method>/  按评分方法隔离的剪枝/屏障结果
```

## 快速运行

```bash
python scripts/stage1_train.py   --config configs/cifar10_alexcifarnet.yaml
python scripts/stage2_prune.py   --config configs/cifar10_alexcifarnet.yaml
python scripts/stage3_barrier.py --config configs/cifar10_alexcifarnet.yaml

# 配置 pruning.score_methods: [taylor, hrank, group_fisher] 后，
# 阶段二、三各启动一次即可同时得到三种方法的剪枝与屏障结果。
# 也可用 --score-method 逗号分隔临时覆盖（阶段二、三需一致）
python scripts/stage2_prune.py   --score-method hrank,group_fisher
python scripts/stage3_barrier.py --score-method hrank,group_fisher
```

`run.txt` 中五个任务每行一条链式命令，一次执行完成三阶段（阶段二、三各一次跑完三种评分方法）：

```bash
for cfg in cifar100_vgg11 tinyimagenet_vgg16 fashionmnist_lenet svhn_alexnet svhn_cnn; do
  python scripts/stage1_train.py --config configs/${cfg}.yaml && \
  python scripts/stage2_prune.py --config configs/${cfg}.yaml && \
  python scripts/stage3_barrier.py --config configs/${cfg}.yaml
done
```

每阶段的 `run_status.json` 与 `run.log` 实时记录进度、ETA 与指标。
七个数据集/模型配置、预处理口径、ResNet50 残差 stage 分组方式与完整命令见 `docs/PIPELINE.md`。

## 测试

```bash
python -m pytest tests/test_pipeline.py -q
```
