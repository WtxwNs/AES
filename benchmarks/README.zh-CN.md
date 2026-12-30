# MuJoCo 实验说明

[中文首页](../README.zh-CN.md) · [English](README.md) · [PyTorch 与 CUDA 指南](../docs/README.zh-CN.md) · [逐回合数据](data/)

| 查阅内容 | 文件 | 行数 |
|:--|:--|--:|
| 首页的四组对比 | [auc.csv](results/auc.csv) | 4 |
| 同一套调度在各个任务中的表现 | [tasks.csv](results/tasks.csv) | 20 |
| 同一套调度在各类漂移中的表现 | [drifts.csv](results/drifts.csv) | 16 |
| 每个条件下的默认基线和 AES | [pairs.csv](results/pairs.csv) | 240 |
| 参与选择的全部 AES 候选配置 | [candidates.csv](results/candidates.csv) | 86 |

## 复算结果表

在仓库根目录使用 Python 3.12 和 NumPy 2.3.2 执行命令。第一条命令显示四组结果，第二条命令还会将五份结果表写入**新目录**。

```bash
python -m benchmarks
python -m benchmarks --write outputs/auc
```

[计算程序](score.py) 从 CSV 文件读取逐回合回报，检查两种策略的训练配置是否匹配、评估时间点是否完整，以及每次评估的十个回报是否均为有限数值。CPU 复算无需安装 PyTorch、MuJoCo 或使用 GPU。

## 参数选择

[已发表论文](https://proceedings.mlr.press/v306/wang26jc.html)与本页使用不同的实验记录。由于原始训练数据与调参记录已经遗失，本仓库记录了在新训练设置和硬件上完成的实验。

本轮实验在 11 种训练配置中比较了 **86 个 AES 候选配置**。每个候选配置在全部 60 个条件中共用一套调度参数。每组对比采用对应算法的默认熵系数设置作为基线，双方使用相同的网络规模、观测处理、更新预算、任务、漂移和评估安排。补充批次复用同一训练配置下的默认基线。

| 算法 | 候选数量 | 训练配置 | 默认设置 | 选中的 AES 调度 | 实验记录 |
|:--|--:|:--|:--|:--|:--|
| SAC | 27 | `norm` | 自动温度 | `mixs1` | [SAC 清单](data/sac/manifest.json) |
| PPO | 28 | `focus` | 0 | `px4` | [PPO 清单](data/ppo/manifest.json) |
| SQL | 12 | `double` | 1 | `qh11` | [SQL 清单](data/sql/manifest.json) |
| MEow | 19 | `norm` | 0.2 | `mh13` | [MEow 清单](data/meow/manifest.json) |

首页按每种算法的平均 AUC 相对增幅进行**事后选择**。逐任务和逐漂移结果沿用相同选择。参与选择的 60 个条件也用于计算表中数值，因此这些探索性结果无法估计独立留出种子上的表现。正式统计排除了 120 个筛选批次，保留 285 个正式批次的 5,820 条评估曲线，涵盖全部默认基线与 AES 候选配置。

## 分段设置

| 设置 | 训练种子 | 漂移种子 | 分段数量 | 评估间隔 | 权重 |
|:--|--:|--:|--:|--:|--:|
| `five` | 42 | 0 | 5 | 10,000 步 | 25% |
| `ten` | 42 | 0 | 10 | 5,000 步 | 25% |
| `six` | 17 | 17 | 6 | 5,000 步 | 50% |

每种策略训练 15 万个环境交互步。HalfCheetah、Walker2d、Hopper、Ant、Humanoid 各占五分之一。突变、线性、周期和混合漂移各占四分之一。[漂移生成器](../driftlab/reference/drift.py) 在训练和评估期间改变质量与摩擦系数。两个训练种子的总权重相同。

每次评估先对十个回合的回报求平均，再沿环境交互步数用梯形法积分，包含第 0 步和第 15 万步。按上表加权后，对任务与漂移类型求平均。**相对增幅为 100 ×（AES 平均 AUC / 默认基线平均 AUC − 1）**。CSV 中的 AUC 以百万为单位。单项对比中默认基线的 AUC 小于或等于零时，百分比留空。

## 查找实验记录

```bash
python -m benchmarks --trace ppo hc five abrupt
```

该命令复算[首页示例](../README.zh-CN.md#训练曲线)。每行包含交互步数、两种策略的平均回报和 AES 熵系数。也可以打开[评估数据](data/ppo/five/hc.csv)，将 `drift` 筛选为 `abrupt`。

| 策略 | 批次 | 方法 | [PPO 清单](data/ppo/manifest.json)中的实验编号 |
|:--|:--|:--|:--|
| 默认基线 | `focus` | `fixed_0` | `focus_five_hc_ppo` |
| AES | `balance` | `px4` | `balance_five_hc_ppo` |

[pairs.csv](results/pairs.csv) 的 `source` 字段使用相对于本目录的路径。`data/<算法>/<分段设置>/<任务>.csv` 保存每次评估的熵系数和十个回合的独立回报。实验清单保存调度参数、训练设置、原始行号与源记录的 SHA-256 摘要。[数据导出程序](export.py) 从原始批次中保留默认基线和 AES 对应的记录。

[重新训练这组策略](../docs/README.zh-CN.md#使用-cuda-训练) · [查看积分代码](score.py) · [返回实验结果](../README.zh-CN.md#实验结果)
