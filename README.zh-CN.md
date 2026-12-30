<h1 align="center">Tracking Drift</h1>

<p align="center">
  <strong>Variation-Aware Entropy Scheduling for Non-Stationary Reinforcement Learning</strong><br>
  Tongxi Wang · Zhuoyang Xia · Xinran Chen · Shan Liu
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/wang26jc.html"><img alt="ICML 2026 论文" src="https://img.shields.io/badge/ICML_2026-Paper-3155A4"></a>
  <a href="https://arxiv.org/abs/2601.19624"><img alt="arXiv 2601.19624" src="https://img.shields.io/badge/arXiv-2601.19624-B31B1B"></a>
  <a href="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml"><img alt="复现检查" src="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/License-MIT-087F73"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong><br><br>
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#实验结果">实验结果</a> &nbsp;·&nbsp;
  <a href="#训练曲线">训练曲线</a> &nbsp;·&nbsp;
  <a href="#使用-aes">使用 AES</a> &nbsp;·&nbsp;
  <a href="docs/README.zh-CN.md#使用-cuda-训练">CUDA 训练</a> &nbsp;·&nbsp;
  <a href="#引用">引用</a>
</p>

**自适应熵系数调度（AES）** 根据环境变化调整策略的探索强度。它在训练期间跟踪时序差分误差，据此更新熵系数。调度过程无需漂移标签或评估回报。

## 快速开始

使用 **CPU、Python 3.12 和 NumPy** 即可复算表中的全部结果。仓库内包含每个评估回合的回报，无需重新训练策略。

```bash
git clone --depth 1 https://github.com/WtxwNs/AES.git
cd AES
python -m pip install numpy==2.3.2
python -m benchmarks
```

命令会为每种算法输出一行结果。例如，PPO 的平均 AUC 从 **107.60M** 提高到 **134.99M**。可以继续[查看训练曲线](#训练曲线)，或[重新生成五份 CSV 表格](benchmarks/README.zh-CN.md#复算结果表)。

## 实验结果

沿环境交互步数对评估回报积分，得到曲线下面积（AUC）。表中数值以百万为单位，越高越好。每行的默认基线和 AES 采用相同的训练配置，基线使用对应算法的默认熵系数设置。

| 算法 | 默认设置 | 默认基线 AUC | AES AUC ↑ | 增幅 |
|:--|:--|--:|--:|--:|
| [SAC](driftlab/variants/blend.py) | 自动温度 | 176.12 | **214.76** | **+21.94%** |
| [PPO](driftlab/variants/explore.py) | 0 | 107.60 | **134.99** | **+25.46%** |
| [SQL](driftlab/variants/feedback.py) | 1 | 152.78 | **184.50** | **+20.76%** |
| [MEow](driftlab/variants/feedback.py) | 0.2 | 31.19 | **104.58** | **+235.26%** |

[完整数值](benchmarks/results/auc.csv) · [逐任务结果](benchmarks/results/tasks.csv) · [逐漂移类型结果](benchmarks/results/drifts.csv) · [全部 240 组配对](benchmarks/results/pairs.csv) · [计算方法](benchmarks/README.zh-CN.md)

> [!NOTE]
> 这是本仓库的探索性 MuJoCo 实验。五个任务、四种漂移和三种分段设置共组成 60 个条件。每种算法根据这 60 个条件的平均 AUC 增幅事后选取一套共用调度。[论文](https://proceedings.mlr.press/v306/wang26jc.html)中的结果来自另一组实验。[查看全部 86 个候选配置](benchmarks/results/candidates.csv)。

## 训练曲线

**PPO · HalfCheetah-v4** · 突变漂移 · 五段设置 · 训练种子 42

交互步数达到 6 万时，两种策略的回报都出现下降。到 9 万步时，AES 的平均回报达到 **2,737**，默认基线为 **−5**。完整训练期间，AES 的 AUC 为 **328.38M**，默认基线为 **235.69M**。

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#8795AA,#009688"
  xyChart:
    width: 780
    height: 275
---
xychart-beta
    x-axis "环境交互步数（千步）" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    y-axis "平均回报" -200 --> 4300
    line [0.0, 907.8, 2974.6, 2627.1, 3675.9, 4080.7, 336.1, 22.7, 164.0, -5.1, 91.6, 19.8, 1398.6, 2286.2, 3150.2, 3678.2]
    line [0.0, 1279.9, 1910.7, 1450.4, 2033.5, 2436.4, 84.6, 2005.7, 2369.9, 2737.0, 3054.9, 3106.9, 2603.7, 2827.8, 3289.2, 3295.4]
```

<p align="center"><strong>灰色</strong> · PPO 默认基线 &nbsp;&nbsp; <strong>青绿色</strong> · PPO + AES &nbsp;&nbsp; <a href="benchmarks/data/ppo/five/hc.csv">逐回合回报</a></p>

使用以下命令查看每个评估时刻的回报和 AES 熵系数。

```bash
python -m benchmarks --trace ppo hc five abrupt
```

## 使用 AES

使用 `python -m pip install -e .` 安装 PyTorch 调度模块。每个学习器创建一个调度器，每次更新优化器时调用一次。示例使用六维动作空间，策略熵已经沿动作维度求和。

```python
from driftlab.presets import EntropySchedule

aes = EntropySchedule("ppo", action_dim=6)

def ppo_loss(policy_loss, value_loss, entropy, td_errors):
    alpha = aes(td_errors)
    return policy_loss + 0.5 * value_loss - alpha * entropy.mean()
```

| 使用场景 | 操作指南 |
|:--|:--|
| 在 SAC、PPO、SQL 或 MEow 中使用 AES | [输入张量、设备和状态保存](docs/README.zh-CN.md#使用调度器) |
| 训练默认基线和 AES | [CUDA 环境和 5,000 步示例](docs/README.zh-CN.md#使用-cuda-训练) |
| 查找分数对应的记录和训练配置 | [数据结构与实验编号](benchmarks/README.zh-CN.md#查找实验记录) |
| 阅读实现与运行测试 | [代码索引与测试](docs/README.zh-CN.md#代码索引) |
| 查阅上一次复现实验 | [固定版本的代码、结果与指南](https://github.com/WtxwNs/AES/tree/3fe40109c43e1eeff60c8c3aac42dc5b9133c133) |

## 引用

引用 AES 方法时，请使用 [ICML 论文](https://proceedings.mlr.press/v306/wang26jc.html)。引用本页实验数值时，请同时注明仓库的提交版本和[参数选择方法](benchmarks/README.zh-CN.md#参数选择)。

<details>
<summary><strong>BibTeX</strong></summary>

```bibtex
@inproceedings{pmlr-v306-wang26jc,
  title     = {Tracking Drift: Variation-Aware Entropy Scheduling for Non-Stationary Reinforcement Learning},
  author    = {Wang, Tongxi and Xia, Zhuoyang and Chen, Xinran and Liu, Shan},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {131303--131347},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v306/wang26jc.html}
}
```

</details>

[MIT 许可证](LICENSE) · [引用文件](CITATION.cff) · [返回快速开始](#快速开始)
