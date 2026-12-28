<h1 align="center">Tracking Drift</h1>

<p align="center">
  <strong>非平稳强化学习中的自适应熵系数调度</strong><br>
  Tongxi Wang · Zhuoyang Xia · Xinran Chen · Shan Liu
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/wang26jc.html"><img alt="ICML 2026 论文" src="https://img.shields.io/badge/ICML_2026-Paper-3658a2"></a>
  <a href="https://arxiv.org/abs/2601.19624"><img alt="arXiv 2601.19624" src="https://img.shields.io/badge/arXiv-2601.19624-b31b1b"></a>
  <a href="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml"><img alt="main 分支复现检查" src="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/License-MIT-167c6e"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
  &nbsp; | &nbsp;
  <a href="#快速上手">快速上手</a> ·
  <a href="#留出验证结果">验证结果</a> ·
  <a href="#使用-aes">使用 AES</a> ·
  <a href="GUIDE.zh-CN.md">复现指南</a>
</p>

环境发生变化时，策略需要调整探索强度。**自适应熵系数调度（AES）** 根据训练中的预测误差更新熵系数，整个过程无需漂移标签或评估回报。

## 快速上手

使用 **CPU、Python 3.12 和 NumPy** 就能从逐回合回报复算下表的四项 AUC 增幅。命令只读取实验记录，无需重新训练。

```bash
git clone --depth 1 https://github.com/WtxwNs/AES.git
cd AES
python -m pip install numpy==2.3.2
python -m driftlab.validation
```

终端会输出四行结果，其中一行是 `PPO +8.31%  (AES 96.85M vs tuned 89.41M)`。

## 留出验证结果

每种算法在**五个 MuJoCo 任务**中共用一套调度参数。我们按环境交互步数对评估回报积分，得到 AUC。表中数值以百万为单位，越高越好。增幅均相对于同一算法的调优基线计算。

<table>
  <thead>
    <tr><th align="left">算法</th><th align="right">常规基线</th><th align="right">调优基线</th><th align="right">AES ↑</th><th align="right">相对调优基线</th></tr>
  </thead>
  <tbody>
    <tr><td><a href="driftlab/sac.py">SAC</a></td><td align="right">79.48</td><td align="right">88.79</td><td align="right"><strong>94.19</strong></td><td align="right"><strong>+6.07%</strong></td></tr>
    <tr><td><a href="driftlab/ppo.py">PPO</a></td><td align="right">85.53</td><td align="right">89.41</td><td align="right"><strong>96.85</strong></td><td align="right"><strong>+8.31%</strong></td></tr>
    <tr><td><a href="driftlab/sql.py">SQL</a></td><td align="right">70.23</td><td align="right">71.70</td><td align="right"><strong>71.79</strong></td><td align="right"><strong>+0.12%</strong></td></tr>
    <tr><td><a href="driftlab/meow.py">MEow</a></td><td align="right">40.00</td><td align="right">41.71</td><td align="right"><strong>54.15</strong></td><td align="right"><strong>+29.84%</strong></td></tr>
  </tbody>
</table>

[完整数值](results/共用参数留出种子等权AUC.csv) · [逐任务结果](results/留出验证/逐任务AUC.csv) · [评估曲线](results/留出验证/评估曲线与来源.csv)

表中数值是**两个未参与选参的训练种子**上的平均结果。SQL 的平均表现与调优基线接近，在[六段验证](results/六段独立验证/AUC主表.csv)中低于调优基线 0.20%。

> **可以引用哪组结果？** 引用或比较时，可以使用[论文中的结果](https://proceedings.mlr.press/v306/wang26jc.html)或[本仓库的复现结果](results/漂移平均AUC总表.csv)，请注明来源。原始数据和调参记录已经遗失，因此本次复现实验的设置、环境和计算资源与论文记载的有所不同。

<details>
<summary><strong>各项任务、漂移类型和训练种子如何加权？</strong></summary>

- 每条策略训练 **150,000 步**。HalfCheetah、Walker2d、Hopper、Ant 和 Humanoid 五个任务各占 20%。
- 每个评估时点取 **10 个回合**的平均回报，再按环境交互步数做梯形积分。突变、线性、周期、混合四种漂移各占 25%。
- AES 和调优基线在选参时均保留了**种子 42 和 17**用于验证。种子 42 的五段、十段实验各占总权重的 25%，种子 17 的六段实验占 50%。两组实验的漂移设置不同，仅凭这两个种子无法判断统计显著性。
- 本次实验覆盖 MuJoCo 和 MultiGoal。[五任务选参表](results/五任务/AUC主表.csv) 和 [MultiGoal 主表](results/multigoal_60k/AUC主表.csv) 报告各自选参数据上的表现。

</details>

## 熵系数如何变化

每次梯度更新时，[AES](driftlab/control.py) 计算时序差分误差绝对值的第 90 百分位数。当近期误差与历史均值的比值上升时，PPO 的共用调度器会提高熵系数。在这次 [HalfCheetah 实验](runs/common_hc_ppo/curve.jsonl)中，熵系数从第 70,000 步的 **0.0203** 上升到第 80,000 步的 **0.0275**。

```mermaid
---
config:
  themeVariables:
    xyChart:
      plotColorPalette: "#3478D4"
  xyChart:
    width: 720
    height: 260
---
xychart-beta
    x-axis "环境交互步数（千步）" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    y-axis "熵系数" 0.018 --> 0.032
    line [0.0300, 0.0244, 0.0249, 0.0258, 0.0227, 0.0221, 0.0219, 0.0203, 0.0275, 0.0271, 0.0255, 0.0267, 0.0291, 0.0278, 0.0249, 0.0244]
```

*PPO · HalfCheetah-v4 · 突变漂移 · 种子 42 · [策略编号 1，从零开始计数](runs/common_hc_ppo/manifest.json)*

## 使用 AES

安装 PyTorch 后，为每次独立训练创建一个调度器。使用 SAC 自动调温时，每次梯度更新调用一次调度器，传入当前批次的时序差分误差和当前对数温度。

```python
from driftlab.aes import AES

schedule = AES.from_results("full_shared", "sac", device="cpu")


def entropy_weight(td_errors, log_alpha):
    return schedule(td_errors, log_alpha).squeeze(0)
```

将 `device` 设为输入张量所在的设备。[调度器使用说明](GUIDE.zh-CN.md#在模型中使用-aes) 介绍其他算法、并行训练以及调度状态的保存与恢复。

- [在 CUDA 上训练策略](GUIDE.zh-CN.md#在-linux-或-wsl-建立训练环境) 或[用最终权重重放评估](GUIDE.zh-CN.md#核验配置与权重)。
- [从一条 AUC 记录查找逐回合回报](GUIDE.zh-CN.md#如何从表格找到原始回报) 或[复算全部 361 个批次](GUIDE.zh-CN.md#在-cpu-上复算-auc)。
- [了解训练与选参过程](GUIDE.zh-CN.md#训练与选参)，查看[完整实验报告](RESULTS.md)。

<details>
<summary><strong>引用 Tracking Drift · ICML 2026</strong></summary>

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
