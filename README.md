<h1 align="center">Tracking Drift</h1>

<p align="center">
  <strong>Variation-Aware Entropy Scheduling for Non-Stationary Reinforcement Learning</strong><br>
  Tongxi Wang · Zhuoyang Xia · Xinran Chen · Shan Liu
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/wang26jc.html"><img alt="ICML 2026 paper" src="https://img.shields.io/badge/ICML_2026-Paper-3658a2"></a>
  <a href="https://arxiv.org/abs/2601.19624"><img alt="arXiv 2601.19624" src="https://img.shields.io/badge/arXiv-2601.19624-b31b1b"></a>
  <a href="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml"><img alt="Reproduction checks on main" src="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-167c6e"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  &nbsp; | &nbsp;
  <a href="#quick-start">Quick start</a> ·
  <a href="#held-out-results">Results</a> ·
  <a href="#use-aes">Use AES</a> ·
  <a href="GUIDE.md">Reproduction guide</a>
</p>

**Adaptive Entropy Scheduling (AES)** adjusts how much a policy explores as its environment changes. It tracks prediction errors during training and updates the entropy coefficient without using drift labels or evaluation rewards.

## Quick start

Recompute the four AUC gains from recorded episode returns on a **CPU with Python 3.12 and NumPy**. The command reads the experiment files without modifying them or training a new policy.

```bash
git clone --depth 1 https://github.com/WtxwNs/AES.git
cd AES
python -m pip install numpy==2.3.2
python -m driftlab.validation
```

Look for `PPO +8.31%  (AES 96.85M vs tuned 89.41M)` in the output.

## Held-out results

Each algorithm uses one schedule across **five MuJoCo tasks**. We integrate evaluation return over environment steps and report AUC in millions. Higher is better. Gains compare AES with the tuned baseline for the same algorithm.

<table>
  <thead>
    <tr><th align="left">Algorithm</th><th align="right">Default</th><th align="right">Tuned</th><th align="right">AES ↑</th><th align="right">Gain vs. tuned</th></tr>
  </thead>
  <tbody>
    <tr><td><a href="driftlab/sac.py">SAC</a></td><td align="right">79.48</td><td align="right">88.79</td><td align="right"><strong>94.19</strong></td><td align="right"><strong>+6.07%</strong></td></tr>
    <tr><td><a href="driftlab/ppo.py">PPO</a></td><td align="right">85.53</td><td align="right">89.41</td><td align="right"><strong>96.85</strong></td><td align="right"><strong>+8.31%</strong></td></tr>
    <tr><td><a href="driftlab/sql.py">SQL</a></td><td align="right">70.23</td><td align="right">71.70</td><td align="right"><strong>71.79</strong></td><td align="right"><strong>+0.12%</strong></td></tr>
    <tr><td><a href="driftlab/meow.py">MEow</a></td><td align="right">40.00</td><td align="right">41.71</td><td align="right"><strong>54.15</strong></td><td align="right"><strong>+29.84%</strong></td></tr>
  </tbody>
</table>

[Full precision](results/共用参数留出种子等权AUC.csv) · [Per task](results/留出验证/逐任务AUC.csv) · [Evaluation traces](results/留出验证/评估曲线与来源.csv)

The table averages **two held-out seeds**. SQL is close to a tie and trails the tuned baseline by 0.20% in the [six-segment evaluation](results/六段独立验证/AUC主表.csv).

> **Which results can I cite?** You can use either the [published results](https://proceedings.mlr.press/v306/wang26jc.html) or [the results from this reproduction](results/漂移平均AUC总表.csv) for comparisons. Please identify the source. The original data and tuning records were lost, so the experiments reported here use different settings, environments and computing resources.

<details>
<summary><strong>How the comparison works</strong></summary>

- Each policy trains for **150,000 steps**. HalfCheetah, Walker2d, Hopper, Ant and Humanoid contribute equally to the mean.
- We average **ten episodes** at each evaluation and integrate with the trapezoidal rule. Abrupt, linear, periodic and mixed drift each account for 25% of the score.
- We held out **seeds 42 and 17** when choosing both the schedule and the tuned baseline. The five- and ten-segment runs with seed 42 each contribute 25%. The six-segment run with seed 17 contributes 50%. The two seeds use different drift settings, so these results do not establish statistical significance.
- The [five-task selection table](results/五任务/AUC主表.csv) and [MultiGoal table](results/multigoal_60k/AUC主表.csv) report scores on the data used to select configurations. This release covers MuJoCo and MultiGoal.

</details>

## How the coefficient changes

At each update, [AES](driftlab/control.py) tracks the 90th percentile of absolute temporal-difference (TD) errors. The shared PPO schedule raises the entropy coefficient as recent errors grow relative to their historical average. In this [HalfCheetah run](runs/common_hc_ppo/curve.jsonl), it rose from **0.0203 to 0.0275** between 70,000 and 80,000 steps.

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
    x-axis "Environment steps (thousands)" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    y-axis "Entropy coefficient" 0.018 --> 0.032
    line [0.0300, 0.0244, 0.0249, 0.0258, 0.0227, 0.0221, 0.0219, 0.0203, 0.0275, 0.0271, 0.0255, 0.0267, 0.0291, 0.0278, 0.0249, 0.0244]
```

*PPO · HalfCheetah-v4 · abrupt drift · seed 42 · [policy 1, zero-based](runs/common_hc_ppo/manifest.json)*

## Use AES

With PyTorch installed, create a scheduler once per training run. For SAC with automatic temperature tuning, call it once per gradient update with the batch of TD errors and the current log temperature.

```python
from driftlab.aes import AES

schedule = AES.from_results("full_shared", "sac", device="cpu")


def entropy_weight(td_errors, log_alpha):
    return schedule(td_errors, log_alpha).squeeze(0)
```

Use the same device as your tensors. The [integration guide](GUIDE.md#use-aes-in-a-training-loop) covers other algorithms, batched learners and scheduler state.

- [Train a policy on CUDA](GUIDE.md#set-up-training-on-linux-or-wsl) or [replay a checkpoint](GUIDE.md#inspect-a-run-retrain-or-verify-weights).
- [Trace a single AUC to its episodes](GUIDE.md#trace-a-score-to-its-episode-returns) or [recompute all 361 batches](GUIDE.md#recompute-auc-on-a-cpu).
- [Explore the selection protocol](GUIDE.md#training-and-selection-protocol) and [read the detailed report in Chinese](RESULTS.md).

<details>
<summary><strong>Cite Tracking Drift · ICML 2026</strong></summary>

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
