<h1 align="center">Tracking Drift</h1>

<p align="center">
  <strong>Variation-Aware Entropy Scheduling for Non-Stationary Reinforcement Learning</strong><br>
  Tongxi Wang · Zhuoyang Xia · Xinran Chen · Shan Liu
</p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/wang26jc.html"><img alt="ICML 2026 paper" src="https://img.shields.io/badge/ICML_2026-Paper-3155A4"></a>
  <a href="https://arxiv.org/abs/2601.19624"><img alt="arXiv 2601.19624" src="https://img.shields.io/badge/arXiv-2601.19624-B31B1B"></a>
  <a href="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml"><img alt="Reproduction checks" src="https://github.com/WtxwNs/AES/actions/workflows/release-check.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-087F73"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a><br><br>
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#one-run">One run</a> &nbsp;·&nbsp;
  <a href="#use-aes">Use AES</a> &nbsp;·&nbsp;
  <a href="docs/README.md#train-on-cuda">Train on CUDA</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

**Adaptive Entropy Scheduling (AES)** adjusts how much a policy explores as the environment changes. It tracks temporal-difference errors during training and uses them to adjust the entropy coefficient. The scheduler never sees drift labels or evaluation returns.

## Quick start

Recompute the table below on a **CPU** with Python 3.12 and NumPy. The repository includes the episode returns, so you can run this without training a policy.

```bash
git clone --depth 1 https://github.com/WtxwNs/AES.git
cd AES
python -m pip install numpy==2.3.2
python -m benchmarks
```

The command prints one line per algorithm. For example, PPO goes from **107.60M** to **134.99M**. [Inspect one run](#one-run) or [regenerate all five CSV tables](benchmarks/README.md#recompute-the-tables).

## Results

Mean area under the evaluation return curve (AUC), in millions of return × environment steps. Higher is better. Each row compares AES with the algorithm's default entropy setting under the same training configuration.

| Algorithm | Default setting | Default AUC | AES AUC ↑ | Gain |
|:--|:--|--:|--:|--:|
| [SAC](driftlab/variants/blend.py) | Automatic | 176.12 | **214.76** | **+21.94%** |
| [PPO](driftlab/variants/explore.py) | 0 | 107.60 | **134.99** | **+25.46%** |
| [SQL](driftlab/variants/feedback.py) | 1 | 152.78 | **184.50** | **+20.76%** |
| [MEow](driftlab/variants/feedback.py) | 0.2 | 31.19 | **104.58** | **+235.26%** |

[Full precision](benchmarks/results/auc.csv) · [By task](benchmarks/results/tasks.csv) · [By drift](benchmarks/results/drifts.csv) · [All 240 pairs](benchmarks/results/pairs.csv) · [Scoring protocol](benchmarks/README.md)

> [!NOTE]
> This is an exploratory MuJoCo benchmark. We selected one schedule per algorithm by its average gain on these same 60 conditions, covering five tasks, four drift patterns and three segment settings. The [paper](https://proceedings.mlr.press/v306/wang26jc.html) reports a separate study. [See all 86 candidates](benchmarks/results/candidates.csv).

## One run

**PPO on HalfCheetah-v4** · Abrupt drift · Five segments · Seed 42

Both policies lost return at 60,000 steps. By 90,000 steps, AES averaged **2,737** per episode and the default policy averaged **−5**. Across the full run, AUC reached **328.38M** with AES and **235.69M** with the default.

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
    x-axis "Environment steps (thousands)" [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
    y-axis "Mean return" -200 --> 4300
    line [0.0, 907.8, 2974.6, 2627.1, 3675.9, 4080.7, 336.1, 22.7, 164.0, -5.1, 91.6, 19.8, 1398.6, 2286.2, 3150.2, 3678.2]
    line [0.0, 1279.9, 1910.7, 1450.4, 2033.5, 2436.4, 84.6, 2005.7, 2369.9, 2737.0, 3054.9, 3106.9, 2603.7, 2827.8, 3289.2, 3295.4]
```

<p align="center"><strong>Gray</strong> · PPO default &nbsp;&nbsp; <strong>Teal</strong> · PPO + AES &nbsp;&nbsp; <a href="benchmarks/data/ppo/five/hc.csv">Episode returns</a></p>

Print each evaluation point and its entropy coefficient with

```bash
python -m benchmarks --trace ppo hc five abrupt
```

## Use AES

Install the PyTorch package with `python -m pip install -e .`. Create one schedule per learner and call it once per optimizer update. This example assumes a six-dimensional action space and entropy summed over action dimensions.

```python
from driftlab.presets import EntropySchedule

aes = EntropySchedule("ppo", action_dim=6)

def ppo_loss(policy_loss, value_loss, entropy, td_errors):
    alpha = aes(td_errors)
    return policy_loss + 0.5 * value_loss - alpha * entropy.mean()
```

| Next step | Start here |
|:--|:--|
| Add AES to SAC, PPO, SQL or MEow | [Inputs, device placement and state](docs/README.md#use-a-schedule) |
| Train a matched pair | [CUDA setup and a 5,000-step example](docs/README.md#train-on-cuda) |
| Locate a score or training configuration | [Data layout and run identifiers](benchmarks/README.md#find-a-record) |
| Explore the implementation | [Code map and tests](docs/README.md#code-map) |
| Revisit the earlier reproduction | [Source, results and guide at the previous commit](https://github.com/WtxwNs/AES/tree/3fe40109c43e1eeff60c8c3aac42dc5b9133c133) |

## Citation

For the method, cite the [ICML paper](https://proceedings.mlr.press/v306/wang26jc.html). If you report the benchmark above, include the repository commit and the [selection protocol](benchmarks/README.md#selection).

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

[MIT license](LICENSE) · [Citation file](CITATION.cff) · [Back to quick start](#quick-start)
