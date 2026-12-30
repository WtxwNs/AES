# MuJoCo benchmark

[Home](../README.md) · [简体中文](README.zh-CN.md) · [PyTorch and CUDA guide](../docs/README.md) · [Episode data](data/)

| I want to check | File | Rows |
|:--|:--|--:|
| The four comparisons on the homepage | [auc.csv](results/auc.csv) | 4 |
| How the same schedule performs across tasks | [tasks.csv](results/tasks.csv) | 20 |
| How it performs across drift patterns | [drifts.csv](results/drifts.csv) | 16 |
| A single matched default and AES run | [pairs.csv](results/pairs.csv) | 240 |
| Every candidate considered for the table | [candidates.csv](results/candidates.csv) | 86 |

## Recompute the tables

From the repository root, use Python 3.12 with NumPy 2.3.2. The first command prints the four comparisons. The second also writes the five tables to a **new** directory.

```bash
python -m benchmarks
python -m benchmarks --write outputs/auc
```

The [scorer](score.py) reads the episode CSVs. It checks that each pair has matching training settings, that every scheduled checkpoint is present and that all ten returns are finite. You can run the CPU commands without PyTorch, MuJoCo or a GPU.

## Selection

The [published paper](https://proceedings.mlr.press/v306/wang26jc.html) and this benchmark have distinct experimental records. The original training data and search logs were lost. This repository documents a new experiment with different settings and hardware.

We compared **86 AES candidates** across 11 training configurations. Each candidate used one schedule across 60 conditions. For every configuration we used the algorithm's default entropy setting as the reference. Network size, observation processing, update budget, task, drift and evaluation schedule match within each comparison. Additional batches reuse the reference for the same configuration.

| Algorithm | Candidates | Training configuration | Default | Selected AES | Recorded settings |
|:--|--:|:--|:--|:--|:--|
| SAC | 27 | `norm` | Automatic | `mixs1` | [SAC manifest](data/sac/manifest.json) |
| PPO | 28 | `focus` | 0 | `px4` | [PPO manifest](data/ppo/manifest.json) |
| SQL | 12 | `double` | 1 | `qh11` | [SQL manifest](data/sql/manifest.json) |
| MEow | 19 | `norm` | 0.2 | `mh13` | [MEow manifest](data/meow/manifest.json) |

The homepage uses the largest relative gain per algorithm **after evaluating these same conditions**. It also uses that choice for every task and drift breakdown. These exploratory comparisons do not estimate performance on held-out seeds. The 120 screening batches are excluded. The 285 formal batches provide 5,820 evaluation curves, including all default records and AES candidates.

## Profiles

| Profile | Training seed | Drift seed | Segments | Evaluation interval | Weight |
|:--|--:|--:|--:|--:|--:|
| `five` | 42 | 0 | 5 | 10,000 steps | 25% |
| `ten` | 42 | 0 | 10 | 5,000 steps | 25% |
| `six` | 17 | 17 | 6 | 5,000 steps | 50% |

Each policy trains for 150,000 environment steps. HalfCheetah, Walker2d, Hopper, Ant and Humanoid each contribute one fifth. Abrupt, linear, periodic and mixed drift each contribute one quarter. The [drift generator](../driftlab/reference/drift.py) varies mass and friction during training and evaluation. The two training seeds receive equal total weight.

At each checkpoint, average the ten episode returns. Integrate these means over environment steps with the trapezoidal rule, including steps 0 and 150,000. Apply the profile weights and average over tasks and drift patterns. The reported gain is **100 × (mean AES AUC / mean default AUC − 1)**. The CSVs express AUC in millions. Individual rows with a nonpositive default AUC leave the percentage blank.

## Find a record

```bash
python -m benchmarks --trace ppo hc five abrupt
```

This reproduces the [homepage example](../README.md#one-run). Each line reports the step, two mean returns and AES coefficient. To follow the numbers manually, open [the evaluation CSV](data/ppo/five/hc.csv) and filter `drift` to `abrupt`.

| Policy | Batch | Method | Run in the [PPO manifest](data/ppo/manifest.json) |
|:--|:--|:--|:--|
| Default | `focus` | `fixed_0` | `focus_five_hc_ppo` |
| AES | `balance` | `px4` | `balance_five_hc_ppo` |

The `source` field in [pairs.csv](results/pairs.csv) is relative to this directory. Each file under `data/<algorithm>/<profile>/<task>.csv` stores the coefficient and ten individual returns at each step. The manifest stores the exact rule parameters, training settings, original row indices and SHA-256 digests of the source records. The [exporter](export.py) keeps the default and AES rows from the original batches.

[Train this pair](../docs/README.md#train-on-cuda) · [Check the integration code](score.py) · [Return to results](../README.md#results)
