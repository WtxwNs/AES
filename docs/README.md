# Using AES

[Home](../README.md) · [简体中文](README.zh-CN.md) · [Benchmark](../benchmarks/README.md) · [Training](#train-on-cuda) · [Code map](#code-map)

To check the reported AUC values, follow the [CPU quick start](../README.md#quick-start). To use AES in your own learner, run the following command from the repository root in a Python 3.12 environment.

```bash
python -m pip install -e .
```

## Use a schedule

[EntropySchedule](../driftlab/presets.py) is a stateful PyTorch module. Create one instance per learner on the same device as its training tensors. Call it once per gradient update. It returns a detached scalar **α** and keeps the moving averages for the next update.

| Learner | Preset | Inputs for each update | What changes α |
|:--|:--|:--|:--|
| [PPO](../driftlab/variants/explore.py) | `px4` | TD errors | Error magnitude and a decaying exploration term, scaled by action dimension |
| [SAC](../driftlab/variants/blend.py) | `mixs1` | TD errors, termination flags, log temperature | The natural termination rate controls the mix between a direct TD response and automatic temperature |
| [SQL](../driftlab/variants/values.py) | `qh11` | TD errors, termination flags | A gradual decay and a response to early terminations |
| [MEow](../driftlab/variants/feedback.py) | `mh13` | TD errors, termination flags | A square-root error term and a recovery level that depends on recent errors |

Use the actual action dimension of your environment. Supply one TD error per transition, or a tensor of shape `[batch, critics]` for multiple critics. The controller tracks the 90th percentile of absolute errors with fast and slow exponential averages. For off-policy algorithms, `terminated` is a boolean vector of length `batch`. Time-limit truncations do not count as natural terminations.

### PPO

The [PPO loss](../driftlab/ppo.py) uses the entropy of the transformed action distribution, summed across action dimensions. Pass the one-step TD error before applying the policy update.

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("ppo", action_dim=6)

def regularize(loss, entropy, td_errors):
    return loss - schedule(td_errors) * entropy.mean()
```

### SQL and MEow

Both use [termination feedback](../driftlab/variants/feedback.py). For MEow, construct the module with `"meow"` and the appropriate action dimension. The two algorithms use α in different value targets. See [DoubleSQL](../driftlab/variants/values.py) and [MEow.update](../driftlab/meow.py).

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("sql", action_dim=3)

def temperature(td_errors, terminated):
    return schedule(td_errors, terminated=terminated)
```

### SAC

Keep your optimizer's log temperature separate from the entropy coefficient used in the losses. The selected schedule initializes the automatic temperature at 0.57 and also varies the target entropy. Call `sac_target_entropy()` immediately after the schedule update.

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("sac", action_dim=6)

def temperatures(td_errors, terminated, log_alpha):
    alpha = schedule(td_errors, terminated=terminated, log_alpha=log_alpha)
    return alpha, schedule.sac_target_entropy()
```

The [SAC update](../driftlab/sac.py) applies the preset's `lr_factor` to the optimizer's change in log temperature and refreshes the effective coefficient after that step. Use the paired trainer below to reproduce the complete update.

### Save and resume

Save `schedule.state_dict()` alongside your learner and optimizer states. When resuming, construct the same algorithm and action dimension, then call `schedule.load_state_dict(saved_state)`. Pass `device="cuda"` at construction or move the whole module with `.to(device)`.

## Train on CUDA

Use Linux or WSL with a CUDA-capable GPU, a CUDA build of PyTorch, Python 3.12 and a C++17 compiler with OpenMP. The recorded runs used PyTorch 2.8.0 with CUDA 12.8, NumPy 2.3.2, Gymnasium 0.29.1 and MuJoCo 3.2.7. Run all commands from the repository root.

```bash
python -m pip install -e ".[train]" numpy==2.3.2
python -m driftlab.build
python -m benchmarks.train ppo hc five --quick
```

This runs a **5,000-step training example** for each policy on HalfCheetah. It uses abrupt drift, seed 73 and two evaluation episodes per point. Its purpose is to exercise the training and checkpoint paths. The [reported scores](../benchmarks/results/auc.csv) use 150,000 steps and ten episodes per point.

For a full matched pair, omit `--quick`. This command runs the PPO default and AES across all four drift patterns for one task and one profile.

```bash
python -m benchmarks.train ppo hc five
```

| Argument | Available values |
|:--|:--|
| Algorithm | `sac`, `ppo`, `sql`, `meow` |
| Task | `hc` HalfCheetah · `walker` Walker2d · `hopper` Hopper · `ant` Ant · `humanoid` Humanoid |
| Profile | [`five`, `ten`, `six`](../benchmarks/README.md#profiles) |
| Optional batch | `--batch balance` trains the six PPO candidates in that batch. Use the [batch index](../benchmarks/protocol.py) for other groups. |

Each policy or batch writes to its own directory under `runs/`. Existing run directories are protected from overwriting. Inspect `manifest.json` for settings, `curve.jsonl` for evaluations, `summary.json` for the integrated area, and `final.pt` for the model state. Batch size, hardware and library versions can affect training trajectories. The CPU command recomputes the published table from the recorded episodes.

## Code map

| Question | Source |
|:--|:--|
| Where does a training batch enter the scheduler? | [Public API](../driftlab/presets.py) · [TD statistics](../driftlab/control.py) |
| How does the environment change? | [Drift profiles](../driftlab/reference/drift.py) · [MuJoCo wrapper](../driftlab/world.py) · [Physics](../driftlab/physics.cpp) |
| How do the learners update? | [SAC](../driftlab/sac.py) · [PPO](../driftlab/ppo.py) · [SQL](../driftlab/sql.py) · [MEow](../driftlab/meow.py) |
| Which implementation runs in each batch? | [Training entry point](../benchmarks/train.py) · [Evaluation loop](../driftlab/run.py) |
| How are schedules compared? | [Protocol](../benchmarks/protocol.py) · [Integration and ranking](../benchmarks/score.py) |

After building the extension, install the test dependencies and run the checks.

```bash
python -m pip install -e ".[train,test]"
python -m pytest -q
```

[Back to the results](../README.md#results) · [Read the benchmark guide](../benchmarks/README.md)
