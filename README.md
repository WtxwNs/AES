# Tracking Drift · Adaptive Entropy Scheduling (AES)

**English** · [简体中文](README.zh-CN.md)

Adaptive Entropy Scheduling (AES) adjusts the entropy coefficient during reinforcement learning to control how much the policy explores. At each gradient update, the shared schedules track the 90th percentile of absolute temporal-difference (TD) errors in the training batch. The scheduler uses training signals only. It has no access to evaluation returns or drift labels.

This repository contains a new set of *Tracking Drift* experiments with [SAC](driftlab/sac.py), [PPO](driftlab/ppo.py), [SQL](driftlab/sql.py) and [MEow](driftlab/meow.py) on five MuJoCo-v4 tasks and MultiGoal. These experiments did not cover Isaac Gym.

This repository is a retroactive reproduction. The original data and hyperparameter tuning details were lost, so the settings, environment and resources in the current reproduction differ from those reported in the paper. If you cite Tracking Drift or include its results in comparisons, you may use either the numbers in this repository or those reported in the paper. The numerical results from the current version are attached in this repository.

[Detailed results in Chinese](RESULTS.md) · [Held-out AUC](results/共用参数留出种子等权AUC.csv) · [All drift averages](results/漂移平均AUC总表.csv) · [Five MuJoCo tasks](results/五任务/AUC主表.csv) · [MultiGoal](results/multigoal_60k/AUC主表.csv)

## Recompute AUC on a CPU

Run these commands from the repository root with Python 3.12. NumPy is the only dependency for this step. The script reads episode returns from 361 batches in `runs/` and writes the recomputed tables to a separate directory.

```bash
python -m pip install numpy==2.3.2
python study.py --output .work/recalculated
```

Open `.work/recalculated/共用参数留出种子等权AUC.csv` and find the four rows where `环境` (condition) is `drift_mean`. AUC is the area under the evaluation return curve plotted against environment steps. Higher is better. The drift mean weights abrupt, linear, periodic and mixed drift equally. The steady condition is reported separately.

## Results on two held-out seeds

Each algorithm uses one `full_shared` configuration across HalfCheetah, Walker2d, Hopper, Ant and Humanoid. Both the AES schedule and the tuned baseline were selected without using training seeds 42 or 17. The values below are mean AUC across the five tasks, in millions. Each gain is relative to the tuned baseline shared across tasks.

- **SAC** reached 94.19 with AES and 88.79 with the tuned baseline, a **6.07%** gain.
- **PPO** reached 96.85 with AES and 89.41 with the tuned baseline, an **8.31%** gain.
- **SQL** reached 71.79 with AES and 71.70 with the tuned baseline, a **0.12%** gain.
- **MEow** reached 54.15 with AES and 41.71 with the tuned baseline, a **29.84%** gain.

Each seed contributes half the total weight. The five- and ten-segment runs with seed 42 each contribute 25%, and the six-segment run with seed 17 contributes 50%. The margin for SQL is small. It fell 0.20% below the shared tuned baseline in the [six-segment evaluation](results/六段独立验证/AUC主表.csv). The two seeds used different drift settings, so these results do not establish statistical significance.

The [five-task table](results/五任务/AUC主表.csv) and [MultiGoal table](results/multigoal_60k/AUC主表.csv) report scores on the data used for configuration selection. See [the results report](RESULTS.md) for the selection criteria, evaluation settings and limitations.

## Trace a score to its episode returns

For a concrete example, find the HalfCheetah SAC entry for `sac/damped_35`, abrupt drift and seed 1 in the [record index](results/五任务/主表原始记录索引.csv). The directory column (`目录`) points to [runs/hc_sac_damped](runs/hc_sac_damped). The zero-based policy index (`策略编号从零开始`) is **2**.

1. Check the seed, drift pattern and schedule in `rows[2]` of [manifest.json](runs/hc_sac_damped/manifest.json).
2. Each line of [curve.jsonl](runs/hc_sac_damped/curve.jsonl) represents one evaluation point. The ten episode returns and lengths are in `returns[2]` and `lengths[2]`. Read `controller[2]` using the manifest's `controller_columns`.
3. Compare the integrated return with `auc[2]` in [summary.json](runs/hc_sac_damped/summary.json).

## Find the right comparison

- **Configuration selection.** The [five-task configurations](results/五任务/主表增幅和参数.csv) list the schedules by algorithm and condition. Within each task, one configuration covers all five conditions. The [per-task table](results/五任务/主表逐任务.csv) identifies the default (`常规对照`) and tuned (`调优对照`) baselines. Use the [per-seed table](results/五任务/主表漂移逐种子.csv) to compare paired runs and the [learning curves](results/五任务/主表评估曲线.csv) to inspect mean return, cumulative AUC and the entropy coefficient.
- **Training seed 42.** Compare [task-specific configurations](results/独立种子/主表增幅.csv), [shared configurations](results/独立种子/共用参数增幅.csv) and [twice the drift frequency](results/加倍漂移频率/主表增幅.csv). The [feedback ablation and evaluation interval analysis](results/独立种子/两种频率AUC.csv) links back to [individual tasks and runs](results/独立种子/两种频率逐任务.csv).
- **Training seed 17.** [Post hoc joint selection](results/事后联合筛选/分条件AUC.csv) used seed 42. The [six-segment evaluation](results/六段独立验证/AUC主表.csv) compares those configurations with the shared schedules using a new training seed and a new sequence of abrupt changes. The [evaluation manifest](results/六段独立验证/参数和训练目录.csv) maps each method to a run directory.
- **Both held-out seeds.** [Per-task AUC](results/留出验证/逐任务AUC.csv) includes the original evaluation intervals and a common 10,000-step interval. In the [task sensitivity analysis](results/留出验证/积分间隔与任务敏感性.csv), `排除任务` (excluded task) equal to `无` means all five tasks are included. The [evaluation traces](results/留出验证/评估曲线与来源.csv) list returns, entropy coefficients, cumulative AUC and policy indices. Methods that selected the same policy share its record.

The tables under `results/五任务/` cover all five MuJoCo tasks. Similarly named tables directly under `results/` cover HalfCheetah, Walker2d and Hopper, with configurations selected separately. MultiGoal has its own tables under `results/multigoal_60k/`.

## Use AES in a training loop

The standalone scheduler needs PyTorch, `driftlab/__init__.py`, [aes.py](driftlab/aes.py), [control.py](driftlab/control.py) and [entropy_rules.json](results/entropy_rules.json). Create one scheduler per independent training run. Call it once per gradient update with the current batch of TD residuals.

```python
from driftlab.aes import AES

schedule = AES.from_results("full_shared", "sac", device="cpu")


def entropy_weight(td_errors, log_alpha):
    return schedule(td_errors, log_alpha).squeeze(0)
```

- Set `device` to the device of your input tensors, such as `"cuda"` for GPU training. The algorithm argument accepts `sac`, `ppo`, `sql` and `meow`.
- `full_shared` loads the shared schedules. The per-task selections in the five-task table are `full_halfcheetah_150k`, `full_walker2d_150k`, `full_hopper_transfer_150k`, `full_ant_150k` and `full_humanoid_150k`. MultiGoal uses `main_multigoal_60k`.
- Replace the `full_` prefix in a task name with `joint_` for post hoc joint selection. Use `peak_` for the highest mean drift AUC subject to winning all ten selection comparisons, or `mean_` for the highest mean drift AUC within each task. `history_shared` uses the ratio of recent to historical error for all four algorithms.
- For `schedule.rule.mode == "auto"`, pass SAC's current log temperature. Initialize the temperature to `schedule.rule.base`. The configuration specifies `temperature_lr` and the target entropy per action dimension in `entropy_per_action`. The optimizer updates the temperature. The scheduled coefficient enters the soft value target and policy loss. See [the SAC update](driftlab/sac.py) for the order of operations.
- If `schedule.survival` is true, call `schedule(td_errors, terminated=terminated)` with one Boolean per sample. Use `False` for a time-limit truncation alone. Other schedules with a fixed base coefficient take `schedule(td_errors)`.
- Set `learners` to run multiple independent schedules. The leading dimension indexes learners, followed by the batch and optional Q-network dimensions. The output contains one coefficient per learner. Save the statistics with `state_dict()` and restore them with `load_state_dict()` on a scheduler built from the same configuration.

## Inspect a run, retrain or verify weights

After installing the dependencies and building the simulator as described below, print a batch's training command and check its configuration. On Windows, run the commands in WSL Ubuntu or use `.\local.cmd` in place of `python` from PowerShell.

```bash
python -m driftlab.reproduce runs/hc_sac_damped
```

To train the entire batch again on CUDA, give it a fresh name. The command creates `runs/hc_sac_damped_copy/` and stops if that directory already exists.

```bash
python -m driftlab.reproduce runs/hc_sac_damped --train-as hc_sac_damped_copy
```

The repository includes configurations, raw evaluation returns, scheduler statistics and verification records. Final weights are stored separately on the training machines. Replaying an endpoint requires CUDA and the corresponding `runs/<batch>/final.pt`. The full weight audit requires checkpoints for every batch in the formal studies.

```bash
python -m driftlab.reproduce runs/hc_sac_damped --verify
python study.py --require-weights --output .work/with_weights
```

`study.py` checks interaction budgets, update counts, pairing, scheduler values, duplicate training configurations and file hashes. Use `--selection-only` for selection batches or `--studies-only` for selection and validation. By default the audit includes early exploratory runs. `--require-weights` also checks that the required checkpoints exist and match their hashes.

`--verify` replays the last evaluation in the environment and checks episode lengths, returns and scheduler state. Using the original device reduces floating-point differences. In a fresh directory containing the code and `results/locked/`, use `python confirm.py --train check_hc_sac` to train a configuration fixed before evaluation.

## Set up training on Linux or WSL

Install the Python 3.12 development headers and a C++17 compiler with OpenMP support. The build uses g++. Training also requires a driver compatible with CUDA 12.8. CPU tests use the CPU build of PyTorch with the remaining dependencies from `requirements-west.txt`.

```bash
mkdir -p .work/scratch
export TMPDIR="$PWD/.work/scratch"
export TEMP="$TMPDIR" TMP="$TMPDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-west.txt
python build.py
python -m pytest -q tests
```

The RTX PRO 6000 Blackwell Server Edition used PyTorch 2.8.0 and NumPy 2.3.2 from [requirements-west.txt](requirements-west.txt). The RTX 5090 Laptop used PyTorch 2.7.1 and NumPy 2.3.5 from [requirements-local.txt](requirements-local.txt). Both used Gymnasium 0.29.1 and MuJoCo 3.2.7. [requirements.txt](requirements.txt) records an earlier environment. Each manifest's `runtime` field gives the actual library versions and training source hashes.

## Training and selection protocol

1. The [task definitions](reference/config.py) and [drift schedules](reference/drift.py) specify how the environment changes. The main MuJoCo runs use 150,000 interactions per policy and evaluate every 10,000 steps. MultiGoal uses 60,000 interactions and evaluates every 1,000 steps. Evaluations include step zero and the endpoint. Each evaluation holds the physics or goal positions fixed for ten episodes with deterministic actions. The budget counts interactions across all parallel environments.
2. The [runner](driftlab/run.py) and [batched networks](driftlab/batch.py) keep parameters, optimizer state, experience and scheduler statistics separate for each policy. [world.py](driftlab/world.py) uses the [MuJoCo extension](driftlab/physics.cpp) for parallel simulation. [MultiGoal](driftlab/toy.py) runs on the GPU.
3. Average ten raw episode returns at each evaluation point and integrate with the trapezoidal rule over actual environment steps. Average seeds within each task, then tasks with equal weight. Per-task nAUC uses steady SAC on that task as the denominator. The five-task denominator is the mean of the five steady SAC scores. MultiGoal reports absolute AUC differences because returns are negative.
4. In [studies.json](studies.json), `runs` lists full drift comparisons, `anchor` identifies steady SAC, `stationary` lists other steady runs, `focused` lists targeted experiments and `joint` groups matching configurations across drift types. [compare.py](compare.py) checks training settings, networks, evaluation budgets, initial returns and drift trajectories.
5. For the five-task selection table, [five.py](five.py) excludes candidates with unequal initial drift returns or recorded differences before feedback begins. It ranks combinations by the number of drift types won, the number of tasks won on mean drift AUC, a steady-condition win, the smallest relative gain across those ten comparisons and finally mean drift AUC. Each comparison uses the better of the default and tuned baselines. Combinations reuse trained policies.
6. [confirm.py](confirm.py) records task-specific and shared configurations with their sources. [frequency.py](frequency.py) changes five segments to ten and evaluates every 5,000 steps. [paired.py](driftlab/paired.py) adds missing controls for the feedback ablation. Only new configurations require training. Aggregation checks signatures against `results/locked/`.
7. [budget.py](driftlab/budget.py) uses order statistics to estimate expected AUC with equal candidate counts. [transfer.py](driftlab/transfer.py) compares selection objectives. [joint.py](driftlab/joint.py) maximizes the smallest gain across the selection data and the two seed-42 settings. [challenge.py](driftlab/challenge.py) sets both training and drift seeds to 17, uses six 25,000-step segments and evaluates every 5,000 steps. All methods for a task and algorithm share a batch.
8. [validation.py](driftlab/validation.py) integrates the five-, ten- and six-segment traces separately, checks the equal weighting of seeds and excludes one task at a time. The common-interval analysis uses only evaluation points present in all three settings.

## Records and archives

Keep `results/locked/`, `results/verified/` and `results/initial/` for a full audit. They contain the configurations recorded before training, file and checkpoint verification records, and initial-condition checks. Use a separate output directory for a subset, for example `python study.py --selection-only --output .work/selection`.

Run names beginning with `check_` or `common_` refer to the five-segment seed-42 evaluation. `freq_` marks ten segments, `paired_` identifies matched controls with feedback disabled, and `peak_` and `dense_` cover additional selection objectives. `unseen_` marks the six-segment seed-17 evaluation. A policy can appear in several comparisons while counting only once as a training configuration.

[auc.csv](results/auc.csv) and [by_seed.csv](results/by_seed.csv) cover all retained batches and use each batch's own baseline. Use the individual study tables for cross-batch comparisons.

Run `python bundle.py` to create `AES_AUC.zip` with source code, documentation, environment specifications, tests, manifests, episode records, result tables and SHA-256 hashes. Run `python bundle.py --verify` to compare the archive with the current directory.
