# PPO and AES on Hopper-v4 under abrupt changes

The original Hopper training code, launch configuration and event logs are
unavailable. The paper specifies a schedule in Appendix C, Table 8. This
directory documents that schedule and a separate rolling-window reconstruction.
All records in [validation/hopper_window100](../../validation/hopper_window100)
come from new CPU runs. The historical values in Table 3 are included only as
references.

The first preprint (arXiv:2601.19624v1, p. 6) mentions a window or an EMA
for smoothing. It does not identify a Hopper window length. The settings
below for the rolling window and the handling of missed recoveries are
explicit choices for this reconstruction.

## What enters the PPO loss

The policy loss contains `-lambda * mean(entropy)`. The baseline uses zero.
The coefficient and the Gaussian policy's actual entropy are separate quantities.

| Choice | [Standard PPO](../../cleanrl/cleanrl/ppo_continuous_action.py) with AES | [Window experiment](train_hopper.py) |
|---|---|---|
| Residual | Rollout TD(0) target minus the current value on the optimizer minibatch | One-step TD error from the rollout policy and critic before optimization |
| Proxy | 90th percentile of absolute residuals per optimizer step | 90th percentile over the entire rollout, once per rollout |
| Smoothing | EMA with decay 0.95, then the mean of all EMA values | Mean of the latest 100 quantiles, using available history during warm-up |
| Scale and bounds | κ = 1, [0.0001, 0.1] | κ = 0.1, [0.001, 0.1] |
| Coefficient use | Recomputed on every optimizer minibatch | Held constant for all 320 optimizer steps on that rollout |

In both runs, training observations and rewards are normalized and clipped to
[-10, 10]. The value target includes the terminal observation's bootstrap at
time-limit truncations. True terminations have zero bootstrap. The scheduler
receives absolute one-step residuals without further normalization. GAE is
used for advantage estimation.

For the window experiment, let $q_i$ be the quantile from rollout $i$. Set
$m_i=\min(i,100)$ and compute

$$
s_i=\frac{1}{m_i}\sum_{j=i-m_i+1}^i q_j,\qquad
\lambda_i=\mathrm{clip}(0.1\sqrt{s_i},0.001,0.1).
$$

The window carries over across changes. Its mean already divides by the
number of included rollouts. Dividing it again by elapsed environment steps
would introduce an additional inverse-square-root decay. A full window spans
204,800 interactions, slightly longer than one 200,000-step regime. Each
incoming quantile then replaces only one percent of the window.

## Why clipping can dominate

For either smoother output $s$, the upper bound is active when
$s\ge (0.1/\kappa)^2$. At κ = 1 the threshold is 0.01. At κ = 0.1 it is 1.
Smoothing controls how far back the proxy looks. It provides no guarantee
that the proxy stays below the clipping threshold.

With the standard PPO entry point, seed 1 and a 100k-step budget, all
10,000 gradient updates hit 0.1. The pre-clipping values ranged from
0.39337 to 0.65344. With the paired window experiment, all 2,445 rollout
weights were inside the bounds, ranging from 0.01318 to 0.07591.

To isolate the effect of scale, we [replayed](../../validation/hopper_window100/replay.csv)
the same 2,445 recorded rollout quantiles from the five windowed AES runs
through both smoothers. Both rows use the rollout clock. This calculation
holds the policy trajectories fixed and only measures clipping.

| Proxy smoothing | Upper clips at κ = 1 | Upper clips at κ = 0.1 |
|---|---:|---:|
| EMA then cumulative mean | 2,445 / 2,445 | 0 / 2,445 |
| Most recent 100 rollouts | 2,445 / 2,445 | 0 / 2,445 |

For example, across the five runs the average rollout quantile rose from
0.02539 to 0.03283 around the change at 800k, while the average coefficient
rose from 0.01573 to 0.01591. The [local averages](../../validation/hopper_window100/responses.csv)
use 20k steps on each side and assign a rollout by its end step. A short
increase in the proxy can be strongly attenuated by the 100-rollout mean.

## Training and changes

The paired runs use seeds 1–5 with one environment per run and 1,000,000
interactions per seed and method. Each pair shares initialization, sampling
seeds, evaluation starts and the change sequence. The networks and wrappers
come from this repository's CleanRL implementation at revision `44db8ef`.
There are 488 full rollouts of 2,048 steps and a final rollout of 576.
Each rollout uses 10 epochs and 32 minibatches per epoch. Adam uses a
linearly annealed learning rate starting at 0.0003, epsilon 0.00001 and a
gradient norm limit of 0.5. The discount is 0.99, GAE parameter 0.95, policy
and value clipping 0.2, and value loss weight 0.5.

After 200k, 400k, 600k and 800k interactions, the
[MuJoCo wrapper](../../cleanrl/cleanrl/nonstationary.py) sets body mass
relative to the original model using factors 1.007093, 0.856967, 0.751390 and
1.265834. All six initial `dof_frictionloss` entries in this Hopper model
are zero and remain zero after multiplication. Training and evaluation see
the same parameter changes.

## Measuring recovery

Evaluation averages 10 deterministic episodes with seeds 0–9, training
observation statistics and raw undiscounted return. The window experiment
evaluates at initialization and after the first completed rollout update at
or beyond each 10k target, including the endpoint. Use `step` for timing.
For example, the first evaluation after the 200k change is at 200,704.
Its delay is 704 steps. The standard PPO entry point evaluates on the exact
interaction grid, before a coincident policy update.

Equation (35) sums delays to first recovery and divides by the run length.
The paper leaves the measurement of the pre-change level and the handling
of missed recoveries underspecified. We compute both thresholds below on
the **same** evaluation logs.

- **W = 1** uses the last pre-change evaluation. The first subsequent
  evaluation at or above it counts as recovery.
- **W = 10** uses the mean of the last 10 pre-change evaluations. After
  the change, average only the latest 10 evaluations in the new regime,
  using all available ones until there are 10. The first evaluation can
  qualify. Consecutive threshold crossings are never required.

Observation stops just before the next change, or at the training endpoint
for the last change. A missing crossing has blank `delay` and `recovered=0`.
For `recovery_pct`, we count the full 200k observation window in this case,
sum all four delays per seed, divide by 1M and report the mean percentage
across five seeds. This estimates time spent waiting within each window.
The true time to eventual recovery is unknown for censored events.
`successful_only_pct` uses the same denominator and adds only observed
delays. Each missed event therefore separates the two summaries by exactly
four percentage points. The existing [paper metrics](../../cleanrl/aestd_metrics.py)
retain an undefined seed statistic whenever any crossing is missing.

### Observed recovery on the five paired seeds

| Threshold | Method | Recovered | Capped time | Observed delays only / full budget |
|---|---|---:|---:|---:|
| W = 1 | PPO | 16 / 20 | 20.25% | 4.25% |
| W = 1 | PPO + windowed AES | 18 / 20 | 17.52% | 9.52% |
| W = 10 | PPO | 16 / 20 | 20.00% | 4.00% |
| W = 10 | PPO + windowed AES | 13 / 20 | 31.41% | 3.41% |

At the 800k change, three of five AES runs crossed the single-evaluation
threshold and none crossed the smoothed threshold. The ranking changes
with the recovery rule. Neither comparison reproduces Table 3. The
time-average evaluation return was 2,381 for PPO and 2,054 for windowed AES.
See the [per-event records](../../validation/hopper_window100/events.csv),
[seed summaries](../../validation/hopper_window100/seed_metrics.csv) and
[aggregate results](../../validation/hopper_window100/summary.csv).

![Hopper coefficient, policy entropy, return and paired recovery times](../../validation/hopper_window100/Hopper_AES.png)

## Recompute from logs

From the repository root, use Python 3.12. Only NumPy 1.26.4 is needed to
recompute the CSV files. The remaining dependencies support training,
evaluation and plotting.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/hopper/requirements.txt
export PYTHONPATH="$PWD/cleanrl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m zipfile -e validation/hopper_window100/logs.zip runs_measured
python experiments/hopper/measure.py --root runs_measured --output runs_metrics
python experiments/hopper/plot_hopper.py --root runs_measured --metrics runs_metrics --output runs_figures
```

In PowerShell, replace the two export commands with

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) "cleanrl"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
```

The archive contains `run.json`, `rollouts.csv` and `evaluations.csv` for
each paired run, plus `default/` with the separate minibatch diagnostic.
For the baseline, `unclipped` records the window calculation for inspection
and `lambda` records the actual zero weight. The analysis checks matching
initial returns and proxies, full evaluation grids, window arithmetic, and
the drift sequence. To check all exported metrics and the default trace,
run `python -m unittest discover -s tests -p test_hopper_window.py`.

## Run the experiments

Use fresh output directories. The paired runner saves weights with observation
statistics. The verifier reloads these checkpoints, independently evaluates
the final policies and checks the first-crossing times.

```bash
python experiments/hopper/train_hopper.py --root runs_hopper --workers 5
python experiments/hopper/measure.py --root runs_hopper --output runs_hopper_metrics
python experiments/hopper/verify_runs.py --root runs_hopper
```

To record the standard PPO scheduler at each gradient update, run

```bash
python cleanrl/cleanrl/ppo_continuous_action.py --env-id Hopper-v4 --use-nonstationary-env --drift-pattern abrupt --use-aes --log-aes-updates --no-cuda --seed 1 --total-timesteps 100000 --num-steps 1000 --num-minibatches 10 --update-epochs 10 --description runs_hopper_default
```

`aes_updates.csv` separates the environment step from the optimizer update
and records the EMA, its cumulative mean and the coefficient before and after
clipping. The shorter run checks clipping. Its change times scale with its
own horizon and it does not enter the paired recovery comparison.
