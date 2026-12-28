# Tracking Drift · 自适应熵系数调度（AES）

[English](README.md) · **简体中文**

AES 在强化学习训练中根据近期的预测误差调整熵系数，用它控制策略的探索强度。五个任务共用的调度器在每次梯度更新时计算绝对时序差分（TD）误差的第 90 百分位数，跟踪它随时间的变化。调度器只读取训练信号，评估回报和漂移类型均不参与调度。

本仓库提供 *Tracking Drift* 的一组新实验，覆盖 [SAC](driftlab/sac.py)、[PPO](driftlab/ppo.py)、[SQL](driftlab/sql.py) 和 [MEow](driftlab/meow.py)。实验环境包括五个 MuJoCo-v4 任务和 MultiGoal。本次实验未运行 Isaac Gym。

这个仓库是事后复现。原始数据和调参细节已经遗失，现在的复现版本与论文记载的设置、环境、资源均有不同。如果您希望参考 Tracking Drift 或将它的结果纳入比较，使用仓库中的数值或论文中的数值均可。当前版本的数值结果已附在仓库中。

[结果说明](RESULTS.md) · [两个留出种子的共用参数 AUC](results/共用参数留出种子等权AUC.csv) · [漂移平均 AUC 总表](results/漂移平均AUC总表.csv) · [五个 MuJoCo 任务](results/五任务/AUC主表.csv) · [MultiGoal](results/multigoal_60k/AUC主表.csv)

## 在 CPU 上复算 AUC

在仓库根目录使用 Python 3.12 和 NumPy 运行以下命令。复算使用 CPU，读取 `runs/` 中 361 个批次的逐回合回报，并将计算结果写到独立目录。

```bash
python -m pip install numpy==2.3.2
python study.py --output .work/recalculated
```

复算后打开 `.work/recalculated/共用参数留出种子等权AUC.csv`，查看 `环境` 为 `drift_mean` 的四行。AUC 是评估回报随交互步数的曲线下面积，数值越大越好。`drift_mean` 等权平均突变、线性、周期和混合四种漂移，稳态单独报告。

## 两个留出种子上的结果

在 HalfCheetah、Walker2d、Hopper、Ant 和 Humanoid 上，每种算法共用一套 `full_shared` 参数。调度和对照的选参都未使用训练种子 42 或 17。下列数值为五个任务的平均 AUC，单位为百万，增幅相对同样跨任务共用参数的调优对照计算。

- **SAC** 的 AES 为 94.19，调优对照为 88.79，提高 **6.07%**。
- **PPO** 的 AES 为 96.85，调优对照为 89.41，提高 **8.31%**。
- **SQL** 的 AES 为 71.79，调优对照为 71.70，提高 **0.12%**。
- **MEow** 的 AES 为 54.15，调优对照为 41.71，提高 **29.84%**。

两个种子各占一半。种子 42 的五段和十段实验各占总权重的 25%，种子 17 的六段实验占 50%。SQL 的优势很小，在[六段独立验证](results/六段独立验证/AUC主表.csv)中低于共用调优对照 0.20%。两组实验的漂移设置不同，仅凭两个种子无法判断统计显著性。

[五任务主表](results/五任务/AUC主表.csv) 和 [MultiGoal 主表](results/multigoal_60k/AUC主表.csv) 报告各自选参数据上的表现。不同选参方式、验证范围与局限见 [实验结果](RESULTS.md)。

## 如何从表格找到原始回报

以 HalfCheetah 的 SAC 为例。在[原始记录索引](results/五任务/主表原始记录索引.csv)中查找 `sac/damped_35`、`abrupt`、种子 1，对应目录为 [runs/hc_sac_damped](runs/hc_sac_damped)，策略编号为 **2**，从零开始计数。

1. 在 [manifest.json](runs/hc_sac_damped/manifest.json) 中查看 `rows[2]`，确认种子、漂移类型和调度参数。
2. [curve.jsonl](runs/hc_sac_damped/curve.jsonl) 每行记录一个评估时点。`returns[2]` 和 `lengths[2]` 分别保存 10 个回合的回报和长度。`controller[2]` 的各列含义见清单中的 `controller_columns`。
3. 在 [summary.json](runs/hc_sac_damped/summary.json) 中查看 `auc[2]`，即可核对这条策略全程的 AUC。

## 如何选择结果表

- 在 [五任务主表增幅和参数](results/五任务/主表增幅和参数.csv) 中按算法及环境查找调度器。五种条件中的每一列使用相同的任务内配置。`drift_mean` 只计算突变、线性、周期和混合。
- [逐任务结果](results/五任务/主表逐任务.csv) 给出实际使用的两类对照。[逐种子结果](results/五任务/主表漂移逐种子.csv) 可用于核对配对差值。[评估曲线](results/五任务/主表评估曲线.csv) 给出每个时间点的原始回报均值、累计 AUC 和熵系数。
- [独立种子](results/独立种子/主表增幅.csv)、[共用参数](results/独立种子/共用参数增幅.csv) 和 [加倍漂移频率](results/加倍漂移频率/主表增幅.csv) 均使用训练种子 42。[反馈消融和统一评估间隔复算](results/独立种子/两种频率AUC.csv) 的每个数值可以追溯至 [逐任务目录](results/独立种子/两种频率逐任务.csv)。
- [联合筛选](results/事后联合筛选/分条件AUC.csv) 将种子 42 纳入选参。[六段独立验证](results/六段独立验证/AUC主表.csv) 使用新的训练种子与突变序列，比较联合筛选和跨任务共用两套参数。训练目录和具体标签见 [验证参数](results/六段独立验证/参数和训练目录.csv)。
- [逐任务 AUC](results/留出验证/逐任务AUC.csv) 同时给出原始评估间隔和统一为每 10,000 步积分的结果。[任务敏感性](results/留出验证/积分间隔与任务敏感性.csv) 中的“排除任务”取“无”时包含全部五个任务。[评估曲线与来源](results/留出验证/评估曲线与来源.csv) 记录两个种子每个时间点的回报、熵系数、积分与策略编号。不同对照选中同一策略时复用同一条记录。
- `results/五任务/` 覆盖 HalfCheetah、Walker2d、Hopper、Ant 和 Humanoid。`results/` 根目录的同名主表保留前三个任务的独立筛选，两套表格的参数选择可能不同。`results/multigoal_60k/` 单独统计 MultiGoal。

## 在模型中使用 AES

单独使用调度器需要 PyTorch、`driftlab/__init__.py`、[aes.py](driftlab/aes.py)、[control.py](driftlab/control.py) 和 [entropy_rules.json](results/entropy_rules.json)。每条独立训练轨迹初始化一次调度器，每次梯度更新传入当前训练批次的 TD 残差。

```python
from driftlab.aes import AES

schedule = AES.from_results("full_shared", "sac", device="cpu")


def entropy_weight(td_errors, log_alpha):
    return schedule(td_errors, log_alpha).squeeze(0)
```

- 在 GPU 上训练时将 `device` 设置为输入张量所在的设备，例如 `"cuda"`。第二个参数可以选用 `sac`、`ppo`、`sql` 或 `meow`。
- `full_shared` 读取五个任务共用的配置。五任务主表中的各任务配置为 `full_halfcheetah_150k`、`full_walker2d_150k`、`full_hopper_transfer_150k`、`full_ant_150k` 和 `full_humanoid_150k`。MultiGoal 使用 `main_multigoal_60k`。
- 将上述五个任务名中的 `full_` 换为 `joint_` 读取事后联合筛选的配置。使用 `peak_` 读取选参集上十项比较均领先的最高漂移均值配置，`mean_` 读取各任务内漂移均值最高的配置。使用 `history_shared` 读取四种算法都采用历史误差比的共用配置。
- `schedule.rule.mode == "auto"` 时需要传入 SAC 的当前对数温度。温度优化器的初始温度为 `schedule.rule.base`，参数记录中的 `temperature_lr` 和 `entropy_per_action` 分别给出有效温度学习率和每个动作维度的目标熵。自动温度由优化器更新，调度后的系数用于软价值目标和策略损失。完整更新顺序见 [sac.py](driftlab/sac.py)。
- 当 `schedule.survival` 为真时调用 `schedule(td_errors, terminated=terminated)`。每个样本传入一个表示自然终止的布尔值，仅达到回合时间上限时传入 `False`。其余固定基础系数的调度直接调用 `schedule(td_errors)`。
- 多个独立学习器通过 `learners` 指定数量。残差首个维度为学习器数量，其后为批次大小及可选的 Q 网络维度。输出向量中每个学习器对应一个系数。输入和调度器使用相同设备。用 `state_dict()` 保存统计量，恢复时按原配置构建调度器并调用 `load_state_dict()`。

## 核验配置与权重

在 Linux 或 WSL 中按下节步骤安装依赖并编译仿真模块后，可核对指定批次并打印完整训练命令。Windows 用户可在 WSL Ubuntu 中直接执行以下命令，也可从 PowerShell 通过 `.\local.cmd` 调用 WSL 中的 Python。

```bash
python -m driftlab.reproduce runs/hc_sac_damped
```

使用 CUDA 重新训练整个批次时，指定一个尚未使用的批次名。训练程序会创建 `runs/hc_sac_damped_copy/`，目录已存在时会终止。

```bash
python -m driftlab.reproduce runs/hc_sac_damped --train-as hc_sac_damped_copy
```

仓库包含训练配置、原始评估回报、调度统计量和核验记录。最终权重单独保存在实验机器上。具备相应的 `runs/<批次名>/final.pt` 和 CUDA 设备后，可重放终点评估。完整权重检查需要全部正式批次的权重。

```bash
python -m driftlab.reproduce runs/hc_sac_damped --verify
python study.py --require-weights --output .work/with_weights
```

`study.py` 从逐回合记录复算 AUC，检查交互预算、更新次数、配对、调度器数值、重复训练和文件摘要。`--selection-only` 限于选参批次，`--studies-only` 包括选参与验证批次。默认还统计早期探索批次。`--require-weights` 要求每个正式批次的 `final.pt` 均存在且摘要一致。

`--verify` 在真实环境中使用训练完成的策略重新评估最后一个时间点，逐回合比较长度、回报并检查调度状态。使用原训练设备可减少浮点计算顺序变化带来的差异。首次训练固定配置可在只有代码和 `results/locked/` 的新目录执行 `python confirm.py --train check_hc_sac`。

## 在 Linux 或 WSL 建立训练环境

安装 Python 3.12 开发头文件及支持 C++17、OpenMP 的 g++。训练还需要兼容 CUDA 12.8 的驱动。纯 CPU 测试使用 CPU 版 PyTorch，其余依赖按 `requirements-west.txt` 安装。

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

RTX PRO 6000 Blackwell Server Edition 使用 [requirements-west.txt](requirements-west.txt) 中的 PyTorch 2.8.0 和 NumPy 2.3.2。RTX 5090 Laptop 使用 [requirements-local.txt](requirements-local.txt) 中的 PyTorch 2.7.1 和 NumPy 2.3.5。两者均使用 Gymnasium 0.29.1 与 MuJoCo 3.2.7。较早的环境见 [requirements.txt](requirements.txt)。各批次实际使用的版本与训练源文件摘要见 `manifest.json` 的 `runtime`。

## 训练与选参

1. [环境配置](reference/config.py) 和 [漂移轨迹](reference/drift.py) 沿用原项目的定义。MuJoCo 每条策略与环境交互 150,000 步，每 10,000 步评估 10 个回合，包含零步和终点。MultiGoal 每条策略交互 60,000 步，每 1,000 步评估 10 个回合。并行环境的交互总数计入预算。每个评估点固定当前物理参数或目标位置，使用确定性动作。
2. [训练入口](driftlab/run.py) 和 [并行网络](driftlab/batch.py) 为每条策略分别保存网络参数、优化器状态、经验和调度统计量。[MuJoCo](driftlab/physics.cpp) 通过 [world.py](driftlab/world.py) 并行仿真。[MultiGoal](driftlab/toy.py) 在 GPU 上执行。算法实现见 [SAC](driftlab/sac.py)、[PPO](driftlab/ppo.py)、[SQL](driftlab/sql.py) 和 [MEow](driftlab/meow.py)。
3. 每个时间点取 10 个回合的原始回报均值，再按实际交互步数进行梯形积分。每个任务内等权平均种子，之后等权平均任务。四种漂移权重相同。每个任务的稳态 SAC 是其 nAUC 分母，五任务 nAUC 分母为五个稳态 SAC 的均值。MultiGoal 的回报为负，直接报告原始 AUC 差值。
4. [studies.json](studies.json) 中的 `runs`、`anchor`、`stationary`、`focused` 和 `joint` 分别指定完整漂移比较、稳态 SAC 所在批次、其他稳态批次、专项实验及相同配置跨漂移合并的批次。[compare.py](compare.py) 检查每种算法的网络与训练设置、评估预算、初始回报和漂移轨迹。
5. [five.py](five.py) 排除漂移初始评估回报有差异及记录到反馈启用前存在差异的候选。每个算法依次最大化四种漂移中领先的种类数、四种漂移均值领先的任务数、稳态是否领先、十项比较的最小相对增幅和整体漂移均值。每项均与常规和调优对照中表现较好的一方比较。组合数由候选数量相乘得到，各组合复用已训练的策略。
6. [confirm.py](confirm.py) 记录逐任务和跨任务参数、训练配置与来源。[frequency.py](frequency.py) 将漂移从五段改为十段，评估间隔缩短为 5,000 步。[paired.py](driftlab/paired.py) 补齐反馈消融中缺少的对照。只有尚未训练的配置进入新批次。汇总时逐个检查 `results/locked/` 中的签名。
7. [budget.py](driftlab/budget.py) 根据次序统计量计算相同候选数量下的预期 AUC。[transfer.py](driftlab/transfer.py) 比较不同选参目标下的验证表现。[joint.py](driftlab/joint.py) 使用原选参数据和种子 42 的五段、十段数据，筛选三个场景中最小相对增幅最高的固定组合。[challenge.py](driftlab/challenge.py) 将训练种子和漂移序列种子均设为 17，分成六段，每段 25,000 步，四种漂移均每 5,000 步评估一次。每个任务和算法的所有方法在同一个批次完成验证。
8. [validation.py](driftlab/validation.py) 从训练目录逐条读取共用调度、两种调优对照、常规对照与关闭反馈配置的评估回报。对五段、十段和六段分别积分后，核对按种子等权的结果，逐个排除任务检查敏感性。统一间隔时只使用所有场景都有的评估时间点。

## 结果目录和参数记录

运行完整复算时保留 `results/locked/`、`results/verified/` 和 `results/initial/`。它们分别用于读取训练前保存的参数、检查原始记录及权重、核验并行批次之间的初始条件。仅复算其中一部分时建议指定单独的输出目录，如 `python study.py --selection-only --output .work/selection`。

训练清单中的 `check_` 和 `common_` 对应种子 42 的五段验证，`freq_` 对应十段，`paired_` 对应匹配的关闭反馈对照。`peak_` 和 `dense_` 记录补充选参方式所需的五段和十段验证。`unseen_` 使用种子 17 的六段设置。重复使用的策略可以在多个比较中出现，训练配置摘要只计一次。

## 实验记录与压缩包

[auc.csv](results/auc.csv) 与 [by_seed.csv](results/by_seed.csv) 覆盖保留的所有批次，内部对照取自各自清单。跨批次比较使用各研究目录中的结果表。

运行 `python bundle.py` 生成 `AES_AUC.zip`，其中包含核心代码、中英文说明、环境配置、测试、训练清单、逐回合记录、结果表和 SHA-256 摘要。运行 `python bundle.py --verify` 可将压缩包逐文件与当前目录核对。
