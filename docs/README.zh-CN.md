# 使用 AES

[中文首页](../README.zh-CN.md) · [English](README.md) · [实验说明](../benchmarks/README.zh-CN.md) · [训练步骤](#使用-cuda-训练) · [代码索引](#代码索引)

复算表中的 AUC 请参阅 [CPU 快速开始](../README.zh-CN.md#快速开始)。在自己的学习器中使用 AES 时，请使用 Python 3.12 环境，在仓库根目录执行安装命令。

```bash
python -m pip install -e .
```

## 使用调度器

[EntropySchedule](../driftlab/presets.py) 是一个保存内部状态的 PyTorch 模块。每个学习器创建一个实例，实例与训练张量使用相同设备。每次梯度更新调用一次，返回无需梯度的标量 **α**，同时保留下一次更新所需的移动平均值。

| 算法 | 调度参数 | 每次更新的输入 | 影响 α 的因素 |
|:--|:--|:--|:--|
| [PPO](../driftlab/variants/explore.py) | `px4` | TD 误差 | 误差大小与逐渐衰减的探索项，按动作维度调整尺度 |
| [SAC](../driftlab/variants/blend.py) | `mixs1` | TD 误差、自然终止标志、对数温度 | 自然终止频率决定自动温度和 TD 误差反馈各自的权重 |
| [SQL](../driftlab/variants/values.py) | `qh11` | TD 误差、自然终止标志 | 随训练进度逐渐衰减，并根据提前终止频率调整 |
| [MEow](../driftlab/variants/feedback.py) | `mh13` | TD 误差、自然终止标志 | 误差平方根项与近期误差决定的探索恢复水平 |

请传入环境的实际动作维度。每条转移对应一个 TD 误差，使用多个价值网络时，张量形状为 `[batch, critics]`。调度器计算绝对误差的第 90 百分位数，并维护两个不同时间尺度的指数移动平均值。离策略算法还需要长度为 `batch` 的布尔向量 `terminated`。达到时间上限产生的截断不计入自然终止。

### PPO

[PPO 损失函数](../driftlab/ppo.py) 使用动作变换后的策略熵，沿动作维度求和。更新策略之前，传入单步 TD 误差。

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("ppo", action_dim=6)

def regularize(loss, entropy, td_errors):
    return loss - schedule(td_errors) * entropy.mean()
```

### SQL 与 MEow

两者都使用[自然终止反馈](../driftlab/variants/feedback.py)。使用 MEow 时，将算法名称改为 `"meow"` 并设置对应的动作维度。两种算法在计算价值目标时使用 α 的方式不同，详见 [DoubleSQL](../driftlab/variants/values.py) 和 [MEow.update](../driftlab/meow.py)。

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("sql", action_dim=3)

def temperature(td_errors, terminated):
    return schedule(td_errors, terminated=terminated)
```

### SAC

分别维护优化器使用的对数温度和损失函数使用的熵系数。当前调度将自动温度初始化为 0.57，同时调整目标熵。每次更新调度器之后，调用 `sac_target_entropy()` 获取目标熵。

```python
from driftlab.presets import EntropySchedule

schedule = EntropySchedule("sac", action_dim=6)

def temperatures(td_errors, terminated, log_alpha):
    alpha = schedule(td_errors, terminated=terminated, log_alpha=log_alpha)
    return alpha, schedule.sac_target_entropy()
```

[SAC 更新过程](../driftlab/sac.py) 使用 `lr_factor` 调整优化器产生的对数温度变化量，随后更新实际的熵系数。复现完整的更新过程时，可以直接使用下一节的配对训练命令。

### 保存与恢复

保存学习器和优化器状态时，同时保存 `schedule.state_dict()`。恢复时使用相同的算法和动作维度创建实例，再调用 `schedule.load_state_dict(saved_state)`。可以在创建实例时指定 `device="cuda"`，也可以使用 `.to(device)` 移动整个模块。

## 使用 CUDA 训练

使用 Linux 或 WSL、支持 CUDA 的 GPU、CUDA 版本的 PyTorch、Python 3.12，以及支持 OpenMP 的 C++17 编译器。正式实验使用 PyTorch 2.8.0、CUDA 12.8、NumPy 2.3.2、Gymnasium 0.29.1 和 MuJoCo 3.2.7。请在仓库根目录执行命令。

```bash
python -m pip install -e ".[train]" numpy==2.3.2
python -m driftlab.build
python -m benchmarks.train ppo hc five --quick
```

该示例在 HalfCheetah 上分别训练两种策略，每种策略训练 **5,000 步**，使用突变漂移、训练种子 73 和每次评估两个回合的设置，用于验证训练与权重保存流程。[正式实验](../benchmarks/results/auc.csv)使用 15 万步，每次评估十个回合。

省略 `--quick` 即可在指定任务和分段设置下，完整训练四种漂移环境中的 PPO 默认基线和 AES。

```bash
python -m benchmarks.train ppo hc five
```

| 参数 | 可选值 |
|:--|:--|
| 算法 | `sac`、`ppo`、`sql`、`meow` |
| 任务 | `hc` HalfCheetah · `walker` Walker2d · `hopper` Hopper · `ant` Ant · `humanoid` Humanoid |
| 分段设置 | [`five`、`ten`、`six`](../benchmarks/README.zh-CN.md#分段设置) |
| 指定批次 | `--batch balance` 训练该批次中的六种 PPO 调度。其他批次参见[批次索引](../benchmarks/protocol.py)。 |

每个策略或批次使用 `runs/` 下的独立目录。程序会保留已经存在的实验目录。`manifest.json` 记录训练设置，`curve.jsonl` 保存逐次评估结果，`summary.json` 提供积分值，`final.pt` 保存模型状态。并行批次大小、硬件和依赖版本都可能影响重新训练的轨迹。CPU 复算命令直接使用已记录的评估回报。

## 代码索引

| 查阅内容 | 代码位置 |
|:--|:--|
| 调度器怎样使用一个训练批次 | [调用接口](../driftlab/presets.py) · [TD 误差统计](../driftlab/control.py) |
| 环境如何发生变化 | [漂移实现](../driftlab/reference/drift.py) · [MuJoCo 环境](../driftlab/world.py) · [物理模拟](../driftlab/physics.cpp) |
| 各算法如何更新 | [SAC](../driftlab/sac.py) · [PPO](../driftlab/ppo.py) · [SQL](../driftlab/sql.py) · [MEow](../driftlab/meow.py) |
| 每个批次使用哪个实现 | [训练入口](../benchmarks/train.py) · [评估过程](../driftlab/run.py) |
| 如何比较熵系数调度 | [实验设置](../benchmarks/protocol.py) · [积分与排名](../benchmarks/score.py) |

编译扩展后，安装测试依赖并运行检查。

```bash
python -m pip install -e ".[train,test]"
python -m pytest -q
```

[返回实验结果](../README.zh-CN.md#实验结果) · [查看实验说明](../benchmarks/README.zh-CN.md)
