from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


SEEDS = (1, 2, 3, 4, 5)
ALGORITHMS = ("sac", "ppo", "sql", "meow")
PATTERNS = ("steady", "abrupt", "linear", "periodic", "mixed")
EVAL_INTERVAL = 10_000
EVAL_EPISODES = 10


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    steps: int
    num_envs: int = 1


# 训练预算按所有环境的交互总次数计算。论文未逐项公布预算，可根据实际环境微调。
# 并行环境数量需要整除评估间隔和每段漂移的步数。
TASKS = {
    task.name: task
    for task in (
        Task("NonStationaryMultiGoal-v0", "toy", 1_000_000),
        Task("Hopper-v4", "mujoco", 1_000_000),
        Task("HalfCheetah-v4", "mujoco", 1_000_000),
        Task("Walker2d-v4", "mujoco", 1_000_000),
        Task("Ant-v4", "mujoco", 1_000_000),
        Task("Humanoid-v4", "mujoco", 1_000_000),
        Task("Ant", "isaac", 10_000_000, 16),
        Task("Humanoid", "isaac", 10_000_000, 16),
        Task("Ingenuity", "isaac", 10_000_000, 16),
        Task("Anymal", "isaac", 10_000_000, 16),
        Task("AllegroHand", "isaac", 10_000_000, 16),
        Task("FrankaCabinet", "isaac", 10_000_000, 16),
    )
}


@dataclass(frozen=True)
class Drift:
    segments: int = 5
    goal_distance: float = 0.5
    goal_amplitude: float = 0.25
    mass: tuple[float, float] = (0.7, 1.3)
    friction: tuple[float, float] = (0.5, 1.5)
    gravity: tuple[float, float] = (0.8, 1.2)
    damping: tuple[float, float] = (0.7, 1.3)
    # 漂移序列独立于训练随机种子，所有算法共用。Mixed 中突变的权重可根据实际环境微调。
    seed: int = 0
    mixed_weight: float = 0.5


@dataclass(frozen=True)
class Entropy:
    rule: str = "sqrt"
    proxy: str = "quantile"
    quantile: float = 0.9
    beta: float = 0.95
    kappa: float = 1.0
    lower: float = 1e-4
    upper: float = 1.0
    clip: bool = True
    # 表 4 单独考察公式 (13) 的学习率耦合。主实验遵循附录 C 的固定优化器设置。
    coupled: bool = False
    # 公式 (272) 未指定截距和斜率，可根据实际环境的 TD 误差尺度微调。
    intercept: float = 1e-4
    slope: float = 1.0


@dataclass(frozen=True)
class OffPolicy:
    gamma: float = 0.99
    tau: float = 0.005
    capacity: int = 1_000_000
    warmup: int = 5_000
    batch_size: int = 256
    updates_per_step: int = 1
    critic_lr: float = 1e-3
    alpha: float = 0.2
    normalize_obs: bool = False


@dataclass(frozen=True)
class SAC(OffPolicy):
    actor_lr: float = 3e-4
    alpha_lr: float = 1e-3
    initial_alpha: float = 1.0
    policy_delay: int = 2
    width: int = 256
    log_std_min: float = -5.0
    log_std_max: float = 2.0


@dataclass(frozen=True)
class SQL(OffPolicy):
    # SQL 的粒子数量和固定温度采用开源实现的设置，可根据实际环境微调。
    alpha: float = 1.0
    actor_lr: float = 3e-4
    width: int = 256
    value_particles: int = 64
    kernel_particles: int = 16
    mean_particles: int = 64
    bandwidth_min: float = 1e-3


@dataclass(frozen=True)
class MEow(OffPolicy):
    flow_pairs: int = 2
    flow_width: int = 64
    shift_width: int = 256
    dropout: float = 0.1
    log_std_min: float = -5.0
    log_std_max: float = -0.3
    max_grad_norm: float = 30.0


@dataclass(frozen=True)
class PPO:
    alpha: float = 0.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    anneal_lr: bool = True
    width: int = 64
    rollout_steps: int = 1000
    minibatches: int = 10
    epochs: int = 10
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_obs: bool = True
    normalize_reward: bool = True


def parameters(task: Task, algorithm: str) -> SAC | PPO | SQL | MEow:
    # 算法参数由同一任务的所有变体共用，可根据实际环境微调。
    params = {"sac": SAC, "ppo": PPO, "sql": SQL, "meow": MEow}[algorithm]()
    if task.family == "toy" and algorithm == "meow":
        return replace(params, gamma=0.9, tau=0.0005, warmup=1000, alpha=2.5,
                       log_std_min=-2.0, log_std_max=1.0)
    if task.family != "isaac":
        return params
    if algorithm == "ppo":
        return replace(params, rollout_steps=125, minibatches=8, width=256)
    params = replace(params, warmup=100 * task.num_envs, normalize_obs=True)
    if algorithm == "sac":
        return replace(params, initial_alpha=0.1, alpha=0.1, critic_lr=3e-4,
                       alpha_lr=3e-4, policy_delay=1)
    if algorithm == "meow":
        return replace(params, alpha=0.1)
    return params


# 表 6 在 q=0.8 下改变平滑系数。表 7 使用表中列出的绝对裁剪区间。
QUANTILES = (0.5, 0.7, 0.8, 0.9, 0.95)
BETAS = (0.80, 0.90, 0.95, 0.98, 0.99)
BOUNDS = ((1e-5, 2.0), (1e-4, 1.0), (1e-5, 1.0), (1e-5, 0.5), (1e-4, 0.5))
VARIANTS = {
    "baseline": {},
    "aes": {},
    "fixed": {"rule": "fixed"},
    "coupled": {"coupled": True},
    "linear": {"rule": "linear"},
    "unclipped": {"coupled": True, "clip": False},
    "td_mean": {"coupled": True, "proxy": "td_mean"},
    "value_loss": {"coupled": True, "proxy": "value_loss"},
    "critic_drift": {"coupled": True, "proxy": "critic_drift"},
    **{f"q_{q}": {"quantile": q} for q in QUANTILES},
    **{f"ema_{b}": {"quantile": 0.8, "beta": b} for b in BETAS},
    **{f"clip_{lo}_{hi}": {"lower": lo, "upper": hi} for lo, hi in BOUNDS},
}
STUDIES = {
    "main": ("baseline", "aes"),
    "ablation": ("fixed", "coupled", "linear", "aes", "unclipped",
                 "td_mean", "value_loss", "critic_drift"),
    "quantile": tuple(f"q_{q}" for q in QUANTILES),
    "ema": tuple(f"ema_{b}" for b in BETAS),
    "clip": tuple(f"clip_{lo}_{hi}" for lo, hi in BOUNDS),
}


@dataclass(frozen=True)
class Run:
    task: Task
    algorithm: str
    pattern: str
    variant: str
    seed: int
    params: SAC | PPO | SQL | MEow
    entropy: Entropy
    drift: Drift = Drift()
    eval_interval: int = EVAL_INTERVAL
    eval_episodes: int = EVAL_EPISODES

    def directory(self, root: Path) -> Path:
        return (root / self.task.family / self.task.name / self.algorithm
                / self.variant / self.pattern / f"seed_{self.seed}")

    def require_matching_config(self, root: Path) -> None:
        directory = self.directory(root)
        with (directory / "config.json").open(encoding="utf-8") as stream:
            saved = json.load(stream)
        if json.dumps(saved, sort_keys=True) != json.dumps(asdict(self), sort_keys=True):
            raise ValueError(f"已有结果使用不同的实验参数 {directory}")


def make_run(task: str, algorithm: str, pattern: str, variant: str, seed: int) -> Run:
    spec = TASKS[task]
    params = parameters(spec, algorithm)
    schedule = Entropy(upper=0.1 if algorithm == "ppo" else 1.0)
    if variant == "baseline":
        schedule = replace(schedule, rule="automatic" if algorithm == "sac" else "fixed")
    else:
        schedule = replace(schedule, **VARIANTS[variant])
    return Run(spec, algorithm, pattern, variant, seed, params, schedule)
