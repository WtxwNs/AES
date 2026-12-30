import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch

from .batch import Graph, Replay, Streams
from .control import SAC_RULES, design
from .sac import SAC
from .sql import SQL, SQL_RULES
from .meow import MEow, MEOW_RULES
from .ppo import PPO, PPO_RULES, train_ppo
from .world import World
from .toy import Toy, train_toy


@dataclass
class Config:
    name: str
    algo: str
    task: str
    steps: int
    seeds: list[int]
    patterns: list[str]
    labels: list[str]
    every: int
    episodes: int
    workers: int
    copies: int
    warmup: int
    capacity: int
    batch: int
    width: int
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    gamma: float
    tau: float
    drift_seed: int
    eager: bool
    particles: int
    kernel: int
    rollout: int
    epochs: int
    minibatches: int
    ppo_log_std: float
    reward_scale: float
    obs_scale: float
    control: str
    segments: int = 5


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--algo", default="sac")
    parser.add_argument("--task", default="HalfCheetah-v4")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102])
    parser.add_argument("--patterns", nargs="+", default=["abrupt"])
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--every", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--actor-lr", type=float, default=.0003)
    parser.add_argument("--critic-lr", type=float, default=.001)
    parser.add_argument("--alpha-lr", type=float, default=.001)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--tau", type=float, default=.005)
    parser.add_argument("--drift-seed", type=int, default=0)
    parser.add_argument("--segments", type=int, default=5)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--kernel", type=int, default=8)
    parser.add_argument("--rollout", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--ppo-log-std", type=float, default=-.5)
    parser.add_argument("--reward-scale", type=float, default=1.)
    parser.add_argument("--obs-scale", type=float, default=1.)
    parser.add_argument("--control", default="")
    cfg = Config(**vars(parser.parse_args(argv)))
    if cfg.name in ("", ".", "..") or Path(cfg.name).name != cfg.name:
        raise ValueError("训练名称需要是单独的目录名")
    if cfg.algo not in MODELS:
        raise ValueError("未知算法")
    if min(cfg.workers, cfg.copies, cfg.capacity, cfg.width, cfg.rollout, cfg.epochs, cfg.minibatches,
           cfg.particles, cfg.kernel-1) <= 0:
        raise ValueError("网络、环境、更新批次或粒子数量超出范围")
    if not 0 < cfg.gamma <= 1 or not 0 < cfg.tau <= 1 or min(
            cfg.critic_lr, cfg.actor_lr, cfg.alpha_lr) <= 0:
        raise ValueError("折扣率、目标网络更新系数或学习率超出范围")
    if not (cfg.steps > cfg.warmup >= 0 and cfg.every > 0 and cfg.episodes > 0 and cfg.batch > 1):
        raise ValueError("训练或评估参数超出范围")
    if cfg.segments <= 0 or cfg.steps%cfg.every or cfg.steps%(cfg.segments*cfg.copies) or any(
            t%cfg.copies for t in (cfg.warmup, cfg.every, cfg.capacity)):
        raise ValueError("训练与评估步数需要满足整除关系")
    if cfg.reward_scale <= 0 or cfg.obs_scale <= 0:
        raise ValueError("训练使用的比例必须为正数")
    if cfg.algo == "ppo" and (cfg.reward_scale != 1. or cfg.obs_scale != 1.):
        raise ValueError("PPO 自带观测和回报归一化")
    if cfg.control and cfg.control not in cfg.labels:
        raise ValueError("对照必须属于本批训练配置")
    return cfg


def dump(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def provenance():
    return {
        "torch": torch.__version__, "cuda": torch.version.cuda, "mujoco": mujoco.__version__,
        "gpu": torch.cuda.get_device_name(), "python": platform.python_version(),
        "gymnasium": gymnasium.__version__, "numpy": np.__version__,
        "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(Path("driftlab").rglob("*")) if p.suffix in (".py", ".cpp")},
    }


def environment(cfg, rows, evaluation):
    cls = Toy if cfg.task == "NonStationaryMultiGoal-v0" else World
    return cls(cfg.task, cfg.steps, rows, cfg.episodes if evaluation else cfg.copies,
               cfg.workers, evaluation, cfg.drift_seed, cfg.segments)


class Evaluator:
    def __init__(self, rows, cfg, agent, folder):
        self.env = environment(cfg, rows, True)
        self.agent, self.cfg, self.rows = agent, cfg, rows
        self.obs = torch.empty((len(rows), cfg.episodes, self.env.obs), device="cuda")
        self.policy = Graph(lambda: agent.act(self.obs, True), [], not cfg.eager)
        if isinstance(self.env, Toy):
            self.toy_step = Graph(lambda: self.env.evaluate(agent), [], not cfg.eager)
        self.begin = time.monotonic()
        self.folder = folder
        self.auc = np.zeros(len(rows))
        self.last = None
        self.elapsed = 0.

    @torch.no_grad()
    def record(self, step, training):
        start = time.monotonic()
        self.rollout(step)
        returns, lengths = self.env.totals()
        means = returns.mean(axis=1)
        if self.last is not None:
            self.auc += (self.last + means)*(.5*self.cfg.every)
        self.last = means
        schedule = self.agent.schedule
        event = {
            "step": step, "updates": int(schedule.count), "mean": means.tolist(),
            "returns": returns.tolist(), "lengths": lengths.tolist(),
            "controller": schedule.log().tolist(), "train_total": training.totals()[0].sum(1).tolist(),
            "drift": dict(zip(self.env.patterns, self.env.current.tolist())),
        }
        with (self.folder / "curve.jsonl").open("a", encoding="utf-8") as f:
            print(dump(event), file=f)
        self.elapsed += time.monotonic()-start
        values = (self.auc/step if step else means).reshape(-1, len(self.cfg.labels)).mean(0)
        print(f"steps={step} elapsed={time.monotonic()-self.begin:.2f} eval={self.elapsed:.2f}",
              " ".join(f"{k}={v:.2f}" for k, v in zip(self.cfg.labels, values)), flush=True)

    @torch.no_grad()
    def rollout(self, step):
        self.obs.copy_(self.env.reset(step))
        if isinstance(self.env, Toy):
            for t in range(1000):
                self.toy_step()
                if (t+1)%50 == 0 and not self.env.active.any():
                    return
        else:
            for _ in range(1000):
                obs, alive = self.env.step(self.policy(), step)
                if not alive:
                    return
                self.obs.copy_(obs)
        raise RuntimeError("评估回合没有按时结束")


def train_off_policy(cfg, env, agent, rng, evaluator):
    replay = Replay(len(evaluator.rows), cfg, env, rng)
    obs = env.reset(0).cuda()
    actions = torch.empty((env.m, env.copies, env.act), device="cuda")
    buffer = torch.empty_like(env.out, device="cuda")
    evaluator.record(0, env)

    @torch.no_grad()
    def decide():
        actions.copy_(agent.act(obs, False))

    @torch.no_grad()
    def store():
        replay.add(obs, actions, buffer)
        obs.copy_(buffer[..., env.obs+3:])

    def update():
        store()
        return agent.update(replay.sample())

    policy = Graph(decide, rng.gens, not cfg.eager)
    learn = Graph(update, rng.gens, not cfg.eager)
    for t in range(0, cfg.steps, cfg.copies):
        if t < cfg.warmup:
            actions.copy_((2*rng.random(cfg.copies, env.act)-1)*env.scale)
        else:
            policy()
        frame, _ = env.step(actions, t)
        buffer.copy_(frame, non_blocking=True)
        if t < cfg.warmup:
            store()
        else:
            losses = learn()
            if t%1000 == 0 and not torch.isfinite(torch.stack(losses)).all():
                raise FloatingPointError(f"训练损失出现非有限值，交互步数 {t}")
        if (t+cfg.copies)%cfg.every == 0:
            evaluator.record(t+cfg.copies, env)
    if int(replay.filled) != min(cfg.capacity, cfg.steps):
        raise RuntimeError("回放计数异常")
    if int(agent.schedule.count) != (cfg.steps-cfg.warmup)//cfg.copies:
        raise RuntimeError("梯度更新次数异常")


MODELS = {"sac": (SAC_RULES, SAC), "sql": (SQL_RULES, SQL),
          "meow": (MEOW_RULES, MEow), "ppo": (PPO_RULES, PPO)}


def run(cfg, *, model_spec=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    catalog, model = MODELS[cfg.algo] if model_spec is None else model_spec
    rows = design(catalog, cfg.labels, cfg.seeds, cfg.patterns)
    if cfg.algo != "sac" and any(row["rule"]["mode"] == "auto" for row in rows):
        raise ValueError("自动温度控制只适用于 SAC")
    folder = Path("runs") / cfg.name
    folder.mkdir(parents=True, exist_ok=False)
    intro = {"config": asdict(cfg), "rows": rows, "runtime": provenance(),
             "controller_columns": ["alpha", "q90", "ema_fast", "ema_slow", "surprise",
                                    "sum_alpha", "sum_sq_alpha"]}
    if any(r["rule"]["calibrate_at"] for r in rows):
        intro["controller_columns"].append("history_mix")
    if any(r["rule"]["terminal_gain"] for r in rows):
        intro["controller_columns"].append("terminal_rate")
    (folder/"manifest.json").write_text(json.dumps(intro, indent=2), encoding="utf-8")
    rng = Streams(rows, "cuda")
    world = environment(cfg, rows, False)
    agent = model(rows, cfg, world, rng)
    evaluator = Evaluator(rows, cfg, agent, folder)
    if cfg.algo == "ppo":
        train_ppo(cfg, world, agent, rng, evaluator)
    elif isinstance(world, Toy):
        train_toy(cfg, world, agent, rng, evaluator)
    else:
        train_off_policy(cfg, world, agent, rng, evaluator)
    torch.save(agent.state_dict(), folder/"final.pt")
    result = {"auc": evaluator.auc.tolist(), "average": (evaluator.auc/cfg.steps).tolist(),
              "seconds": time.monotonic() - evaluator.begin, "eval_s": evaluator.elapsed,
              "peak_bytes": torch.cuda.max_memory_allocated()}
    (folder/"summary.json").write_text(dump(result), encoding="utf-8")
    print("finished", cfg.name, result["seconds"], flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parse())
