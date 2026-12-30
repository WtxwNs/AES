from dataclasses import replace

import numpy as np
import torch

from .reference.config import make_run
from .reference.drift import DriftSchedule
from .reference.envs import MultiGoal
from .batch import Graph, Replay


def transition(position, action, goals):
    velocity = action.clamp(-1., 1.)
    final = (position+velocity).clamp(-7., 7.)
    distance = (goals - final.unsqueeze(2)).square().sum(3).amin(2)
    term = distance < 1.
    reward = -distance - 30.*velocity.square().sum(2) + 10.*term
    return final, reward, term


class Toy:
    act = 2
    obs = 2
    scale = 1.

    def __init__(self, task, steps, rows, copies, workers, evaluation, drift_seed, segments=5):
        self.m, self.copies = len(rows), copies
        self.patterns = list(dict.fromkeys(r["pattern"] for r in rows))
        self.schedules = []
        for p in self.patterns:
            run = make_run(task, "sac", p, "aes", 1)
            self.schedules.append(DriftSchedule(replace(
                run, task=replace(run.task, steps=steps), drift=replace(run.drift, seed=drift_seed, segments=segments)
            )))
        self.ids = torch.tensor([self.patterns.index(r["pattern"]) for r in rows], device="cuda")
        env = MultiGoal()
        self.base = torch.as_tensor(env.initial_goals, device="cuda")
        self.initial = torch.as_tensor(np.asarray([
            [env.reset(seed=r["seed"]*100_000 + (20_000 if evaluation else 0) + i)[0]
             for i in range(copies)] for r in rows
        ]), device="cuda")
        self.position = torch.empty_like(self.initial)
        self.age = torch.zeros((self.m, copies), device="cuda", dtype=torch.long)
        self.returns = torch.zeros_like(self.age, dtype=torch.float64)
        self.active = torch.ones_like(self.age, dtype=torch.bool)
        self.goals = torch.empty((self.m, 1, 4, 2), device="cuda")
        if not evaluation:
            self.drift = torch.as_tensor(np.asarray([
                [s.at(t) for s in self.schedules] for t in range(0, steps, copies)
            ]), device="cuda", dtype=torch.float32)
            self.clock = torch.zeros((1,), device="cuda", dtype=torch.long)

    def reset(self, step):
        self.age.zero_()
        self.returns.zero_()
        self.active.fill_(True)
        self.current = np.asarray([s.at(step) for s in self.schedules])
        offsets = torch.as_tensor(self.current, device="cuda", dtype=torch.float32)
        self.goals.copy_(self.base + offsets.index_select(0, self.ids)[:, None, None])
        self.position.copy_(self.initial)
        return self.position

    def training_step(self, action, rng):
        offsets = self.drift.index_select(0, self.clock)[0].index_select(0, self.ids)
        self.clock.add_(1)
        goals = self.base + offsets[:, None, None, :]
        final, reward, term = transition(self.position, action, goals)
        timeout = self.age.add_(1) >= 1000
        done = term | timeout
        self.age.masked_fill_(done, 0)
        self.returns.add_(reward)
        start = (.1*rng.random(self.copies, 2, normal=True)).clamp(-7., 7.)
        obs = torch.where(done.unsqueeze(2), start, final)
        self.position.copy_(obs)
        return torch.cat((final, reward.unsqueeze(2), term.unsqueeze(2),
                          timeout.unsqueeze(2), obs), dim=2)

    def evaluate(self, agent):
        final, reward, term = transition(self.position, agent.act(self.position, True), self.goals)
        self.age.add_(self.active)
        self.returns.add_(reward*self.active)
        self.active.logical_and_(~term & (self.age < 1000))
        self.position.copy_(final)

    def totals(self):
        return self.returns.cpu().numpy(), self.age.cpu().numpy()


def train_toy(cfg, env, agent, rng, evaluator):
    replay = Replay(env.m, cfg, env, rng)
    obs = env.reset(0).clone()

    def step(warmup):
        with torch.no_grad():
            if warmup:
                action = rng.random(cfg.copies, 2)*2-1
            else:
                action = agent.act(obs, False)
            frame = env.training_step(action, rng)
            replay.add(obs, action, frame)
            obs.copy_(env.position)
        if not warmup:
            return agent.update(replay.sample())

    warm = Graph(lambda: step(True), rng.gens, not cfg.eager)
    learn = Graph(lambda: step(False), rng.gens, not cfg.eager)
    evaluator.record(0, env)
    for t in range(0, cfg.steps, cfg.copies):
        if t < cfg.warmup:
            warm()
        else:
            losses = learn()
            if t%1000 == 0 and not torch.isfinite(torch.stack(losses)).all():
                raise FloatingPointError(f"训练损失出现非有限值，交互步数 {t}")
        if (t+cfg.copies)%cfg.every == 0:
            evaluator.record(t+cfg.copies, env)
    if int(agent.schedule.count) != (cfg.steps-cfg.warmup)//cfg.copies:
        raise RuntimeError("梯度更新次数异常")
