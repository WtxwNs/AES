from dataclasses import replace

import gymnasium as gym
import numpy as np
import torch

from .reference.config import make_run
from .reference.drift import DriftSchedule
from ._physics import Pool


class World:
    def __init__(self, task, steps, rows, copies, workers, evaluation, drift_seed=0, segments=5):
        self.patterns = list(dict.fromkeys(r["pattern"] for r in rows))
        self.schedules = []
        for pattern in self.patterns:
            cfg = make_run(task, "sac", pattern, "aes", 1)
            self.schedules.append(DriftSchedule(replace(
                cfg, task=replace(cfg.task, steps=steps), drift=replace(cfg.drift, seed=drift_seed, segments=segments)
            )))
        self.m, self.copies = len(rows), copies
        self.evaluation = evaluation
        groups = [self.patterns.index(r["pattern"]) for r in rows for _ in range(copies)]
        seed_ids = [r["seed"] * 100_000 + (20_000 if evaluation else 0) + i
                    for r in rows for i in range(copies)]
        with gym.make(task) as gym_env:
            env = gym_env.unwrapped
            self.obs = env.observation_space.shape[0]
            self.act = env.action_space.shape[0]
            self.scale = float(env.action_space.high[0])
            if not np.all(env.action_space.high == self.scale) or not np.all(
                    env.action_space.low == -self.scale):
                raise ValueError("动作区间必须关于原点对称并且各维度相同")
            self.sim = Pool(task, env.fullpath, groups, seed_ids, workers)
            starts = {}
            for seed in sorted(set(seed_ids)):
                gym_env.reset(seed=seed)
                starts[seed] = env.state_vector()
        self.initial = np.ascontiguousarray([starts[s] for s in seed_ids])
        self.width = self.obs if evaluation else 2 * self.obs + 3
        pin_memory = torch.cuda.is_available()
        self.out = torch.zeros((self.m, copies, self.width), pin_memory=pin_memory)
        self.buffer = self.out.numpy()
        self.actions = torch.empty((self.m, copies, self.act), pin_memory=pin_memory)
        self.controls = self.actions.numpy()

    def factors(self, step):
        return np.asarray([d.at(step) for d in self.schedules], dtype=np.float64)

    def reset(self, step):
        self.current = self.factors(step)
        states = self.sim.reset(self.current, self.initial)
        return torch.from_numpy(states).reshape(self.m, self.copies, self.obs)

    def step(self, action, step):
        self.actions.copy_(action)
        if not self.evaluation:
            self.current = self.factors(step)
        active = self.sim.step(self.controls, self.current, self.buffer, self.evaluation)
        return self.out, active

    def totals(self):
        returns, ages = self.sim.totals()
        return (np.asarray(returns).reshape(self.m, self.copies),
                np.abs(np.asarray(ages).reshape(self.m, self.copies)))
