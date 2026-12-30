from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from .common import Space, Step
from .config import Run
from .drift import DriftSchedule


class MultiGoal(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-7.0, 7.0, (2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.initial_goals = np.array(((5, 0), (-5, 0), (0, 5), (0, -5)), dtype=np.float32)
        self.goals = self.initial_goals.copy()

    def set_drift(self, x: float, y: float) -> None:
        self.goals = self.initial_goals + np.array((x, y), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.np_random.normal(0, 0.1, size=2).clip(-7, 7).astype(np.float32)
        self.elapsed = 0
        return self.position.copy(), {}

    def step(self, action):
        velocity = np.clip(action, -1, 1).astype(np.float32)
        self.position = (self.position + velocity).clip(-7, 7)
        self.elapsed += 1
        distance_sq = np.square(self.goals - self.position).sum(axis=1).min()
        reached = bool(distance_sq < 1.0)
        reward = -float(distance_sq) - 30.0 * float(velocity @ velocity)
        if reached:
            reward += 10.0
        return self.position.copy(), reward, reached, self.elapsed >= 1000, {}


class MuJoCo(gym.Wrapper):
    def __init__(self, name: str):
        import mujoco

        super().__init__(gym.make(name))
        self.model = self.unwrapped.model
        self.original_mass = self.model.body_mass.copy()
        self.original_friction = self.model.dof_frictionloss.copy()
        self.original_damping = self.model.dof_damping.copy()
        self.constants_data = mujoco.MjData(self.model)

    def set_drift(self, mass: float, friction: float) -> None:
        import mujoco

        self.model.body_mass[:] = self.original_mass * mass
        # 关节摩擦包含干摩擦和黏性摩擦，部分 MuJoCo 任务只有黏性项。
        self.model.dof_frictionloss[:] = self.original_friction * friction
        self.model.dof_damping[:] = self.original_damping * friction
        # 在独立的 MjData 上更新模型常量，保留当前轨迹的位置和速度。
        mujoco.mj_setConst(self.model, self.constants_data)
        mujoco.mj_forward(self.model, self.unwrapped.data)


class GymEnvs:
    def __init__(self, run: Run, device: str, num_envs: int):
        self.device = torch.device(device)
        self.schedule = DriftSchedule(run)
        self.current = self.schedule.base
        self.envs = [
            MultiGoal() if run.task.family == "toy" else MuJoCo(run.task.name)
            for _ in range(num_envs)
        ]
        first = self.envs[0]
        self.actions = first.action_space
        self.space = Space(
            first.observation_space.shape[0],
            torch.as_tensor(self.actions.low, device=self.device, dtype=torch.float32),
            torch.as_tensor(self.actions.high, device=self.device, dtype=torch.float32),
        )

    def set_step(self, step: int) -> None:
        parameters = self.schedule.at(step)
        if parameters != self.current:
            for env in self.envs:
                env.set_drift(*parameters)
            self.current = parameters

    def observations(self, values) -> Tensor:
        return torch.as_tensor(np.stack(values), device=self.device, dtype=torch.float32)

    def reset(self, seed: int) -> Tensor:
        return self.observations([env.reset(seed=seed + i)[0] for i, env in enumerate(self.envs)])

    def step(self, action: Tensor) -> Step:
        # PPO 保留原始采样动作计算概率密度，仅在送入环境时裁剪。
        actions = np.clip(action.cpu().numpy(), self.actions.low, self.actions.high)
        states, final, rewards, terminated, truncated = [], [], [], [], []
        for env, act in zip(self.envs, actions):
            obs, reward, terminal, timeout, _ = env.step(act)
            final.append(obs.copy())
            states.append(env.reset()[0] if terminal or timeout else obs)
            rewards.append(reward)
            terminated.append(terminal)
            truncated.append(timeout)
        return Step(
            self.observations(states),
            self.observations(final),
            torch.as_tensor(rewards, device=self.device, dtype=torch.float32),
            torch.as_tensor(terminated, device=self.device, dtype=torch.bool),
            torch.as_tensor(truncated, device=self.device, dtype=torch.bool),
        )

    def close(self) -> None:
        for env in self.envs:
            env.close()
