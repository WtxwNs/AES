from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Optimizer

from .config import Run
from .schedule import AESScheduler


class Space(NamedTuple):
    observations: int
    low: Tensor
    high: Tensor

    @property
    def actions(self) -> int:
        return self.low.numel()


class Step(NamedTuple):
    # obs 用于下一次决策，final_obs 保留环境重置之前的观测以计算 TD 目标。
    obs: Tensor
    final_obs: Tensor
    reward: Tensor
    terminated: Tensor
    truncated: Tensor

    @property
    def done(self) -> Tensor:
        return self.terminated | self.truncated


class Batch(NamedTuple):
    obs: Tensor
    action: Tensor
    reward: Tensor
    next_obs: Tensor
    terminated: Tensor

    def discount(self, gamma: float) -> Tensor:
        return gamma * (~self.terminated).float()


class Normalizer(nn.Module):
    def __init__(self, shape: tuple[int, ...], enabled: bool):
        super().__init__()
        self.enabled = enabled
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("variance", torch.ones(shape, dtype=torch.float64))

    @torch.no_grad()
    def observe(self, x: Tensor) -> None:
        if not self.enabled:
            return
        var, mean = torch.var_mean(x.double(), dim=0, unbiased=False)
        self.count.add_(len(x))
        fraction = x.shape[0] / self.count
        delta = mean - self.mean
        self.variance.lerp_(var, fraction).add_(fraction * (1 - fraction) * delta.square())
        self.mean.add_(fraction * delta)

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled:
            return x
        return ((x - self.mean.float()) * torch.rsqrt(self.variance.float() + 1e-8)).clamp(-10, 10)


class Replay:
    def __init__(self, space: Space, capacity: int):
        self.capacity = capacity
        self.position = 0
        self.size = 0
        self.storage = Batch(
            space.low.new_empty((capacity, space.observations)),
            space.low.new_empty((capacity, space.actions)),
            space.low.new_empty((capacity,)),
            space.low.new_empty((capacity, space.observations)),
            torch.empty(capacity, dtype=torch.bool, device=space.low.device),
        )

    def add(self, obs: Tensor, action: Tensor, step: Step) -> None:
        block = Batch(obs, action, step.reward, step.final_obs, step.terminated)
        end = self.position + len(obs)
        for dest, src in zip(self.storage, block):
            dest[self.position:end].copy_(src)
        self.position = end % self.capacity
        self.size = min(self.capacity, self.size + len(obs))

    def sample(self, size: int, normalize: Normalizer) -> Batch:
        indices = torch.randint(self.size, (size,), device=self.storage.obs.device)
        obs, action, reward, next_obs, terminated = (v[indices] for v in self.storage)
        return Batch(normalize(obs), action, reward, normalize(next_obs), terminated)


class BoundedPolicy(nn.Module):
    def __init__(self, space: Space):
        super().__init__()
        self.register_buffer("center", (space.high + space.low) / 2)
        self.register_buffer("scale", (space.high - space.low) / 2)

    def squash(self, latent: Tensor) -> Tensor:
        return self.center + self.scale * latent.tanh()


def log_tanh_derivative(z: Tensor) -> Tensor:
    return 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))


def mlp(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, outputs),
    )


class QNetwork(nn.Module):
    def __init__(self, space: Space, width: int):
        super().__init__()
        self.net = mlp(space.observations + space.actions, width, 1)

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.net(torch.cat((obs, action), dim=-1)).squeeze(-1)


@torch.no_grad()
def polyak(source: nn.Module, target: nn.Module, tau: float) -> None:
    for current, averaged in zip(source.parameters(), target.parameters()):
        averaged.lerp_(current, tau)


def optimize(optimizer: Optimizer, loss: Tensor, lr: float, max_norm: float | None = None) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError("损失函数出现非有限值")
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if max_norm is not None:
        params = [p for group in optimizer.param_groups for p in group["params"]]
        nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    optimizer.step()


class Agent(nn.Module):
    def __init__(self, run: Run, space: Space):
        super().__init__()
        self.cfg = run.params
        self.device = space.low.device
        initial = self.cfg.initial_alpha if run.entropy.rule == "automatic" else self.cfg.alpha
        self.schedule = AESScheduler(run.entropy, initial).to(self.device)
        self.normalizer = Normalizer((space.observations,), self.cfg.normalize_obs).to(self.device)

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool) -> Tensor:
        return self.policy(self.normalizer(obs), deterministic)
