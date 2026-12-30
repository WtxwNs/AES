from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.optim import Adam

from .common import Agent, Batch, BoundedPolicy, Space, log_tanh_derivative, optimize, polyak
from .config import MEow, Run


class Swish(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(self.beta * x)


def flow_net(inputs: int, width: int, outputs: int, dropout: float | None = None) -> nn.Sequential:
    layers = []
    for size in (inputs, width):
        linear = nn.Linear(size, width)
        nn.init.orthogonal_(linear.weight)
        layers.append(linear)
        if dropout is not None:
            layers.append(nn.LayerNorm(width))
        layers.append(Swish(width))
        if dropout is not None:
            layers.append(nn.Dropout(dropout))
    output = nn.Linear(width, outputs)
    if dropout is None:
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
    else:
        nn.init.orthogonal_(output.weight)
    return nn.Sequential(*layers, output)


class AdditiveCoupling(nn.Module):
    def __init__(self, space: Space, cfg: MEow, parity: int):
        super().__init__()
        mask = torch.arange(space.actions) % 2 == parity
        self.register_buffer("mask", mask.float())
        self.translation = flow_net(space.observations + space.actions, cfg.flow_width,
                                    space.actions, cfg.dropout)

    def forward(self, obs: Tensor, z: Tensor, inverse: bool = False) -> Tensor:
        inputs = torch.cat((self.mask * z, obs), dim=-1)
        shift = (1 - self.mask) * self.translation(inputs)
        return z - shift if inverse else z + shift


class EnergyFlow(BoundedPolicy):
    def __init__(self, space: Space, cfg: MEow):
        super().__init__(space)
        self.prior = flow_net(space.observations, cfg.flow_width, space.actions)
        self.lower = cfg.log_std_min
        self.upper = cfg.log_std_max
        self.layers = nn.ModuleList(
            AdditiveCoupling(space, cfg, i % 2) for i in range(2 * cfg.flow_pairs)
        )
        self.shifts = nn.ModuleList(
            flow_net(space.observations, cfg.shift_width, 1) for _ in range(2)
        )

    def log_std(self, obs: Tensor) -> Tensor:
        return self.lower + 0.5 * (self.upper - self.lower) * (1 + self.prior(obs).tanh())

    def forward(self, obs: Tensor, deterministic: bool) -> Tensor:
        # 开源 MEow 使用高斯先验的中心经过可逆变换得到确定性动作。
        z = obs.new_zeros((len(obs), self.scale.numel()))
        if not deterministic:
            z = torch.randn_like(z) * self.log_std(obs).exp()
        for layer in self.layers:
            z = layer(obs, z)
        return self.squash(z)

    def offsets(self, obs: Tensor) -> Tensor:
        return torch.stack([head(obs).squeeze(-1) for head in self.shifts])

    def unit_values(self, obs: Tensor) -> Tensor:
        # 加性耦合层保持体积，配分函数由条件高斯先验和两个状态偏移量解析给出。
        log_partition = (self.log_std(obs) + 0.5 * math.log(2 * math.pi)).sum(-1)
        return self.offsets(obs) + log_partition

    def unit_q(self, obs: Tensor, action: Tensor) -> Tensor:
        # MEow 的能量定义在归一化动作空间中。两个 Q 分支共享流参数和先验。
        unit_action = ((action - self.center) / self.scale).clamp(-1 + 1e-5, 1 - 1e-5)
        pre_tanh = torch.atanh(unit_action)
        inverse_log_det = -log_tanh_derivative(pre_tanh).sum(-1)
        z = pre_tanh.expand(2, -1, -1)
        context = obs.expand(2, -1, -1)
        for layer in reversed(self.layers):
            z = layer(context, z, inverse=True)
        energy = -0.5 * (z * (-self.log_std(obs)).exp()).square().sum(-1)
        return energy + inverse_log_det + self.offsets(obs)


class MEowAgent(Agent):
    def __init__(self, run: Run, space: Space):
        super().__init__(run, space)
        self.policy = EnergyFlow(space, self.cfg).to(self.device)
        self.target = deepcopy(self.policy).eval().requires_grad_(False)
        self.optimizer = Adam(self.policy.parameters(), lr=self.cfg.critic_lr)

    def learn(self, batch: Batch, update: int) -> None:
        cfg = self.cfg
        with torch.no_grad():
            next_value = self.target.unit_values(batch.next_obs).amin(dim=0)
            continuation = batch.discount(cfg.gamma) * next_value
        self.policy.train()
        q = self.policy.unit_q(batch.obs, batch.action)
        # 目标网络和在线网络共用温度，调度前后复用同一次前向传播的 Dropout 掩码。
        residuals = self.schedule.weight * (q.detach() - continuation) - batch.reward
        alpha = self.schedule.update(residuals, self.policy)
        target = batch.reward + alpha * continuation
        loss = (alpha * q - target).square().mean()
        optimize(self.optimizer, loss, self.schedule.learning_rate(cfg.critic_lr), cfg.max_grad_norm)
        polyak(self.policy, self.target, cfg.tau)
