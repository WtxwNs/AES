from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import Tensor
from torch.optim import Adam

from .common import Agent, Batch, BoundedPolicy, QNetwork, Space, log_tanh_derivative, mlp, optimize, polyak
from .config import Run, SQL


class ParticlePolicy(BoundedPolicy):
    def __init__(self, space: Space, cfg: SQL):
        super().__init__(space)
        self.net = mlp(space.observations + space.actions, cfg.width, space.actions)
        # 固定成对的正负噪声样本估计隐式策略均值，评估期间不消耗训练随机数。
        generator = torch.Generator().manual_seed(0)
        noise = torch.randn(cfg.mean_particles // 2, space.actions, generator=generator)
        self.register_buffer("mean_noise", torch.cat((noise, -noise)))

    def particles(self, obs: Tensor, count: int, noise: Tensor | None = None) -> Tensor:
        if noise is None:
            noise = torch.randn(len(obs), count, self.scale.numel(), device=obs.device)
        states = obs[:, None].expand(-1, count, -1)
        return self.net(torch.cat((states, noise), dim=-1))

    def forward(self, obs: Tensor, deterministic: bool) -> Tensor:
        if deterministic:
            noise = self.mean_noise.expand(len(obs), -1, -1)
            return self.squash(self.particles(obs, noise.shape[1], noise)).mean(dim=1)
        return self.squash(self.particles(obs, 1)[:, 0])


def soft_value(q: Tensor, alpha: Tensor, log_volume: Tensor) -> Tensor:
    # 对有界动作空间上的均匀采样进行重要性修正。
    if alpha <= 0:
        raise ValueError("SQL 温度必须大于零")
    maximum = q.amax(dim=1, keepdim=True)
    integral = torch.logsumexp((q - maximum) / alpha, dim=1) + log_volume - math.log(q.shape[1])
    return maximum.squeeze(1) + alpha * integral


def stein_direction(z: Tensor, score: Tensor, bandwidth_min: float) -> Tensor:
    # 第一个粒子维度为源粒子 j，核梯度对 z_j 求导。
    count = z.shape[1]
    difference = z[:, :, None, :] - z[:, None, :, :]
    distance = difference.square().sum(-1)
    off_diag = ~torch.eye(count, dtype=torch.bool, device=z.device)
    median = distance[:, off_diag].median(dim=1).values
    bandwidth = (median / math.log(count + 1)).clamp_min(bandwidth_min)[:, None, None]
    kernel = (-distance / bandwidth).exp()
    repulsion = -2 * difference / bandwidth[..., None]
    return (kernel[..., None] * (score[:, :, None] + repulsion)).mean(dim=1)


class SQLAgent(Agent):
    def __init__(self, run: Run, space: Space):
        super().__init__(run, space)
        cfg = self.cfg
        if cfg.kernel_particles < 2 or cfg.value_particles < 1:
            raise ValueError("SQL 至少需要两个 SVGD 粒子和一个积分样本")
        if cfg.mean_particles < 2 or cfg.mean_particles % 2:
            raise ValueError("对偶采样数量必须是正偶数")
        self.policy = ParticlePolicy(space, cfg).to(self.device)
        self.critic = QNetwork(space, cfg.width).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = Adam(self.policy.parameters(), lr=cfg.actor_lr)
        self.critic_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.register_buffer("log_volume", (space.high - space.low).log().sum())

    @torch.no_grad()
    def target_samples(self, obs: Tensor) -> Tensor:
        count = self.cfg.value_particles
        shape = (len(obs), count, self.policy.scale.numel())
        uniform = 2 * torch.rand(shape, device=self.device) - 1
        actions = self.policy.center + self.policy.scale * uniform
        return self.target(obs[:, None].expand(-1, count, -1), actions)

    def learn(self, batch: Batch, update: int) -> None:
        cfg = self.cfg
        candidates = self.target_samples(batch.next_obs)
        discount = batch.discount(cfg.gamma)
        q = self.critic(batch.obs, batch.action)
        value = soft_value(candidates, self.schedule.weight, self.log_volume)
        if self.schedule.adaptive:
            residuals = q.detach() - (batch.reward + discount * value)
            alpha = self.schedule.update(residuals, self.critic)
            value = soft_value(candidates, alpha, self.log_volume)
        q_loss = (q - (batch.reward + discount * value)).square().mean()
        optimize(self.critic_opt, q_loss, self.schedule.learning_rate(cfg.critic_lr))

        latent = self.policy.particles(batch.obs, cfg.kernel_particles)
        source = latent.detach().requires_grad_()
        states = batch.obs[:, None].expand(-1, cfg.kernel_particles, -1)
        energy = self.critic(states, self.policy.squash(source)) / self.schedule.weight
        log_density = energy + log_tanh_derivative(source).sum(-1)
        score = torch.autograd.grad(log_density.sum(), source)[0]
        direction = stein_direction(source.detach(), score, cfg.bandwidth_min)
        actor_loss = -(latent * direction).sum(-1).mean()
        optimize(self.actor_opt, actor_loss, self.schedule.learning_rate(cfg.actor_lr))
        polyak(self.critic, self.target, cfg.tau)
