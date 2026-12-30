from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.optim import Adam

from .common import Agent, Batch, BoundedPolicy, QNetwork, Space, log_tanh_derivative, optimize, polyak
from .config import Run, SAC


class GaussianActor(BoundedPolicy):
    def __init__(self, space: Space, cfg: SAC):
        super().__init__(space)
        self.features = nn.Sequential(
            nn.Linear(space.observations, cfg.width), nn.ReLU(),
            nn.Linear(cfg.width, cfg.width), nn.ReLU(),
        )
        self.mean = nn.Linear(cfg.width, space.actions)
        self.log_std = nn.Linear(cfg.width, space.actions)
        self.lower = cfg.log_std_min
        self.upper = cfg.log_std_max

    def sample(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        features = self.features(obs)
        fraction = 0.5 * (1 + self.log_std(features).tanh())
        std = (self.lower + (self.upper - self.lower) * fraction).exp()
        dist = Normal(self.mean(features), std)
        latent = dist.rsample()
        log_det = self.scale.log() + log_tanh_derivative(latent)
        return self.squash(latent), (dist.log_prob(latent) - log_det).sum(-1)

    def forward(self, obs: Tensor, deterministic: bool) -> Tensor:
        if deterministic:
            return self.squash(self.mean(self.features(obs)))
        return self.sample(obs)[0]


class TwinQ(nn.Module):
    def __init__(self, space: Space, width: int):
        super().__init__()
        self.q1 = QNetwork(space, width)
        self.q2 = QNetwork(space, width)

    def forward(self, obs: Tensor, action: Tensor) -> Tensor:
        return torch.stack((self.q1(obs, action), self.q2(obs, action)))


class SACAgent(Agent):
    def __init__(self, run: Run, space: Space):
        super().__init__(run, space)
        cfg = self.cfg
        self.policy = GaussianActor(space, cfg).to(self.device)
        self.critic = TwinQ(space, cfg.width).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = Adam(self.policy.parameters(), lr=cfg.actor_lr)
        self.critic_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.automatic = run.entropy.rule == "automatic"
        if self.automatic:
            self.target_entropy = -float(space.actions)
            self.log_alpha = nn.Parameter(space.low.new_tensor(math.log(cfg.initial_alpha)))
            self.alpha_opt = Adam([self.log_alpha], lr=cfg.alpha_lr)

    def learn(self, batch: Batch, update: int) -> None:
        cfg = self.cfg
        discount = batch.discount(cfg.gamma)
        with torch.no_grad():
            action, log_prob = self.policy.sample(batch.next_obs)
            next_q = self.target(batch.next_obs, action).amin(dim=0)
            base = batch.reward + discount * next_q
            entropy_term = discount * log_prob

        # 复用下一步的动作和目标 Q，使策略和 Bellman 目标使用同一温度。
        q = self.critic(batch.obs, batch.action)
        residuals = q.detach() - (base - self.schedule.weight * entropy_term)
        alpha = self.schedule.update(residuals, self.critic)
        target = base - alpha * entropy_term
        loss = (q - target).square().mean(dim=1).sum()
        optimize(self.critic_opt, loss, self.schedule.learning_rate(cfg.critic_lr))

        if update % cfg.policy_delay == 0:
            self.critic.requires_grad_(False)
            for _ in range(cfg.policy_delay):
                actions, log_pi = self.policy.sample(batch.obs)
                value = self.critic(batch.obs, actions).amin(dim=0)
                actor_loss = (self.schedule.weight * log_pi - value).mean()
                optimize(self.actor_opt, actor_loss, self.schedule.learning_rate(cfg.actor_lr))
                if self.automatic:
                    alpha_loss = -(self.log_alpha.exp() * (log_pi.detach() + self.target_entropy)).mean()
                    optimize(self.alpha_opt, alpha_loss, cfg.alpha_lr)
                    self.schedule.weight.copy_(self.log_alpha.detach().exp())
            self.critic.requires_grad_(True)
        polyak(self.critic, self.target, cfg.tau)
