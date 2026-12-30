from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.optim import Adam

from .common import Agent, Normalizer, Space, Step, optimize
from .config import PPO, Run


def layer(inputs: int, outputs: int, gain: float) -> nn.Linear:
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


def network(inputs: int, width: int, outputs: int, gain: float) -> nn.Sequential:
    return nn.Sequential(
        layer(inputs, width, math.sqrt(2)), nn.Tanh(),
        layer(width, width, math.sqrt(2)), nn.Tanh(),
        layer(width, outputs, gain),
    )


class GaussianPolicy(nn.Module):
    def __init__(self, space: Space, cfg: PPO):
        super().__init__()
        self.mean = network(space.observations, cfg.width, space.actions, 0.01)
        self.log_std = nn.Parameter(torch.zeros(space.actions))

    def distribution(self, obs: Tensor) -> Normal:
        return Normal(self.mean(obs), self.log_std.exp())

    def forward(self, obs: Tensor, deterministic: bool) -> Tensor:
        return self.mean(obs) if deterministic else self.distribution(obs).sample()


class Decision(NamedTuple):
    obs: Tensor
    action: Tensor
    log_prob: Tensor
    value: Tensor


class Transition(NamedTuple):
    decision: Decision
    reward: Tensor
    done: Tensor
    terminated: Tensor
    next_obs: Tensor


class Rollout(NamedTuple):
    obs: Tensor
    action: Tensor
    log_prob: Tensor
    value: Tensor
    td_target: Tensor
    advantage: Tensor
    returns: Tensor


@torch.no_grad()
def advantages(delta: Tensor, done: Tensor, gamma: float, gae_lambda: float) -> Tensor:
    result = torch.empty_like(delta)
    trace = torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        trace = delta[t] + gamma * gae_lambda * (~done[t]) * trace
        result[t] = trace
    return result


class PPOAgent(Agent):
    def __init__(self, run: Run, space: Space):
        super().__init__(run, space)
        cfg = self.cfg
        self.policy = GaussianPolicy(space, cfg).to(self.device)
        self.critic = network(space.observations, cfg.width, 1, 1.0).to(self.device)
        self.optimizer = Adam(self.parameters(), lr=cfg.lr, eps=1e-5)
        self.reward_stats = Normalizer((), cfg.normalize_reward).to(self.device)
        self.discounted = space.low.new_zeros((run.task.num_envs,))
        self.transitions: list[Transition] = []

    @torch.no_grad()
    def decide(self, obs: Tensor) -> Decision:
        x = self.normalizer(obs)
        dist = self.policy.distribution(x)
        action = dist.sample()
        return Decision(x, action, dist.log_prob(action).sum(-1), self.critic(x).squeeze(-1))

    @torch.no_grad()
    def record(self, decision: Decision, step: Step) -> None:
        reward = step.reward
        if self.cfg.normalize_reward:
            self.discounted.mul_(self.cfg.gamma).add_(reward)
            self.reward_stats.observe(self.discounted)
            std = (self.reward_stats.variance.float() + 1e-8).sqrt()
            reward = (reward / std).clamp(-10, 10)
            self.discounted.masked_fill_(step.done, 0)
        self.transitions.append(Transition(
            decision, reward, step.done, step.terminated, self.normalizer(step.final_obs)
        ))

    @torch.no_grad()
    def rollout(self) -> Rollout:
        decisions, rewards, done, terminated, next_obs = zip(*self.transitions)
        obs, action, log_prob, value = (torch.stack(items) for items in zip(*decisions))
        done = torch.stack(done)
        terminated = torch.stack(terminated)
        # 复用下一步决策的价值，仅在时间截断和轨迹末尾计算额外的自举值。
        next_value = value.roll(-1, dims=0)
        bootstrap = done & ~terminated
        bootstrap[-1] = ~terminated[-1]
        next_value[bootstrap] = self.critic(torch.stack(next_obs)[bootstrap]).squeeze(-1)
        target = torch.stack(rewards) + self.cfg.gamma * (~terminated) * next_value
        advantage = advantages(target - value, done, self.cfg.gamma, self.cfg.gae_lambda)
        self.transitions.clear()
        fields = (obs, action, log_prob, value, target, advantage, value + advantage)
        return Rollout(*(x.flatten(0, 1) for x in fields))

    def learn(self, progress: float) -> None:
        cfg = self.cfg
        data = self.rollout()
        lr = cfg.lr * (1.0 - progress) if cfg.anneal_lr else cfg.lr
        for _ in range(cfg.epochs):
            indices = torch.randperm(len(data.obs), device=self.device)
            for group in indices.tensor_split(cfg.minibatches):
                batch = Rollout(*(field[group] for field in data))
                self.update_minibatch(batch, lr)

    def update_minibatch(self, batch: Rollout, lr: float) -> None:
        cfg = self.cfg
        dist = self.policy.distribution(batch.obs)
        log_prob = dist.log_prob(batch.action).sum(-1)
        ratio = (log_prob - batch.log_prob).exp()
        clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
        adv = batch.advantage
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()

        value = self.critic(batch.obs).squeeze(-1)
        clipped_value = batch.value + (value - batch.value).clamp(-cfg.clip_ratio, cfg.clip_ratio)
        loss = (value - batch.returns).square()
        clipped_loss = (clipped_value - batch.returns).square()
        value_loss = 0.5 * torch.maximum(loss, clipped_loss).mean()

        # 每次梯度更新按当前小批量的 TD(0) 残差调度，GAE 仅用于策略与价值回归。
        residuals = batch.td_target - value.detach()
        weight = self.schedule.update(residuals, self.critic, value_loss.detach())
        entropy = dist.entropy().sum(-1).mean()
        objective = policy_loss + cfg.value_coef * value_loss - weight * entropy
        optimize(self.optimizer, objective, self.schedule.learning_rate(lr), cfg.max_grad_norm)
