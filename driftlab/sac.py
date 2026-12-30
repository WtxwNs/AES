import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .batch import MLP, optimize, polyak
from .control import Scheduler


def target_entropy(schedule, initial, final, action_dim):
    weight = torch.exp(-(schedule.count - 1) / schedule.decay)
    h = torch.lerp(final, initial, weight)
    return (h + schedule.boost * schedule.surprise).clamp(max=.55) * action_dim


class SAC(nn.Module):
    def __init__(self, rows, cfg, space, rng):
        super().__init__()
        self.cfg = cfg
        self.action_dim = space.act
        self.scale = space.scale
        self.rng = rng
        self.actor = MLP(rng, space.obs, cfg.width, 2*space.act)
        self.critic = nn.ModuleList([MLP(rng, space.obs+space.act, cfg.width, 1) for _ in range(2)])
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.schedule = Scheduler(rows, rng.device)
        self.regulated = any(r["rule"].get("lr_factor", 1.) != 1. or
                             r["rule"].get("initial_entropy", -1.) != -1. or
                             r["rule"].get("final_entropy", -1.) != -1. for r in rows)
        for k, default in (("initial_entropy", -1.), ("final_entropy", -1.), ("lr_factor", 1.)):
            self.register_buffer(k, torch.tensor([[r["rule"].get(k, default)] for r in rows],
                                                 device=rng.device), persistent=False)
        self.log_alpha = nn.Parameter(torch.where(self.schedule.auto, self.schedule.base,
                                                  torch.ones_like(self.schedule.base)).log())
        self.temp_opt = Adam([self.log_alpha], lr=cfg.alpha_lr, capturable=True, fused=True)
        self.pi_opt = Adam(self.actor.parameters(), lr=cfg.actor_lr, capturable=True, fused=True)
        self.q_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr, capturable=True, fused=True)

    def sample(self, x):
        mu, std_head = self.actor(x).chunk(2, dim=2)
        log_std = -1.5 + 3.5*std_head.tanh()
        noise = self.rng.random(x.shape[1], self.action_dim, normal=True)
        z = mu + log_std.exp() * noise
        log_det = 2*(math.log(2.) - z - F.softplus(-2*z)) + math.log(self.scale)
        log_prob = -.5 * (noise.square() + math.log(2*math.pi)) - log_std - log_det
        return self.scale*z.tanh(), log_prob.sum(2)

    @torch.no_grad()
    def act(self, obs, deterministic):
        if self.cfg.obs_scale != 1.:
            obs = obs*self.cfg.obs_scale
        if deterministic:
            return self.actor(obs)[..., :self.action_dim].tanh() * self.scale
        return self.sample(obs)[0]

    def q(self, x, action, target=False, freeze=False):
        inp = torch.cat((x, action), dim=2)
        heads = self.target if target else self.critic
        return torch.cat([head(inp, freeze) for head in heads], dim=2)

    def update(self, batch):
        x, a, xn, reward, discount = batch
        with torch.no_grad():
            an, logp_n = self.sample(xn)
            next_q = self.q(xn, an, target=True).amin(dim=-1)
            base = reward + discount * next_q
            entropy_term = discount * logp_n
        q = self.q(x, a)
        previous = base - self.schedule.weight * entropy_term
        alpha = self.schedule.update(q.detach() - previous.unsqueeze(-1), self.log_alpha)
        target = base - alpha * entropy_term
        q_loss = (q - target.unsqueeze(-1)).square().mean(1).sum(1)
        optimize(self.q_opt, q_loss)
        action, logp = self.sample(x)
        value = self.q(x, action, freeze=True).amin(2)
        pi_loss = (alpha * logp - value).mean(1)
        optimize(self.pi_opt, pi_loss)
        # 自动温度以每个动作维度的目标熵为单位，标准 SAC 的目标恒为 -1。
        if self.regulated:
            target_h = target_entropy(self.schedule, self.initial_entropy, self.final_entropy, self.action_dim)
            previous = self.log_alpha.detach().clone()
        else:
            target_h = -self.action_dim
        temp_loss = -(self.log_alpha.exp() * (logp.detach() + target_h)).mean(1)
        optimize(self.temp_opt, temp_loss * self.schedule.auto.squeeze(1))
        with torch.no_grad():
            if self.regulated:
                self.log_alpha.copy_(torch.lerp(previous, self.log_alpha, self.lr_factor))
            alpha.copy_(torch.where(self.schedule.auto, self.schedule.temperature(self.log_alpha), alpha))
        polyak(self.critic, self.target, self.cfg.tau)
        return q_loss.detach(), pi_loss.detach()
