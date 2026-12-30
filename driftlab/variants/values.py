import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from driftlab.batch import MLP, optimize, polyak
from driftlab.meow import Energy
from driftlab.sql import SQL, combine, stein, value
from .explore import Normalize
from .feedback import Feedback


class FlowEnergy(Energy):
    def log_std(self, x):
        return -1.5 + 1.8*(self.std_head(x)+.48).tanh()

    def log_density(self, x, action):
        z = torch.atanh((action/self.scale).clamp(-.99999, .99999))
        jac = 2.*(math.log(2.) - z - F.softplus(-2*z)) + math.log(self.scale)
        for i in (1, 0):
            mask = self.masks[i]
            z = z - (1-mask)*self.translate[i](torch.cat((x,z*mask), dim=2))
        s = self.log_std(x)
        return (-.5*(z*(-s).exp()).square() - s - .5*math.log(2.*math.pi) - jac).sum(2)


def states(heads, x):
    return torch.cat([net(x) for net in heads], dim=2)


class ValueMEow(nn.Module):
    def __init__(self, rows, cfg, space, rng):
        super().__init__()
        self.cfg, self.rng = cfg, rng
        self.energy = FlowEnergy(space, cfg, rng)
        self.target = deepcopy(self.energy.offsets).requires_grad_(False)
        self.schedule = Feedback(rows, rng.device)
        self.opt = Adam(self.energy.parameters(), lr=cfg.critic_lr, capturable=True, fused=True)

    @torch.no_grad()
    def act(self, obs, deterministic):
        eps = None if deterministic else self.rng.random(obs.shape[1], self.energy.dim, normal=True)
        return self.energy.action(obs, eps)

    def update(self, batch):
        x, a, xn, reward, discount = batch
        # Q = V + α log π。改变 α 时保留 V 的尺度，流模型给出归一化的动作密度。
        v = states(self.energy.offsets,x)
        lp = self.energy.log_density(x,a)
        with torch.no_grad():
            tgt = reward + discount * states(self.target,xn).amin(2)
            delta = v + (self.schedule.weight * lp - tgt).unsqueeze(2)
            alpha = self.schedule(delta, discount == 0)
        q = v + (alpha * lp).unsqueeze(2)
        loss = F.smooth_l1_loss(q, tgt.unsqueeze(2).expand_as(q), reduction="none", beta=3.).mean((1,2))
        optimize(self.opt,loss,20.)
        polyak(self.energy.offsets, self.target, self.cfg.tau)
        return (loss.detach(),)


class Flow(Normalize, ValueMEow):
    pass


class DoubleSQL(SQL):
    def __init__(self, rows, cfg, space, rng):
        super().__init__(rows, cfg, space, rng)
        self.critic = nn.ModuleList([self.critic, MLP(rng, space.obs+space.act, cfg.width, 1)])
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.q_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr, capturable=True, fused=True)
        self.schedule = Feedback(rows, rng.device)

    def update(self, batch):
        x, a, xn, reward, discount = batch
        m,b = x.shape[:2]
        with torch.no_grad():
            choices = self.scale*(2.*self.rng.random(b,self.cfg.particles,self.dim)-1.)
            scores = states(self.target,combine(xn,choices)).amin(2).view(m,b,-1)
            estimate = reward + discount*value(scores,self.schedule.weight,self.log_volume)
        q = states(self.critic,torch.cat((x,a),dim=2))
        alpha = self.schedule(q.detach()-estimate.unsqueeze(2),discount == 0.)
        targets = reward + discount*value(scores,alpha,self.log_volume)
        q_loss = (q-targets.unsqueeze(2)).square().mean((1,2))
        optimize(self.q_opt,q_loss)
        # 两组 Q 值取较小者，同时用于 soft Bellman 目标和 Stein 更新。
        noise = self.rng.random(b,self.cfg.kernel,self.dim,normal=True)
        latent = self.actor(combine(x,noise)).view(m,b,-1,self.dim)
        source = latent.detach().requires_grad_(True)
        inputs = combine(x,self.scale*source.tanh())
        energy = torch.cat([net(inputs,freeze=True) for net in self.critic],dim=2).amin(2).view(m,b,-1)
        jac = 2.*(math.log(2.)-source-F.softplus(-2.*source))
        score = torch.autograd.grad((energy/alpha.unsqueeze(2)+jac.sum(-1)).sum(),source)[0]
        pi_loss = -(latent*stein(source,score)).sum(-1).mean((1,2))
        optimize(self.pi_opt,pi_loss)
        polyak(self.critic,self.target,self.cfg.tau)
        return q_loss.detach(),pi_loss.detach()


class Double(Normalize, DoubleSQL):
    pass
