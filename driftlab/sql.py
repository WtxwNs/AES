import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .batch import MLP, optimize, polyak
from .control import SAC_RULES, Scheduler, adaptive, delayed, fixed, plateau, prefix, relative


SQL_RULES = {**SAC_RULES, **{r.name: r for r in (
    fixed(1.), fixed(.1), fixed(.025), fixed(.5), fixed(.8), prefix(.4), prefix(.7),
    adaptive("wide", 1., .05, 1500, 2., .05),
    adaptive("gradual", .7, .02, 3000, 1., .04),
    adaptive("soft", .3, .05, 650, 2., .07),
    adaptive("sql_taper", 1., .1, 1800, 1., .06),
    adaptive("sql_heat", 1., .2, 4000, 1., .05),
    adaptive("sql_fade", .9, .06, 5000, .5, .03),
    adaptive("sql_arc", 1.5, .04, 2800, .6, .05, 1.6),
    adaptive("sql_grow", .2, .1, 500, 1., .3, 1.5),
    adaptive("sql_surge", .5, .15, 2400, 3., .08),
    adaptive("sql_jump", .3, .1, 1500, 2., .12),
    adaptive("sql_sqrt", .35, .08, 200, .5, .42),
    adaptive("sql_sqrt_time", .35, .08, 200, 0., 0.),
    adaptive("target70_time", .55, .014, 70, 0., 0., .65),
    *[adaptive(f"target70_{boost}", .55, .014, 70, boost, 0., .65)
      for boost in (.25, .5, .75, 1, 1.25, 1.5, 1.75, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12, 15, 20, 25)],
    *[adaptive(name, .55, .014, 75, boost, factor, .65)
      for name, boost, factor in (
        ("target_soft", .1, .001), ("target_light", .2, .002),
        ("target_pulse", .5, .001), ("target_low", 1., .001),
        ("target_mid", .5, .006), ("target_td", 0., .006),
        ("target_fast", 0., .015), ("target_jump", 1., 0.),
        ("target_strong", 2., 0.), ("target_adapt", 1., .012)
    )],
    *[adaptive(name, level, low, duration, .5, .005, .8)
      for name, level, low, duration in (
        ("target_early", .55, .014, 45), ("target_more", .55, .014, 100),
        ("target_late", .55, .014, 150), ("target_short", .55, .014, 60),
        ("target_small", .55, .005, 75), ("target_larger", .55, .025, 75),
        ("target_hot", .65, .014, 75), ("target_high", .75, .014, 95),
        ("target_cool", .5, .014, 75), ("target_compact", .45, .014, 90)
    )],
    adaptive("sql_high", .65, .5, 4000, .25, .1),
    adaptive("sql_drop", 1., .012, 800, 1., .03),
    adaptive("sql_wide", 1.35, .45, 9500, .3, .06, 1.8),
    adaptive("sql_ramp", 1.8, .16, 6500, .5, .08, 2.),
    adaptive("sql_early", 1., .1, 12000, .8, .04, 1.4),
    adaptive("sql_expand", .7, .5, 450, .75, .23, 1.7),
    adaptive("sql_change", .85, .7, 7000, 2., .07, 1.4),
    adaptive("sql_hold", 1.2, .035, 10500, .1, .015, 1.5),
    fixed(1.5), prefix(1., 2.),
    fixed(.9), fixed(1.1), fixed(.7), fixed(1.2),
    relative("sql_history", 1., .5, cap=1.8),
    relative("sql_history_heat", 1., .5, heating_only=True, cap=1.8),
    relative("sql_ratio", 1., .5, 0., cap=1.8),
    relative("sql_ratio_heat", 1., .5, 0., True, 1.8),
    relative("sql_blend", .9, .5, .5, cap=1.8),
    relative("sql_low", .8, .5, cap=1.6),
    relative("sql_strong", .85, 1., 0., True, 1.8),
    relative("sql_explore", 1.1, .6, cap=1.8),
    relative("ant_recent", 1., 1., 0., True, 2.),
    *[adaptive(f"target_rise_{gain}", .55, .014, 75, gain, 0., .65)
      for gain in (.25, .5, .75, 1.5, 2.5, 3, 4, 5, 6, 8, 10, 12, 15, 20)],
    *[adaptive(f"target_duration_{length}", .55, .014, length, 2., 0., .65)
      for length in (65, 70, 80, 85, 100)],
    relative("ant_double", 1., 2., 0., True, 2.),
    relative("ant_mixed", 1., .5, .5, True, 2.),
    relative("ant_heat", 1.2, .5, 1., True, 2.4),
    relative("ant_fast", 1.2, 1., 0., True, 2.4),
    relative("ant_high", 1.5, .5, 0., False, 3.),
    relative("ant_high_heat", 1.5, .5, 1., True, 3.),
    delayed("ant_hold", 1., 4000, .5, 1., False, 2.),
    delayed("ant_step", 1., 6000, 1., 0., True, 2.),
    fixed(2.), fixed(3.),
    relative("ant_balance", 1.5, .25, 0., False, 3.),
    relative("ant_recency", 1.5, 1., 0., False, 3.),
    relative("ant_combined", 1.5, .5, .5, False, 3.),
    relative("ant_long", 1.5, .5, 1., False, 3.),
    relative("ant_expand", 2., .5, 0., False, 4.),
    relative("ant_cool", 2., -.5, 1., False, 4.),
    relative("ant_pressure", 2., 1., 1., True, 4.),
    relative("ant_peak", 3., .5, 0., False, 6.),
    relative("ant_dampen", 3., -.5, .5, False, 6.),
    delayed("ant_upper", 3., 4000, .5, 1., False, 6.),
    adaptive("sql_smooth", 1., .21, 3200, .5, .045),
    adaptive("sql_balance", .95, .31, 4300, 1., .05),
    adaptive("sql_peak", .85, .21, 5000, .6, .055),
    adaptive("sql_reheat", 1., .15, 5500, 2., .06),
    plateau("sql_step", .95, .2, 6000, .5, .05, 1.2),
    plateau("sql_cycle", .9, .31, 9200, 1., .05, 1.2, 2.),
    plateau("sql_late", 1., .2, 13000, .5, .03, 1.2),
    plateau("sql_short", .96, .14, 4400, .5, .04, 1.2, 2.),
    fixed(.431955), fixed(.85), fixed(.95),
    relative("sql_impulse", .95, 1., 0., True, 1.8),
    relative("sql_signal", .85, 2., 0., True, 1.8),
    relative("sql_feedback", .85, 1., .5, True, 1.8),
    adaptive("sql_time", 1., .266, 4000, 0., 0., 1.),
    adaptive("sql_emphasis", 1., .2, 4000, 3., .05),
    adaptive("sql_steady", 1., .2, 4000, 0., .05),
    adaptive("sql_drift", 1., .16, 3800, 1., .065),
    fixed(.363472),
    plateau("sql_short_time", .96, .14, 4400, 0., 0., 1.2, 2.),
    plateau("sql_equal_time", 1., .19, 4400, 0., 0., 1.2, 2.),
    plateau("sql_short_level", .96, .14, 4400, 0., .04, 1.2, 2.),
    plateau("sql_quick", .96, .10, 3600, .5, .04, 1.2, 2.),
    plateau("sql_extended", .96, .14, 5400, .5, .04, 1.2, 2.),
    delayed("sql_gradual", .85, 2500, .5, 1., False, 1.7),
    delayed("sql_variation", .85, 4500, .5, .5, False, 1.7),
    delayed("sql_mid", .85, 6000, .5, 1., False, 1.7),
    delayed("sql_lift", .85, 6000, 1., 0., True, 1.7),
    delayed("sql_history_step", .85, 8000, .5, 1., True, 1.7),
    delayed("sql_relax", .85, 9000, .25, 1., False, 1.7),
    delayed("sql_medium", .85, 7000, .25, 1., False, 1.7),
    delayed("sql_patient", .85, 10500, .25, 1., False, 1.7),
    delayed("sql_wait", .85, 12000, .25, 1., False, 1.7),
    delayed("sql_end", .85, 14000, .25, 1., False, 1.7),
    delayed("sql_moderate", .85, 9000, .125, 1., False, 1.7),
    delayed("sql_vent", .85, 9000, .375, 1., False, 1.7),
    delayed("sql_tilt", .85, 9000, .25, .5, False, 1.7),
    delayed("sql_ease", .85, 9000, .25, 1., True, 1.7),
    delayed("sql_calm", .85, 9000, .25, 0., False, 1.7),
    delayed("sql_final", .85, 14000, .5, 0., True, 1.7),
    delayed("sql_recent", .85, 9000, .5, 0., False, 1.7),
    delayed("sql_local", .85, 11000, 1., 0., True, 1.7),
    delayed("sql_late_mean", .85, 11000, .5, 1., False, 1.7),
    delayed("sql_late_blend", .85, 11000, .5, .5, False, 1.7),
    fixed(.404235),
    plateau("sql_extended_time", .96, .14, 5400, 0., 0., 1.2, 2.),
    plateau("sql_extended_level", .96, .14, 5400, 0., .04, 1.2, 2.),
    plateau("sql_extended_rise", .96, .14, 5400, .5, 0., 1.2, 2.),
    plateau("sql_duration", .96, .14, 6500, .5, .04, 1.2, 2.),
    plateau("sql_hold_mean", .96, .14, 5400, .5, .04, 1.2, 3.),
    plateau("sql_crest", .96, .14, 5400, 1.5, .04, 1.2, 2.),
    plateau("sql_unit", 1., .14, 5400, .5, .04, 1.2, 2.),
    plateau("sql_fall", .96, .08, 5400, .5, .04, 1.2, 2.),
    plateau("sql_tail", .96, .22, 5400, .5, .04, 1.2, 2.),
    plateau("walk_low", .85, .11, 4000, .35, .025, 1.2, 2.),
    plateau("walk_short", .96, .14, 4400, .2, .01, 1.2, 2.),
    plateau("walk_base", .96, .14, 5400, .18, .02, 1.2, 2.),
    plateau("walk_long", 1., .15, 6800, .25, .02, 1.2, 2.),
    plateau("walk_mild", .8, .12, 6400, 1., .02, 1.2, 3.),
    plateau("walk_slow", .5, .14, 7800, 1., .025, 1., 2.),
    plateau("walk_slow_time", .5, .14, 7800, 0., 0., 1., 2.),
    relative("walk_history", .5, .5, cap=1.5),
    relative("walk_rise", .5, .5, 0., True, 1.5),
    relative("walk_mix", .3, .5, .5, False, 1.2),
    delayed("walk_late", .5, 5000, .5, 1., False, 1.5),
    delayed("walk_lift", .5, 8000, 1., 0., True, 1.5),
    delayed("walk_change", .5, 9000, .25, .5, False, 1.5),
    relative("spring_history", .2, .5),
    relative("spring_local", .2, 1., 0., True),
    relative("spring_mix", .2, .5, .5),
    relative("spring_warm", .3, .5),
    delayed("spring_mid", .2, 3000, .5, 1., False, 1.),
    delayed("spring_jump", .2, 3000, 1., 0., True, 1.),
    delayed("spring_late", .2, 6500, .5, 1., False, 1.),
    delayed("spring_react", .2, 9000, .5, .5, True, 1.),
    adaptive("spring_decay", 1., .12, 2400, 1., .04),
    adaptive("spring_low", .55, .10, 1600, 1., .04),
    adaptive("spring_high", 1., .18, 2200, .5, .05),
    plateau("spring_curve", .7, .11, 3100, .5, .04, 1., 2.),
)}}


def value(q, alpha, log_volume):
    maximum = q.amax(-1)
    residual = (q-maximum.unsqueeze(-1))/alpha.unsqueeze(-1)
    return maximum + alpha*(torch.logsumexp(residual, -1) + log_volume - math.log(q.size(-1)))


@torch.no_grad()
def stein(z, score):
    count = z.shape[-2]
    delta = z.unsqueeze(-2) - z.unsqueeze(-3)
    d2 = delta.square().sum(-1)
    # 对角线全为零。排序后越过这些项，取其余项的下中位数。
    index = count + (count*(count-1)-1)//2
    median = d2.flatten(-2).sort(-1).values[..., index]
    h = (median / math.log(count + 1)).clamp_min(.001)[..., None, None]
    k = (-d2/h).exp()
    return (k[..., None] * (score.unsqueeze(-2) - (2./h[..., None])*delta)).mean(-3)


def combine(x, noise):
    states = x.unsqueeze(-2).expand(-1, -1, noise.shape[-2], -1)
    return torch.cat((states, noise), dim=-1).flatten(1, 2)


class SQL(nn.Module):
    def __init__(self, rows, cfg, space, rng):
        super().__init__()
        self.cfg = cfg
        self.rng = rng
        self.dim, self.scale = space.act, space.scale
        self.actor = MLP(rng, space.obs+space.act, cfg.width, space.act)
        self.critic = MLP(rng, space.obs+space.act, cfg.width, 1)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.schedule = Scheduler(rows, rng.device)
        self.pi_opt = Adam(self.actor.parameters(), lr=cfg.actor_lr, capturable=True, fused=True)
        self.q_opt = Adam(self.critic.parameters(), lr=cfg.critic_lr, capturable=True, fused=True)
        self.log_volume = self.dim * math.log(2*self.scale)
        noise = torch.randn(16, self.dim, generator=torch.Generator().manual_seed(0))
        self.register_buffer("mean_noise", torch.cat((noise, -noise)).to(rng.device))

    @torch.no_grad()
    def act(self, obs, deterministic):
        if self.cfg.obs_scale != 1.:
            obs = obs*self.cfg.obs_scale
        m, b = obs.shape[:2]
        if deterministic:
            noise = self.mean_noise.expand(m, b, -1, -1)
            latent = self.actor(combine(obs, noise)).view(m, b, -1, self.dim)
            return self.scale * latent.tanh().mean(2)
        noise = self.rng.random(b, self.dim, normal=True)
        return self.scale*self.actor(torch.cat((obs, noise), dim=2)).tanh()

    def update(self, batch):
        x, action, xn, reward, discount = batch
        m, b = x.shape[:2]
        with torch.no_grad():
            choices = self.scale * (2*self.rng.random(b, self.cfg.particles, self.dim)-1.)
            candidates = self.target(combine(xn, choices)).view(m, b, -1)
            v = value(candidates, self.schedule.weight, self.log_volume)
        q = self.critic(torch.cat((x, action), dim=2)).squeeze(2)
        alpha = self.schedule.update(q.detach() - (reward + discount*v))
        target = reward + discount*value(candidates, alpha, self.log_volume)
        q_loss = (q-target).square().mean(1)
        optimize(self.q_opt, q_loss)
        noise = self.rng.random(b, self.cfg.kernel, self.dim, normal=True)
        latent = self.actor(combine(x, noise)).view(m, b, -1, self.dim)
        source = latent.detach().requires_grad_(True)
        energy = self.critic(combine(x, self.scale*source.tanh()), freeze=True).view(m, b, -1)
        log_jac = 2 * (math.log(2.) - source - F.softplus(-2*source))
        logp = energy / alpha.unsqueeze(2) + log_jac.sum(-1)
        score = torch.autograd.grad(logp.sum(), source)[0]
        direction = stein(source, score)
        pi_loss = -(latent*direction).sum(-1).mean((1, 2))
        optimize(self.pi_opt, pi_loss)
        polyak(self.critic, self.target, self.cfg.tau)
        return q_loss.detach(), pi_loss.detach()
