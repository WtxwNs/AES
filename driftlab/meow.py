import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .batch import MLP, optimize, polyak
from .control import SAC_RULES, Scheduler, adaptive, calibrated, delayed, fixed, plateau, prefix, relative, survival


MEOW_RULES = {**SAC_RULES, **{r.name: r for r in (
    fixed(.1), fixed(.15), fixed(.25), fixed(.3), fixed(.5), fixed(1.), prefix(.4), prefix(.7),
    adaptive("soft", .4, .05, 1100, .8, .04),
    adaptive("flow", .5, .06, 4000, .4, .08),
    adaptive("hold", .3, .12, 6000, .25, .04),
    adaptive("expand", .05, .03, 400, .6, .18),
    adaptive("expand_low", .05, .03, 400, .6, .06),
    adaptive("broad", 1., .14, 2000, .2, .12),
    adaptive("broad_time", 1., .14, 2000, 0., 0.),
    adaptive("soft_hold", .225, .135, 6200, .15, .022),
    adaptive("fast_hold", .32, .15, 1700, .12, .02),
    adaptive("flow_anneal", .28, .10, 13000, .1, .02),
    adaptive("flow_heat", .18, .16, 4500, .1, .044),
    adaptive("flow_td", .22, .18, 6000, .7, .012),
    adaptive("flow_cool", .35, .09, 8500, .14, .018),
    prefix(.12), prefix(.16), prefix(.25),
    fixed(.225), fixed(.275), fixed(.18), fixed(.35),
    plateau("flow_long", .226, .095, 17000, .15, .02, .35),
    plateau("flow_center", .226, .125, 10500, .15, .02, .35),
    plateau("flow_late", .226, .12, 21500, .15, .02, .35),
    plateau("flow_short", .226, .13, 5800, .15, .02, .35),
    plateau("flow_retain", .226, .155, 15000, .15, .02, .35),
    plateau("flow_deep", .226, .05, 17500, .20, .02, .35),
    plateau("flow_roll", .18, .085, 18250, .30, .018, .32),
    plateau("flow_raise", .275, .14, 16000, .25, .02, .45),
    plateau("flow_rapid", .45, .158, 4600, .22, .024, .60),
    plateau("flow_high", .50, .125, 11000, .15, .025, .70),
    plateau("flow_hot", .80, .145, 6800, .12, .025, .95),
    plateau("flow_init", .20, .098, 13500, .6, .008, .35),
    plateau("flow_wide", .295, .10, 9200, .30, .017, .5),
    plateau("flow_mild", .22, .17, 12300, .5, .005, .35),
    fixed(.19), fixed(.21), fixed(.17),
    relative("flow_history", .2, .5),
    relative("flow_history_heat", .2, .5, heating_only=True),
    relative("flow_ratio", .2, .5, 0.),
    relative("flow_ratio_heat", .2, .5, 0., True),
    relative("flow_agile", .2, 1., 0.),
    relative("flow_relax", .2, .25),
    relative("flow_blend", .2, .5, .5),
    relative("flow_high_base", .24, .5),
    relative("flow_low_base", .17, .5),
    relative("flow_jump", .175, 1., 0., True),
    relative("flow_strong", .18, 1., 1.),
    relative("flow_jump_low", .16, 1., 0., True),
    relative("flow_jump_high", .19, 1., 0., True),
    relative("flow_jump_base", .2, 1., 0., True),
    relative("flow_double", .175, 2., 0., True),
    relative("flow_surge", .175, 4., 0., True),
    relative("flow_wave", .18, 2., 0., True),
    relative("flow_slight", .175, .5, 0., True),
    relative("flow_drift", .19, 2., 0., True),
    relative("flow_close", .175, 1., .2, True),
    relative("flow_long_jump", .175, .5, 1., True),
    relative("flow_double_base", .2, 2., 0., True),
    relative("flow_double_low", .16, 2., 0., True),
    fixed(.16), fixed(.163406), fixed(.178884),
    relative("flow_tiny", .15, 1., 0., True),
    relative("flow_bump", .165, 1., 0., True),
    relative("flow_small", .16, .5, 0., True),
    relative("flow_high_gain", .16, 4., 0., True),
    relative("flow_mix", .16, 1., .2, True),
    relative("flow_delay", .16, .5, 1., True),
    delayed("flow_early_mean", .18, 1500, .5, 1., False, .72),
    delayed("flow_early_jump", .18, 1500, 1., 0., True, .72),
    delayed("flow_early_mix", .18, 1500, .5, .5, False, .72),
    delayed("flow_mid_mean", .18, 4000, .5, 1., False, .72),
    delayed("flow_mid_soft", .18, 4000, .25, 1., False, .72),
    delayed("flow_mid_base", .18, 4000, .5, 0., False, .72),
    delayed("flow_mid_jump", .18, 4000, 1., 0., True, .72),
    delayed("flow_late_mean", .18, 7500, .5, 1., False, .72),
    delayed("flow_late_jump", .18, 7500, 1., 0., True, .72),
    delayed("flow_late_mix", .18, 7500, .5, .5, False, .72),
    delayed("flow_relief", .18, 4000, .5, .5, False, .72),
    delayed("flow_smooth", .18, 6000, .25, .5, True, .72),
    delayed("flow_after", .18, 9000, .25, 1., False, .72),
    delayed("flow_hold", .18, 12000, .5, .5, True, .72),
    delayed("flow_ease", .18, 15000, .5, 1., False, .72),
    delayed("flow_learned", .18, 16000, .25, 1., True, .72),
    delayed("flow_stable", .18, 18000, .5, 0., False, .72),
    delayed("flow_wait", .18, 22000, .25, 1., False, .72),
    delayed("flow_late_local", .18, 22000, 1., 0., True, .72),
    delayed("flow_final", .18, 26000, .25, .5, True, .72),
    calibrated("flow_calibrated", .16, .20, 1500, 1.15, .10),
    calibrated("flow_calibrated_hot", .16, .25, 1500, 1.15, .10),
    calibrated("flow_calibrated_high", .16, .30, 1500, 1.15, .10),
    calibrated("flow_calibrated_soft", .16, .20, 1500, 1.15, .16),
    calibrated("flow_calibrated_wide", .16, .28, 1500, 1.15, .16),
    calibrated("flow_calibrated_fast", .16, .20, 1000, 1.15, .10),
    calibrated("flow_calibrated_slow", .16, .20, 2500, 1.15, .10),
    calibrated("flow_calibrated_late", .16, .20, 4000, 1.15, .10),
    calibrated("flow_calibrated_jump", .175, .2, 1500, 1.15, .10),
    calibrated("flow_calibrated_base", .18, .2, 1500, 1.15, .10),
    relative("stride_rise", .3, .5, 1., True),
    relative("stride_history", .3, .5),
    relative("stride_soft", .25, .5),
    relative("stride_local", .3, 1., 0., True),
    relative("stride_blend", .3, .5, .5),
    relative("stride_high", .4, .5),
    delayed("stride_start", .3, 1500, .5, 1., False, 1.),
    delayed("stride_delay", .3, 4000, .5, 1., False, 1.),
    delayed("stride_jump", .3, 4000, 1., 0., True, 1.),
    delayed("stride_late", .3, 8000, .5, 1., False, 1.),
    delayed("stride_react", .3, 12000, .5, .5, True, 1.),
    delayed("stride_end", .3, 16000, .5, 1., False, 1.),
    relative("stride_mild", .3, .5, 0., True),
    relative("stride_intense", .3, 1.5, 0., True),
    relative("stride_double", .3, 2., 0., True),
    relative("stride_both", .3, 1., 0., False),
    relative("stride_short", .3, 1., .2, True),
    relative("stride_long", .3, .25, 1., False),
    delayed("stride_first", .3, 1500, 1., 0., True, 1.),
    delayed("stride_local_mid", .3, 8500, 1., 0., True, 1.),
    delayed("stride_local_late", .3, 16000, 1., 0., True, 1.),
    delayed("stride_balance", .3, 18000, .5, .5, True, 1.),
    delayed("stride_final", .3, 22000, .25, 1., False, 1.),
    delayed("stride_gentle", .3, 25500, .25, 1., False, 1.),
    calibrated("flow_prior", .16, .2, 1500, 1.22, .1, history_first=True),
    calibrated("flow_prior_small", .14, .2, 1500, 1.22, .1, history_first=True),
    calibrated("flow_prior_mild", .18, .2, 1500, 1.22, .1, history_first=True),
    calibrated("flow_prior_wide", .16, .2, 1500, 1.22, .15, history_first=True),
    calibrated("flow_prior_fast", .16, .2, 1000, 1.22, .1, history_first=True),
    calibrated("flow_prior_early", .16, .2, 2000, 1.22, .1, history_first=True),
    calibrated("flow_prior_mid", .16, .2, 4000, 1.22, .1, history_first=True),
    calibrated("flow_prior_soft", .175, .2, 1500, 1.22, .08, .5, history_first=True),
    calibrated("flow_prior_warm", .175, .2, 1500, 1.22, .10, history_first=True),
    calibrated("flow_prior_strong", .16, .2, 1500, 1.22, .1, 2., history_first=True),
    survival("survival_late", .18, .30, .010, 24000, .5),
    survival("survival_jump", .18, .32, .012, 12500, 1.),
    survival("survival_mean", .18, .30, .008, 5000, .5, 1., False),
    survival("survival_blend", .18, .34, .012, 6000, .5, .5, False),
    survival("survival_low", .16, .30, .006, 0, .75),
    survival("survival_fast", .16, .34, .010, 0, 1.25),
    survival("survival_local", .175, .28, .010, 0, 1.5),
    survival("survival_only", .175, .28, .010, 0, 0.),
    relative("flow_td_only", .175, 1.5, 0., True, .8),
    fixed(.307066), fixed(.442),
    delayed("jump_late", .442, 22000, 1., 0., True, 1.),
    delayed("jump_mid", .442, 14000, .5, .5, False, 1.),
    delayed("jump_local", .442, 16000, 1., 0., False, 1.),
    delayed("jump_history", .442, 18000, .5, 1., True, 1.),
    delayed("jump_gentle", .442, 25500, .25, 1., False, 1.),
    relative("jump_rise", .442, 1., 0., True),
    relative("jump_mean", .442, .5),
    relative("jump_blend", .442, .5, .5, True),
    relative("jump_sqrt", .442, .5, 0., False),
    relative("jump_power", .442, 1.5, 0., True),
    delayed("jump_early", .442, 1500, .5, 1., True, 1.),
    delayed("jump_brief", .442, 2500, .25, .5, True, 1.),
    delayed("jump_react", .442, 3000, 1., 0., True, 1.),
    delayed("jump_warm", .442, 4000, .5, .5, False, 1.),
    delayed("jump_smooth", .442, 5000, .25, 1., False, 1.),
    delayed("jump_rapid", .442, 1000, .5, 1., True, 1.),
    delayed("jump_light", .442, 1500, .25, 1., True, 1.),
    delayed("jump_active", .442, 1500, .75, 1., True, 1.),
    delayed("jump_first", .442, 2000, .5, 1., True, 1.),
    delayed("jump_short", .442, 1500, .5, .5, True, 1.),
    delayed("jump_bias", .442, 21500, .25, 1., False, 1.),
    delayed("jump_last", .442, 24500, .5, 1., False, 1.),
    delayed("jump_mix", .442, 24500, .5, .5, True, 1.),
    delayed("jump_wait", .442, 27000, .5, 0., True, 1.),
    delayed("jump_blended", .442, 27000, .25, .5, False, 1.),
    survival("jump_high", .442, .55, .01, 0, .5),
    survival("jump_hazard", .442, .62, .025, 0, 0.),
    survival("jump_guard", .442, .70, .025, 0, .25, 1., False),
    survival("jump_safety", .442, .60, .012, 5500, 1.),
    survival("jump_frequency", .442, .80, .06, 0, .5),
    fixed(.06), fixed(.09), fixed(.12),
    relative("goal_flow_up", .05, .5, 0., True),
    relative("goal_flow_step", .05, 1., 0., True),
    relative("goal_flow_jump", .05, .5, 1., True),
    relative("goal_flow_recent", .05, .5, 0., False),
    *[relative(f"goal_flow_{int(level*1000)}_{power}", level, power, 0., False)
      for level in (.04, .05, .06, .08)
      for power in (.125, .25, .375, .75, 1.) if level != .08 or power != 1.],
    *[delayed(f"goal_track_{step}_{int(100*power)}", .037574, step, power, 0., False, 1.)
      for step in (0, 250, 750, 1500, 3000, 5000)
      for power in (.25, .5, .75, 1.)],
    *[delayed(f"goal_refine_{step}_{eighths}", .037574, step, eighths/8., 0., False, 1.)
      for step in (500, 625, 700, 750, 800, 875, 1000, 1250) for eighths in (1, 3, 5)],
    relative("goal_flow_prior", .08, .5, 1., False),
    relative("goal_flow_high", .1, .5, 1., True),
    delayed("goal_flow_delay", .05, 800, .5, .5, True, .5),
    delayed("goal_flow_local", .05, 1800, .5, 0., False, .5),
    delayed("goal_flow_late", .05, 3200, .25, 1., False, .5),
    adaptive("goal_flow_soft", .2, .04, 100, 1., .01, .4),
    adaptive("goal_flow_fast", .3, .045, 160, .5, .005, .5),
    adaptive("goal_flow_mild", .12, .04, 350, .3, .01, .25),
    adaptive("goal_flow_return", .5, .03, 400, 1., .025, .6),
    adaptive("goal_flow_long", .3, .05, 1400, 1., .005, .5),
    adaptive("goal_flow_taper", .14, .025, 650, .2, .032, .35),
    survival("survival_slow", .18, .31, .005, 22000, .5, .5),
    survival("survival_history", .20, .28, .016, 0, .45, 1., False),
    survival("survival_early", .18, .30, .015, 3500, .35, 1., False),
)}}


class Energy(nn.Module):
    def __init__(self, space, cfg, rng):
        super().__init__()
        self.dim = space.act
        self.scale = space.scale
        self.std_head = MLP(rng, space.obs, cfg.width, self.dim, "silu", .05)
        self.offsets = nn.ModuleList([MLP(rng, space.obs, cfg.width, 1, "silu") for _ in range(2)])
        self.translate = nn.ModuleList([MLP(rng, space.obs+self.dim, cfg.width, self.dim, "silu", .1)
                                        for _ in range(2)])
        even = (torch.arange(self.dim, device=rng.device) % 2).float()
        self.register_buffer("masks", torch.stack([even, 1.-even]))

    def log_std(self, x):
        return -1.45 + 1.4*self.std_head(x).tanh()

    def action(self, x, noise):
        if noise is None:
            z = x.new_zeros((*x.shape[:2], self.dim))
        else:
            z = noise*self.log_std(x).exp()
        for idx in (0, 1):
            mask = self.masks[idx]
            h = self.translate[idx](torch.cat((x, z*mask), dim=2))
            z = z + (1-mask)*h
        return z.tanh()*self.scale

    def values(self, x):
        shift = torch.cat([f(x) for f in self.offsets], dim=2)
        log_z = (self.log_std(x)+.5*math.log(2.*math.pi)).sum(2, keepdim=True)
        return shift + log_z

    def q(self, x, action):
        z = torch.atanh((action/self.scale).clamp(-.99999, .99999))
        log_jac = (2.*(math.log(2.) - z - F.softplus(-2*z)) + math.log(self.scale)).sum(2)
        for idx in (1, 0):
            mask = self.masks[idx]
            h = self.translate[idx](torch.cat((x, z*mask), dim=2))
            z = z - (1-mask)*h
        exponent = -.5*(z*(-self.log_std(x)).exp()).square().sum(2)
        shift = torch.cat([f(x) for f in self.offsets], dim=2)
        return shift + (exponent-log_jac).unsqueeze(2)


class MEow(nn.Module):
    def __init__(self, rows, cfg, space, rng):
        super().__init__()
        self.cfg = cfg
        self.rng = rng
        self.energy = Energy(space, cfg, rng)
        self.target = deepcopy(self.energy).requires_grad_(False)
        self.schedule = Scheduler(rows, rng.device)
        self.opt = Adam(self.energy.parameters(), lr=cfg.critic_lr, capturable=True, fused=True)

    @torch.no_grad()
    def act(self, obs, deterministic):
        if self.cfg.obs_scale != 1.:
            obs = obs*self.cfg.obs_scale
        noise = None if deterministic else self.rng.random(obs.shape[1], self.energy.dim, normal=True)
        return self.energy.action(obs, noise)

    def update(self, batch):
        x, a, xn, reward, discount = batch
        with torch.no_grad():
            continuation = discount * self.target.values(xn).amin(2)
        q = self.energy.q(x, a)
        delta = q.detach() - continuation.unsqueeze(2)
        done = discount == 0 if self.schedule.survival else None
        alpha = self.schedule.update(self.schedule.weight.unsqueeze(2)*delta - reward.unsqueeze(2), terminated=done)
        target = reward + alpha * continuation
        loss = (alpha.unsqueeze(2)*q - target.unsqueeze(2)).square().mean((1, 2))
        optimize(self.opt, loss, 30.)
        polyak(self.energy, self.target, self.cfg.tau)
        return (loss.detach(),)
