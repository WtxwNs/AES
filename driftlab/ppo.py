import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam

from .batch import Graph, MLP, optimize
from .control import Scheduler, adaptive, delayed, fixed, onset, plateau, prefix, relative
from .toy import Toy


PPO_RULES = {r.name: r for r in (
    fixed(0.), fixed(.001), fixed(.001735), fixed(.003), fixed(.01), fixed(.01725), fixed(.03), fixed(.05), fixed(.1),
    prefix(.003, .1), prefix(.01, .1), prefix(.03, .1), prefix(.1, .1),
    prefix(.001, .1), prefix(.005, .1), prefix(.015, .1), prefix(.02, .1),
    prefix(.04, .1), prefix(.05, .1), prefix(.06, .1), prefix(.08, .1),
    adaptive("ppo_fast", .03, .0002, 200, 3., .001, .08),
    adaptive("ppo_fast_time", .03, .0002, 200, 0., 0., .08),
    adaptive("goal_td_time", .04, .0002, 512, 0., 0., .1),
    fixed(.007439), fixed(.002831),
    *[adaptive(f"goal_td_mix_{duration}_{gain}", .04, .0002, duration, gain, .001, .1)
      for duration in (384, 448, 512, 576, 640)
      for gain in (1, 2, 4)],
    adaptive("goal_td_recent", .04, .0002, 512, 3., .003, .1),
    adaptive("goal_td_direct", .04, .0002, 512, 3., 0., .1),
    adaptive("ppo_pulse_time", .025, .0008, 1350, 0., 0., .08),
    adaptive("ppo_fast_soft", .03, .0002, 200, 1., .001, .08),
    adaptive("ppo_fast_strong", .03, .0002, 200, 6., .001, .08),
    adaptive("ppo_fast_jump", .03, .0002, 200, 3., .004, .08),
    adaptive("ppo_fast_scale", .03, .0002, 200, 3., .015, .08),
    adaptive("ppo_fast_early", .03, .0002, 100, 3., .001, .08),
    adaptive("ppo_fast_long", .03, .0002, 350, 3., .001, .08),
    adaptive("ppo_fast_high", .05, .0002, 200, 3., .001, .08),
    adaptive("ppo_fast_low", .015, .0002, 200, 3., .001, .08),
    *[adaptive(f"goal_td_{int(level*1000)}_{period}", level, .0002, period, 3., .001, .1)
      for level in (.005, .01, .02, .025, .04)
      for period in (64, 128, 256, 512)],
    *[onset(f"goal_explore_{int(start*1000)}_{step}", start, .08, step)
      for start in (0., .003, .01, .015, .03)
      for step in (64, 128, 256, 384)],
    *[adaptive(f"goal_pulse_{int(level*1000)}_{power}", level, .0008, 1350, power, .005, .1)
      for level in (.005, .01, .015, .02, .03)
      for power in (1, 2, 4, 8)],
    adaptive("ppo_mid", .06, .001, 700, 3., .004, .1),
    adaptive("ppo_slow", .1, .003, 1800, 3., .006, .1),
    adaptive("ppo_jump", .02, .0003, 400, 10., .005, .1),
    adaptive("ppo_soft", .006, .0001, 200, 4., .0005, .03),
    adaptive("ppo_td", .01, .0005, 160, 4., .028, .1),
    adaptive("ppo_entropy", .04, .006, 600, 2., .055, .1),
    adaptive("ppo_decay", .1, .0001, 400, 0., 0., .1),
    fixed(.02), fixed(.025), fixed(.04), fixed(.002), fixed(.015),
    adaptive("ppo_small", .004, .0004, 240, 1.5, .002, .03),
    adaptive("ppo_signal", .002, .0002, 700, 2., .004, .025),
    adaptive("ppo_pulse", .025, .0008, 1350, 3., .005, .08),
    adaptive("ppo_stable", .015, .001, 1600, 1.5, .025, .06),
    adaptive("ppo_mild", .003, .002, 800, 1., .035, .05),
    adaptive("ppo_noise", .009, .006, 450, 2., .04, .06),
    adaptive("ppo_rise", .006, .005, 200, 1.5, .052, .06),
    adaptive("ppo_decay_td", .045, .001, 1800, 3., .003, .07),
    plateau("ppo_long", .026, .001, 5400, 1.5, .004, .06),
    plateau("ppo_start", .028, .0002, 1500, 1., .0025, .05),
    plateau("ppo_bridge", .022, .001, 3100, 1.25, .008, .055),
    plateau("ppo_late", .015, .002, 5900, .8, .01, .05),
    plateau("ppo_wide", .032, .0005, 3650, 1.5, .005, .07),
    plateau("ppo_fast_low", .005, .0002, 1800, 2., .002, .02),
    relative("ppo_history", .03, .5, cap=.1),
    *[relative(name, level, power, blend, up, .1)
      for name, level, power, blend, up in (
        ("goal_history", .015, .5, 1., False), ("goal_recent", .015, .5, 0., False),
        ("goal_blend", .015, .5, .5, False), ("goal_local", .015, 1., 0., True),
        ("goal_power", .015, 1., 1., False), ("goal_soft", .015, .25, 1., False),
        ("goal_feedback", .025, .5, 1., False), ("goal_present", .025, .5, 0., False),
        ("goal_mean", .05, .5, 1., False), ("goal_rise", .03, .5, 0., True),
        ("goal_taper", .1, .5, 1., False), ("goal_light", .003, .5, 1., False)
    )],
    *[delayed(name, .015, steps, power, blend, False, .1)
      for name, steps, power, blend in (
        ("goal_first", 32, .5, 1.), ("goal_second", 64, .5, 1.),
        ("goal_third", 128, .5, 1.), ("goal_fourth", 192, .5, 1.),
        ("goal_fifth", 256, .5, 1.), ("goal_sixth", 320, .5, 1.),
        ("goal_act", 128, .5, .5), ("goal_direct", 192, 1., 0.)
    )],
    relative("stride_mean", .01, .5, cap=.1),
    relative("stride_low", .01, .25, cap=.1),
    relative("stride_mild", .03, .4, cap=.1),
    relative("stride_signal", .03, .6, cap=.1),
    relative("stride_center", .02, .5, cap=.1),
    relative("stride_center_soft", .02, .25, cap=.1),
    relative("stride_center_fast", .02, 1., cap=.1),
    relative("stride_center_local", .02, .5, 0., cap=.1),
    relative("stride_center_blend", .02, .5, .5, cap=.1),
    *[delayed(f"stride_center_{step}", .02, step, .5, 1., False, .1)
      for step in (1600, 3200, 4800)],
    relative("stride_mixed", .03, .5, .75, cap=.1),
    delayed("stride_local", .01, 1600, .5, 0., False, .1),
    delayed("stride_early", .01, 1600, .5, 1., False, .1),
    delayed("stride_medium", .01, 3200, .5, 1., False, .1),
    delayed("stride_final", .01, 4800, .5, 1., False, .1),
    relative("ppo_history_heat", .03, .5, heating_only=True, cap=.1),
    relative("ppo_ratio", .03, .5, 0., cap=.1),
    relative("ppo_ratio_heat", .03, .5, 0., True, .1),
    relative("ppo_low", .003, .5, cap=.1),
    relative("ppo_low_heat", .003, .5, heating_only=True, cap=.1),
    relative("ppo_low_ratio", .003, .5, 0., cap=.1),
    relative("ppo_blend", .025, .5, .5, cap=.1),
    relative("ppo_blend_heat", .015, .5, .5, True, .1),
    relative("ppo_high", .04, .5, cap=.1),
    relative("ppo_high_ratio", .035, 1., cap=.1),
    relative("ppo_linear", .025, 1., 0., cap=.1),
    fixed(.005), fixed(.035), fixed(.012),
    prefix(.002, .1), prefix(.0025, .1), prefix(.0035, .1), prefix(.004, .1),
    prefix(.006, .1), prefix(.008, .1), prefix(.012, .1), prefix(.018, .1),
    prefix(.022, .1), prefix(.024, .1), prefix(.025, .1), prefix(.026, .1),
    prefix(.028, .1), prefix(.032, .1), prefix(.034, .1), prefix(.035, .1),
    prefix(.036, .1), prefix(.038, .1), prefix(.045, .1), prefix(.055, .1),
    delayed("ppo_after_short", .03, 800, .5, 0., False, .1),
    delayed("ppo_after_mean", .03, 800, .5, 1., False, .1),
    delayed("ppo_after_blend", .03, 800, .5, .5, False, .1),
    delayed("ppo_after_heat", .03, 800, .5, .5, True, .1),
    delayed("ppo_after_step", .03, 800, 1., 0., True, .1),
    delayed("ppo_after_signal", .03, 800, 1., 1., False, .1),
    delayed("ppo_mid_short", .03, 1800, .5, 0., False, .1),
    delayed("ppo_mid_mean", .03, 1800, .5, 1., False, .1),
    delayed("ppo_mid_heat", .03, 1800, .5, .5, True, .1),
    delayed("ppo_mid_step", .03, 1800, .5, 0., True, .1),
    delayed("ppo_mid_signal", .03, 1800, 1., 1., False, .1),
    delayed("ppo_mid_pulse", .03, 1800, 1., 1., True, .1),
    delayed("ppo_late_short", .03, 3200, .5, 0., False, .1),
    delayed("ppo_late_mean", .03, 3200, .5, 1., False, .1),
    onset("explore_early", 0., .003, 1600),
    onset("explore_mid", 0., .003, 3200),
    onset("explore_mid_high", 0., .03, 3200),
    onset("explore_mid_low", 0., .0005, 3200),
    onset("explore_mid_fast", 0., .01, 3200, 1., 0.),
    onset("explore_late", 0., .003, 4800),
    onset("explore_late_high", 0., .03, 4800),
    onset("explore_late_low", 0., .0005, 4800),
    onset("explore_late_fast", 0., .01, 4800, 1., 0.),
    onset("explore_last", 0., .003, 6400),
    onset("explore_last_high", 0., .03, 6400),
    onset("explore_last_low", 0., .0005, 6400),
    *[onset(f"explore_after_{step}_{micro}", 0., micro/1.e6, step)
      for step in (5120, 5760, 6720, 7680)
      for micro in (250, 750, 1500, 3000)],
    *[onset(f"switch_{step}_{micro}", 0., micro/1.e6, step, power=0.)
      for step in (5120, 5760, 6720, 7680)
      for micro in (250, 750, 1500, 3000)],
    delayed("ppo_late_heat", .03, 3200, .5, .5, True, .1),
    delayed("ppo_late_step", .03, 3200, 1., 0., True, .1),
    delayed("ppo_late_signal", .03, 3200, 1., 1., False, .1),
    delayed("ppo_late_soft", .03, 3200, .25, 1., False, .1),
    delayed("ppo_late_blend", .03, 3200, 1., .5, False, .1),
    fixed(.02711),
    delayed("ppo_late_gentle", .03, 3200, .4, 1., False, .1),
    delayed("ppo_late_high", .03, 3200, .6, 1., False, .1),
    delayed("ppo_late_mid", .03, 3200, .5, .5, False, .1),
    delayed("ppo_late_wave", .03, 3200, .5, .75, False, .1),
)}


class Moments(nn.Module):
    def __init__(self, m, dim, device):
        super().__init__()
        self.register_buffer("mean", torch.zeros((m, 1, dim), device=device))
        self.register_buffer("var", torch.ones((m, 1, dim), device=device))
        self.register_buffer("n", torch.full((), 1e-4, device=device))

    @torch.no_grad()
    def observe(self, x):
        var, mean = torch.var_mean(x, 1, unbiased=False, keepdim=True)
        self.n.add_(x.shape[1])
        f = x.shape[1]/self.n
        delta = mean-self.mean
        self.var.lerp_(var, f).add_(f*(1-f)*delta.square())
        self.mean.lerp_(mean, f)

    def forward(self, x):
        return ((x - self.mean)*torch.rsqrt(self.var+1e-8)).clamp(-10, 10)


class PPO(nn.Module):
    def __init__(self, rows, cfg, space, rng):
        super().__init__()
        self.cfg, self.rng, self.scale = cfg, rng, space.scale
        self.actor = MLP(rng, space.obs, cfg.width, space.act, "tanh", .01, True)
        self.critic = MLP(rng, space.obs, cfg.width, 1, "tanh", 1., True)
        self.log_std = nn.Parameter(torch.full((len(rows), 1, space.act),
                                               cfg.ppo_log_std, device=rng.device))
        self.states = Moments(len(rows), space.obs, rng.device)
        self.rewards = Moments(len(rows), 1, rng.device)
        self.schedule = Scheduler(rows, rng.device)
        self.lr = torch.tensor(cfg.actor_lr, device=rng.device)
        self.opt = Adam(self.parameters(), lr=self.lr, eps=1e-5, fused=True, capturable=True)

    @torch.no_grad()
    def act(self, obs, deterministic):
        mu = self.actor(self.states(obs))
        if not deterministic:
            mu = mu + self.log_std.exp()*self.rng.random(*mu.shape[1:], normal=True)
        return mu.tanh()*self.scale

    def logp(self, z, mu):
        noise = (z-mu)*(-self.log_std).exp()
        return (-.5*noise.square()-self.log_std).sum(2)

    def update(self, batch):
        obs, z, old_lp, old_v, td, adv, returns = batch.split(self.splits, dim=2)
        mu = self.actor(obs)
        # 采样动作的 tanh 变换在重要性比率中抵消，熵使用变换后的动作密度。
        ratio = (self.logp(z, mu) - old_lp.squeeze(2)).exp()
        a = adv.squeeze(2)
        a = (a-a.mean(1, keepdim=True))/(a.std(1, unbiased=False, keepdim=True)+1e-8)
        policy_loss = -torch.minimum(a*ratio, a*ratio.clamp(.8, 1.2)).mean(1)
        v = self.critic(obs)
        v_clip = old_v + (v-old_v).clamp(-.2, .2)
        v_loss = .5*torch.maximum((v-returns).square(), (v_clip-returns).square()).mean((1, 2))
        coef = self.schedule.update(td-v.detach())
        u = mu + self.log_std.exp()*self.rng.random(*mu.shape[1:], normal=True)
        log_jac = 2*(math.log(2.) - u - F.softplus(-2*u)) + math.log(self.scale)
        entropy = (self.log_std+log_jac+.5*math.log(2*math.pi*math.e)).sum(2).mean(1)
        loss = policy_loss + .5*v_loss - coef.squeeze(1)*entropy
        optimize(self.opt, loss, .5)
        return loss.detach()


def train_ppo(cfg, env, agent, rng, evaluator):
    m, n, d, a = env.m, env.copies, env.obs, env.act
    steps = cfg.rollout
    size = n*steps
    if cfg.steps%size or cfg.every%size or size%cfg.minibatches or cfg.warmup != 0:
        raise ValueError("PPO 需要完整轨迹批次，预热步数应当为零")
    on_gpu = isinstance(env, Toy)
    obs = env.reset(0).clone() if on_gpu else env.reset(0).cuda()
    frame = torch.empty((m, n, 2*d+3), device="cuda")
    history = torch.empty((m, steps, n, 2*d+a+3), device="cuda")
    index = torch.zeros((1,), device="cuda", dtype=torch.long)
    discounted = torch.zeros((m, n), device="cuda")
    agent.splits = [d, a, 1, 1, 1, 1, 1]
    z = torch.empty((m, n, a), device="cuda")
    mini = torch.empty((m, size//cfg.minibatches, sum(agent.splits)), device="cuda")

    @torch.no_grad()
    def decide():
        mu = agent.actor(agent.states(obs))
        z.copy_(mu + agent.log_std.exp()*rng.random(n, a, normal=True))
        return agent.scale*z.tanh()

    @torch.no_grad()
    def record():
        data = torch.cat((obs, z, frame[..., :d+3]), dim=2)
        history.index_copy_(1, index, data.unsqueeze(1))
        index.add_(1).remainder_(steps)
        obs.copy_(frame[..., d+3:])

    @torch.no_grad()
    def targets():
        raw, latent, final, r, term, trunc = history.flatten(1, 2).split([d, a, d, 1, 1, 1], dim=2)
        x = agent.states(raw)
        old_lp = agent.logp(latent, agent.actor(x)).unsqueeze(2)
        v = agent.critic(x)
        nv = agent.critic(agent.states(final))
        continuing = (1-term)*(1-trunc)
        mask = continuing.view(m, steps, n)
        reward = r.reshape(m, steps, n)
        rolling = torch.empty_like(reward)
        for t in range(steps):
            discounted.mul_(cfg.gamma).add_(reward[:, t])
            rolling[:, t].copy_(discounted)
            discounted.mul_(mask[:, t])
        agent.rewards.observe(rolling.reshape(m, size, 1))
        scaled_r = (r*torch.rsqrt(agent.rewards.var+1e-8)).clamp(-10., 10.)
        td = scaled_r + cfg.gamma*(1-term)*nv
        delta = (td-v).view(m, steps, n)
        gae = torch.empty_like(delta)
        total = torch.zeros_like(discounted)
        for t in range(steps-1, -1, -1):
            total = delta[:, t] + cfg.gamma*.95*mask[:, t]*total
            gae[:, t].copy_(total)
        adv = gae.reshape(m, size, 1)
        agent.states.observe(raw)
        return torch.cat((x, latent, old_lp, v, td, adv, v+adv), dim=2)

    @torch.no_grad()
    def toy_step():
        # 保留采样时的状态，环境更新后再把下一状态写入 obs。
        frame.copy_(env.training_step(decide(), rng))
        record()

    policy = Graph(toy_step if on_gpu else decide, rng.gens, not cfg.eager)
    remember = Graph(record, [], not cfg.eager)
    compute = Graph(targets, [], not cfg.eager)
    learn = Graph(lambda: agent.update(mini), rng.gens, not cfg.eager)
    evaluator.record(0, env)
    for start in range(0, cfg.steps, size):
        for offset in range(0, size, n):
            action = policy()
            if not on_gpu:
                transition, _ = env.step(action, start+offset)
                frame.copy_(transition, non_blocking=True)
                remember()
        data = compute()
        agent.lr.fill_(cfg.actor_lr*(1.-start/cfg.steps))
        for _ in range(cfg.epochs):
            idx = rng.random(size).argsort(1)
            ordered = data.gather(1, idx.unsqueeze(2).expand_as(data))
            for part in ordered.chunk(cfg.minibatches, dim=1):
                mini.copy_(part)
                loss = learn()
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"PPO 损失出现非有限值，交互步数 {start+size}")
        if (start+size)%cfg.every == 0:
            evaluator.record(start+size, env)
    if int(agent.schedule.count) != cfg.steps//size*cfg.epochs*cfg.minibatches:
        raise RuntimeError("PPO 更新次数异常")
    if on_gpu and env.clock.item()*n != cfg.steps:
        raise RuntimeError("MultiGoal 的 PPO 交互次数异常")
