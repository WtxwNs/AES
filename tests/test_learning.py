import json
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from benchmarks.protocol import DATA
from benchmarks.score import read_curves
from benchmarks.train import jobs
from driftlab.aes import AES
from driftlab.batch import Streams
from driftlab.control import SAC_RULES, Scheduler, delayed, design, onset
from driftlab.meow import Energy, MEOW_RULES
from driftlab.presets import EntropySchedule
from driftlab.run import MODELS, parse
from driftlab.sql import stein, value
from driftlab.toy import transition
from driftlab.world import World
from driftlab.reference.common import Space, QNetwork, log_tanh_derivative
from driftlab.reference.config import Entropy, SQL
from driftlab.reference.envs import MultiGoal
from driftlab.reference.schedule import AESScheduler
from driftlab.reference.sql import ParticlePolicy, soft_value, stein_direction


def collect(task="HalfCheetah-v4", with_end=False):
    observations, actions, rewards, next_obs, ends = [], [], [], [], []
    with gym.make(task) as env:
        x, _ = env.reset(seed=357)
        env.action_space.seed(67)
        for _ in range(192):
            act = env.action_space.sample()
            y, r, end, timeout, _ = env.step(act)
            observations.append(x)
            actions.append(act)
            rewards.append(r)
            next_obs.append(y)
            ends.append(end)
            x = env.reset()[0] if end or timeout else y
    data = [torch.as_tensor(np.array(z), dtype=torch.float32)
            for z in (observations, actions, rewards, next_obs)]
    if with_end:
        return [*data, torch.tensor(ends, dtype=torch.bool)]
    assert not any(ends)
    return data


def space(task="HalfCheetah-v4"):
    with gym.make(task) as env:
        return Space(env.observation_space.shape[0], torch.tensor(env.action_space.low),
                     torch.tensor(env.action_space.high))


def test_prefix_matches_reference():
    rows = design(SAC_RULES, ["sqrt_0.03", "fixed_0.2", "focus"], [41], ["mixed"])
    schedule = Scheduler(rows, "cpu")
    reference = AESScheduler(Entropy(kappa=.03), 0.)
    x, a, rewards, y = collect()
    torch.manual_seed(41)
    q = torch.nn.Linear(x.shape[1]+a.shape[1], 2)
    opt = torch.optim.Adam(q.parameters())
    for t in range(0, len(x), 16):
        ix = slice(t, t+16)
        pred = q(torch.cat([x[ix], a[ix]], 1))
        target = rewards[ix, None] + .99*q(torch.cat([y[ix], a[ix]], 1)).detach()
        errors = pred-target
        actual = schedule.update(errors.detach().unsqueeze(0).expand(3, -1, -1))
        expected = reference.update(errors, q)
        torch.testing.assert_close(actual[0, 0], expected)
        torch.testing.assert_close(schedule.raw[0, 0], reference.raw)
        torch.testing.assert_close(schedule.fast[0, 0], reference.ema)
        np.testing.assert_allclose(actual[1, 0].item(), .2)
        opt.zero_grad()
        errors.square().mean().backward()
        opt.step()
    assert schedule.count == reference.count == 12


@pytest.mark.parametrize("algo", ["sac", "ppo", "sql", "meow"])
def test_public_preset_matches_learner(algo):
    cfg, (catalog, model) = list(jobs(algo, "hopper", "five", quick=True))[1]
    rows = design(catalog, cfg.labels, cfg.seeds, cfg.patterns)
    world = World(cfg.task, cfg.steps, rows, cfg.copies, cfg.workers, False, cfg.drift_seed, cfg.segments)
    learner = model(rows, cfg, world, Streams(rows, "cpu"))
    module = EntropySchedule(algo, action_dim=world.act)
    x, a, reward, y, done = collect(cfg.task, with_end=True)
    torch.manual_seed(23)
    q = QNetwork(space(cfg.task), 64)
    delta = (q(x, a) - reward - cfg.gamma * (~done) * q(y, a)).detach()
    assert done.any()
    for part, ends in zip(delta.split(16), done.split(16), strict=True):
        args = {}
        if algo != "ppo":
            args["terminated"] = ends
        if algo == "sac":
            args["log_alpha"] = learner.log_alpha
            learner.schedule.observe(cfg.gamma * (~ends).float()[None])
            expected = learner.schedule.update(part[None], learner.log_alpha)
        elif algo == "ppo":
            expected = learner.schedule.update(part[None])
        else:
            expected = learner.schedule(part[None], ends[None])
        actual = module(part, **args)
        assert actual.ndim == 0 and not actual.requires_grad
        torch.testing.assert_close(actual, expected.squeeze(), rtol=0., atol=0.)
    if algo == "sac":
        assert torch.isfinite(module.sac_target_entropy())
    restored = EntropySchedule(algo, action_dim=world.act)
    restored.load_state_dict(module.state_dict())
    torch.testing.assert_close(module(part, **args), restored(part, **args), rtol=0., atol=0.)


def test_relative_schedule():
    rows = design(SAC_RULES, ["auto_peak", "td_half", "td_history_heat"], [43], ["periodic"])
    sched = Scheduler(rows, "cpu")
    flow = Scheduler(design(MEOW_RULES, ["flow_history", "flow_history_heat", "flow_ratio",
                                         "flow_blend", "fixed_0.2"], [43], ["periodic"]), "cpu")
    x, a, reward, y = collect()
    torch.manual_seed(31)
    q = QNetwork(space(), 64)
    opt = torch.optim.Adam(q.parameters(), lr=.001)
    log_alpha = sched.base.log()
    history = []
    for i in range(0, len(x), 12):
        ix = slice(i, i+12)
        delta = q(x[ix], a[ix])-reward[ix]-.99*q(y[ix], a[ix]).detach()
        alpha = sched.update(delta.expand(3, -1), log_alpha)
        raw = torch.quantile(delta.abs().detach(), .9).item()
        if not history:
            fast = slow = raw
        else:
            fast = .95*fast+.05*raw
            slow = .998*slow+.002*raw
        history.append(fast)
        ratios = [(fast+1e-6)/(v+1e-6) for v in (slow, np.mean(history))]
        expected = np.array([.55, .55*np.sqrt(ratios[0]), .55*max(1., np.sqrt(ratios[1]))])
        np.testing.assert_allclose(alpha[:, 0], np.clip(expected, .55*.25, 1.), rtol=1e-5)
        weights = flow.update(delta.expand(5, -1))
        mixed = (fast+1e-6)/(.5*(slow+np.mean(history))+1e-6)
        expected = [.2*np.sqrt(ratios[1]), .2*max(1., np.sqrt(ratios[1])),
                    .2*np.sqrt(ratios[0]), .2*np.sqrt(mixed), .2]
        np.testing.assert_allclose(weights[:, 0], np.clip(expected, .05, .8), rtol=1e-5)
        opt.zero_grad()
        delta.square().mean().backward()
        opt.step()


def test_temperature_damping():
    x, a, reward, y = collect()
    torch.manual_seed(91)
    q = QNetwork(space(), 64)
    grid = {label: replace(SAC_RULES[label], adapt_after=3) for label in
            ("damped_45", "joint_25_cool", "joint_40_warm", "fast_linear")}
    schedule = Scheduler(design(grid, list(grid), [42], ["abrupt"]), "cpu")
    curves = read_curves(DATA / "sac/five/hc.csv", "sac", "five")
    temperatures = curves["norm", "auto", "abrupt"].alpha
    errors = (q(x, a)-reward-.99*q(y, a)).detach()
    history = []
    for base, delta in zip(temperatures, errors.split(12), strict=True):
        observed = schedule.update(delta.expand(len(grid), -1), torch.full((len(grid), 1), np.log(base),
                                                                         dtype=torch.float32))
        raw = torch.quantile(delta.abs(), .9).item()
        fast = .95*fast+.05*raw if history else raw
        slow = .998*slow+.002*raw if history else raw
        history.append(fast)
        for i, rule in enumerate(grid.values()):
            reference = (1.-rule.long_weight)*slow + rule.long_weight*np.mean(history)
            ratio = (fast+1.e-6)/(reference+1.e-6)
            factor = np.clip(ratio**rule.ratio_power, 1. if rule.heating_only else .25, 4.)
            if len(history) <= rule.adapt_after:
                factor = 1.
            if rule.temperature_scale > 0.:
                factor = 1. + (factor-1.)/(1.+(base/rule.temperature_scale)**4)
            expected = np.clip(base*factor, rule.floor, rule.cap)
            np.testing.assert_allclose(observed[i, 0], expected, rtol=1.e-5)


def test_plateau_and_power():
    rows = design(MEOW_RULES, ["flow_center", "power_square", "fixed_0.25"], [31], ["linear"])
    schedule = Scheduler(rows, "cpu")
    x, a, reward, y = collect()
    torch.manual_seed(441)
    q = QNetwork(space(), 64)
    with torch.no_grad():
        residual = q(x, a)-reward-.99*q(y, a)
    history = []
    for i in range(0, len(residual), 16):
        values = residual[i:i+16]
        raw = np.quantile(values.abs().numpy(), .9)
        if not history:
            fast = slow = raw
        else:
            fast = .95*fast+.05*raw
            slow = .998*slow+.002*raw
        t = len(history)
        history.append(fast)
        s = np.clip(fast/(slow+1e-6)-1.05, 0., 2.)
        alpha = schedule.update(values.expand(3, -1))
        expected = [
            np.clip((.125+.02*np.sqrt(fast)+.101*np.exp(-(t/10500)**4))*(1.+.15*s), .125, .35),
            np.clip((.001+.0025*fast**2+.549*np.exp(-t/900))*(1.+2.*s), .001, .55),
            .25,
        ]
        np.testing.assert_allclose(alpha[:, 0].numpy(), expected, rtol=2e-6)


def test_exported_schedules():
    settings = json.loads(Path("driftlab/entropy_rules.json").read_text(encoding="utf-8"))
    torch.manual_seed(78)
    x, a, reward, y, ended = collect(with_end=True)
    q = QNetwork(space(), 64)
    residuals = (q(x, a)-reward-.99*q(y, a)).detach().reshape(2, -1)
    for group, rules in settings.items():
        for algo, row in rules.items():
            module = AES.from_results(group, algo, learners=2)
            label = row["rule"]["name"]
            grid = MODELS[algo][0]
            assert module.rule == grid[label]
            baseline = Scheduler(design(grid, [label], [2, 3], ["mixed"]), "cpu")
            temperature = baseline.base.log() if module.rule.mode == "auto" else None
            for delta, done in zip(residuals.split(12, dim=1), ended.reshape(2, -1).split(12, dim=1), strict=True):
                target = baseline.update(delta, temperature, done).flatten()
                observed = module(delta, temperature, done)
                torch.testing.assert_close(observed, target, rtol=0., atol=0.)
            torch.testing.assert_close(module.log(), baseline.log(), rtol=0., atol=0.)


def test_terminal_feedback():
    torch.manual_seed(314)
    task = "Hopper-v4"
    x, a, reward, y, ended = collect(task, with_end=True)
    assert 0 < ended.sum() < len(x)
    q = QNetwork(space(task), 64)
    residual = (q(x, a)-reward-.99*(~ended)*q(y, a)).detach()
    module = AES(MEOW_RULES["survival_low"])
    for i, (delta, done) in enumerate(zip(residual.split(12), ended.split(12), strict=True)):
        rate = done.float().mean().item()
        raw = torch.quantile(delta.abs(), .9).item()
        if i == 0:
            h, fast, slow = rate, raw, raw
        else:
            h = .95*h+.05*rate
            fast = .95*fast+.05*raw
            slow = .998*slow+.002*raw
        base = .16+.14*(1.-np.exp(-h/.006))
        factor = np.clip(((fast+1.e-6)/(slow+1.e-6))**.75, 1., 4.)
        alpha = module(delta, terminated=done)
        np.testing.assert_allclose(module.hazard.item(), h, atol=1.e-7)
        np.testing.assert_allclose(alpha.item(), min(.8, base*factor), rtol=2.e-6)
    single = AES(MEOW_RULES["flow_history"])
    torch.testing.assert_close(single(residual[0]), single.rule.base*torch.ones_like(single.weight.flatten()))


def test_calibration():
    rows = design(MEOW_RULES, ["flow_calibrated", "flow_jump_low", "fixed_0.18", "flow_prior"], [23], ["abrupt"])
    rows[0]["rule"]["calibrate_at"] = 5
    rows[3]["rule"]["calibrate_at"] = 5
    schedule = Scheduler(rows, "cpu")
    np.testing.assert_allclose(schedule.weight[:, 0], [.16, .16, .18, .2], rtol=1.e-6)
    torch.manual_seed(313)
    x, a, reward, y = collect()
    q = QNetwork(space(), 64)
    delta = q(x, a)-reward-.99*q(y, a)
    history = []
    mix = 0.
    prior = 1.
    for t, v in enumerate(delta.split(16), 1):
        alpha = schedule.update(v.detach().expand(4, -1))
        raw = torch.quantile(v.detach().abs(), .9).item()
        if t == 1:
            fast = slow = raw
        else:
            fast, slow = .95*fast+.05*raw, .998*slow+.002*raw
        history.append(fast)
        if t == 5:
            mix = -np.expm1(-.5*((fast-1.15)/.1)**2)
            prior = -np.expm1(-.5*((fast-1.22)/.1)**2)
        local = .16*np.clip((fast+1.e-6)/(slow+1.e-6), 1., 4.)
        long = .2*np.clip(np.sqrt((fast+1.e-6)/(np.mean(history)+1.e-6)), .25, 4.)
        np.testing.assert_allclose(schedule.log()[:, 7], [mix, 0., 0., prior], atol=3.e-6)
        expected = [(1.-mix)*local+mix*long, local, .18, (1.-prior)*local+prior*long]
        np.testing.assert_allclose(alpha[:, 0], expected, rtol=3.e-6)
    assert 0. < mix <= 1.


def test_feedback_start():
    active = delayed("mean", .03, 4, .5, 1., False, .1)
    regulated = delayed("temperature", .55, 4, .5, 1., False, 1., -1.8)
    starting = onset("explore", 0., .03, 4)
    rules = {r.name: r for r in (active, regulated, starting)}
    rows = design(rules, list(rules), [17], ["abrupt"])
    schedule = Scheduler(rows, "cpu")
    torch.manual_seed(45)
    x, a, reward, y = collect()
    q = QNetwork(space(), 64)
    delta = q(x, a)-reward-.99*q(y, a)
    log_alpha = schedule.base.log()
    assert schedule.weight[2, 0].item() == 0.
    history = []
    for t, v in enumerate(delta.split(16), 1):
        alpha = schedule.update(v.detach().expand(3, -1), log_alpha)
        raw = torch.quantile(v.detach().abs(), .9).item()
        history.append(raw if not history else .95*history[-1]+.05*raw)
        ratio = np.sqrt((history[-1]+1.e-6)/(np.mean(history)+1.e-6))
        factor = 1. if t <= 4 else np.clip(ratio, .25, 4.)
        expected = [min(.1, .03*factor), min(1., .55*factor), 0. if t <= 4 else min(.1, .03*factor)]
        np.testing.assert_allclose(alpha[:, 0], expected, rtol=2.e-6)
    assert abs(factor-1.) > 1.e-4


def test_toy_against_reference():
    with MultiGoal() as env:
        obs, _ = env.reset(seed=8)
        env.action_space.seed(201)
        for t in range(1000):
            env.set_drift(.25*np.sin(t/16), .25*np.cos(t/16))
            act = env.action_space.sample()
            pos, reward, reached = transition(torch.from_numpy(obs)[None, None],
                                              torch.from_numpy(act)[None, None],
                                              torch.from_numpy(env.goals)[None, None])
            obs, r, term, timeout, _ = env.step(act)
            np.testing.assert_array_equal(pos[0, 0].numpy(), obs)
            np.testing.assert_allclose(reward.item(), r, atol=1e-5, rtol=1e-6)
            assert reached.item() == term
            if term or timeout:
                break


def test_sql_particles():
    torch.manual_seed(6)
    x, a, r, _ = collect()
    cfg = replace(SQL(), width=32)
    actor = ParticlePolicy(space(), cfg)
    critic = QNetwork(space(), cfg.width)
    opt = torch.optim.Adam(critic.parameters())
    loss = (critic(x, a)-r).square().mean()
    loss.backward()
    opt.step()
    states = x[:12, None].expand(12, 16, -1)
    q = critic(states, a.view(12, 16, -1)).view(2, 6, 16)
    alpha = torch.tensor([[.3], [.07]])
    volume = torch.tensor(a.shape[1]*np.log(2), dtype=torch.float32)
    v = value(q, alpha, volume)
    for i in range(2):
        torch.testing.assert_close(v[i], soft_value(q[i], alpha[i], volume))
    z = actor.particles(x[:24], 8).view(2, 12, 8, -1)
    states = x[:24].reshape(2, 12, 1, -1).expand(-1, -1, 8, -1)
    logp = critic(states, actor.squash(z))/alpha.unsqueeze(-1) + log_tanh_derivative(z).sum(-1)
    score = torch.autograd.grad(logp.sum(), z)[0]
    direction = stein(z, score)
    for i in range(2):
        torch.testing.assert_close(direction[i], stein_direction(z[i], score[i], .001))


def test_meow_identity():
    x, _, _, _ = collect()
    cfg = parse(["energy", "--algo", "meow", "--width", "32", "--labels", "fixed_0.2"])
    rows = design(SAC_RULES, cfg.labels, [127, 128], ["mixed"])
    rng = Streams(rows, "cpu")
    world = World(cfg.task, cfg.steps, rows, 1, 1, False)
    energy = Energy(world, cfg, rng)
    obs = x.view(2, 96, -1)
    noise = rng.random(96, world.act, normal=True)
    actions = energy.action(obs, noise)
    jac = torch.log1p(-actions.square()).sum(2)
    gaussian = (-.5*noise.square()-.5*np.log(2*np.pi)-energy.log_std(obs)).sum(2)
    expected = gaussian-jac
    actual = energy.q(obs, actions)-energy.values(obs)
    torch.testing.assert_close(actual, expected.unsqueeze(2).expand_as(actual), rtol=1e-5, atol=1e-5)
