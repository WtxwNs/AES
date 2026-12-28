import argparse
import csv
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

from cleanrl.ppo_continuous_action import Agent, Args, make_env
from cleanrl.nonstationary import NonStationaryMujocoWrapper


HORIZON = 1_000_000
INTERVAL = 10_000
CHANGES = (200_000, 400_000, 600_000, 800_000)
BATCH = 2048
WINDOW = 100
KAPPA = 0.1
BOUNDS = (0.001, 0.1)
EVAL_SEEDS = list(range(10))


def make_drift(env):
    # 直接使用仓库的质量和摩擦参数，在四次突变时修改真实物理模型。
    return NonStationaryMujocoWrapper(env, drift_pattern="abrupt", total_timesteps=HORIZON)


@torch.no_grad()
def evaluate(agent, envs, rms):
    raw = np.zeros(len(envs))
    active = np.ones(len(envs), bool)
    obs = np.stack([env.reset(seed=s)[0] for env, s in zip(envs, EVAL_SEEDS)])
    std = np.sqrt(rms.var + 1e-8)
    while active.any():
        data = np.clip((obs - rms.mean) / std, -10, 10).astype(np.float32)
        means = agent.actor_mean(torch.from_numpy(data)).numpy()
        for i in np.flatnonzero(active):
            obs[i], r, term, trunc, _ = envs[i].step(means[i])
            raw[i] += r
            active[i] = not (term or trunc)
    assert np.isfinite(raw).all()
    return raw


@torch.no_grad()
def rollout(env, drift, agent, first_obs, start, n, gamma, gae):
    x = np.empty((n + 1, 11), np.float32)
    x[0] = first_obs
    rewards = np.empty(n, np.float32)
    done = np.zeros(n, bool)
    actions = torch.empty((n, 3))
    noise = torch.randn(n, 3) * agent.actor_logstd.exp()
    xt = torch.from_numpy(x)
    for j in range(n):
        if start + j in CHANGES:
            drift.set_global_step(start + j)
        actions[j] = agent.actor_mean(xt[j]) + noise[j]
        obs, reward, term, trunc, _ = env.step(actions[j].numpy())
        if trunc and not term:
            reward += gamma * agent.critic(torch.as_tensor(obs, dtype=torch.float32)).item()
        done[j] = term or trunc
        rewards[j] = reward
        if done[j]:
            obs, _ = env.reset()
        x[j + 1] = obs

    # 整批单步 TD 残差在 PPO 优化前计算。时间限制采用末状态价值自举。
    _, logp, _, values = agent.get_action_and_value(xt[:-1], actions)
    v = values.view(-1)
    v_next = torch.cat((v[1:], agent.critic(xt[-1])))
    delta = torch.from_numpy(rewards) + gamma * (~torch.from_numpy(done)) * v_next - v
    proxy = torch.quantile(delta.abs(), 0.9).item()
    assert math.isfinite(proxy)
    advantage = delta.numpy().copy()
    carry = 0.
    for j in reversed(range(n)):
        carry = float(advantage[j]) + (0. if done[j] else gamma * gae * carry)
        advantage[j] = carry
    adv = torch.from_numpy(advantage)
    return x[-1].copy(), proxy, (xt[:-1], actions, logp, v, adv, adv + v)


def optimize(agent, opt, data, cfg, ent_coef):
    x, actions, old_logp, old_v, adv, target = data
    indices = np.arange(len(x))
    for _ in range(cfg.update_epochs):
        np.random.shuffle(indices)
        for ids in indices.reshape(cfg.num_minibatches, -1):
            ix = torch.from_numpy(ids)
            _, logp, entropy, v = agent.get_action_and_value(x[ix], actions[ix])
            ratio = (logp - old_logp[ix]).exp()
            a = adv[ix]
            a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
            clip = cfg.clip_coef
            policy_loss = torch.maximum(-a * ratio, -a * ratio.clamp(1-clip, 1+clip)).mean()
            v = v.flatten()
            old = old_v[ix]
            y = target[ix]
            clipped = old + (v - old).clamp(-clip, clip)
            vloss = 0.5 * torch.maximum((v - y).square(), (clipped - y).square()).mean()
            loss = policy_loss - ent_coef * entropy.mean() + cfg.vf_coef * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            opt.step()


def train(job):
    root, method, seed, limit = job
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = Args(seed=seed, env_id="Hopper-v4", total_timesteps=HORIZON, num_steps=BATCH,
               num_envs=1, num_minibatches=32, update_epochs=10, cuda=False)
    out = Path(root) / method / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    env = make_env(cfg.env_id, 0, False, "hopper", cfg.gamma)()
    rms = env.get_wrapper_attr("obs_rms")
    test = gym.vector.SyncVectorEnv([
        make_env(cfg.env_id, i, False, "hopper", cfg.gamma, evaluation=True) for i in EVAL_SEEDS
    ])
    drift = make_drift(env)
    test_drift = [make_drift(e) for e in test.envs]
    agent = Agent(test)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5, fused=True)
    meta = dict(method=method, seed=seed, horizon=HORIZON, run_steps=limit,
                env=cfg.env_id, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
                lr=cfg.learning_rate, linear_annealing=True, clip=cfg.clip_coef,
                vf_coef=cfg.vf_coef, grad_norm=cfg.max_grad_norm,
                rollout=BATCH, epochs=cfg.update_epochs, minibatches=cfg.num_minibatches,
                eval_interval=INTERVAL, eval_seeds=EVAL_SEEDS,
                change_steps=CHANGES, base_mass=drift.base_body_mass.tolist(),
                base_friction=drift.base_friction.tolist(), q=0.9, window=WINDOW,
                kappa=KAPPA, bounds=BOUNDS, baseline_entropy=cfg.ent_coef,
                torch=torch.__version__, numpy=np.__version__, gymnasium=gym.__version__,
                mujoco=mujoco.__version__, aes_repo="44db8ef79061bf26a17f2b5f330c1ec5201e2e3c")
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    history = deque(maxlen=WINDOW)
    obs, _ = env.reset(seed=seed)
    started = time.monotonic()
    with (out / "rollouts.csv").open("x", newline="", buffering=1) as trainlog, (
            out / "evaluations.csv").open("x", newline="", buffering=1) as evallog:
        tr = csv.writer(trainlog)
        ev = csv.writer(evallog)
        tr.writerow(["step","batch","q90","window_mean","unclipped","lambda","entropy","lr","seconds"])
        ev.writerow(["step","target_step","mean_return","mass_scale","friction_scale"] +
                    [f"episode_{s}" for s in EVAL_SEEDS])

        def record(step, target):
            for wrapper in test_drift:
                wrapper.set_global_step(step)
            results = evaluate(agent, test.envs, rms)
            ev.writerow([step, target, results.mean(), *test_drift[0]._scales(), *results])
            if target % 100_000 == 0 or step == limit:
                print(method, seed, step, round(results.mean(), 2), round(time.monotonic()-started, 1), flush=True)

        record(0, 0)
        target = INTERVAL
        for start in range(0, limit, BATCH):
            n = min(BATCH, limit-start)
            assert n % cfg.num_minibatches == 0
            lr = cfg.learning_rate * (1 - start/HORIZON)
            opt.param_groups[0]["lr"] = lr
            obs, proxy, data = rollout(env, drift, agent, obs, start, n, cfg.gamma, cfg.gae_lambda)
            history.append(proxy)
            mean = float(np.mean(history))
            raw = KAPPA * math.sqrt(mean)
            coef = float(np.clip(raw, *BOUNDS)) if method == "aes" else cfg.ent_coef
            optimize(agent, opt, data, cfg, coef)
            entropy = (agent.actor_logstd.detach() + 0.5 * math.log(2 * math.pi * math.e)).sum().item()
            step = start + n
            tr.writerow([step, n, proxy, mean, raw, coef, entropy, lr, time.monotonic()-started])
            if step >= target or step == limit:
                record(step, min(target, limit))
                target += INTERVAL
    torch.save({"agent": agent.state_dict(), "obs_mean": torch.from_numpy(rms.mean),
                "obs_var": torch.from_numpy(rms.var)}, out / "final.pt")
    env.close()
    test.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--root", default="hopper_runs")
    args.add_argument("--workers", type=int, default=min(os.cpu_count(), 10))
    args.add_argument("--steps", type=int, default=HORIZON)
    args.add_argument("--seeds", type=int, nargs="+", default=[1,2,3,4,5])
    opts = args.parse_args()
    assert 0 < opts.steps <= HORIZON
    jobs = [(opts.root, method, s, opts.steps) for s in opts.seeds for method in ("ppo", "aes")]
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(train, jobs))
