import gymnasium as gym
import numpy as np
import pytest

from driftlab._physics import Pool
from driftlab.reference.envs import MuJoCo


@pytest.mark.parametrize("task", ["Hopper-v4", "HalfCheetah-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4"])
def test_rollout(task):
    rng = np.random.default_rng(317)
    with MuJoCo(task) as env:
        env.reset(seed=15)
        sim = Pool(task, env.unwrapped.fullpath, [0], [15], 1)
        factors = np.ones((1, 2))
        obs = sim.reset(factors, env.unwrapped.state_vector())
        np.testing.assert_allclose(obs[0], env.unwrapped._get_obs(), atol=2e-6, rtol=1e-6)
        n = obs.shape[1]
        output = np.empty((1, 2*n+3), np.float32)
        for i in range(1000):
            if i in (4, 9, 13) or 15 < i < 30:
                factors[0] = rng.uniform([0.7, 0.5], [1.3, 1.5])
                env.set_drift(*factors[0])
            act = (rng.uniform(-.7, .7, env.action_space.shape) * env.action_space.high).astype(np.float32)
            obs, reward, term, trunc, _ = env.step(act)
            sim.step(act, factors, output, False)
            np.testing.assert_allclose(output[0, :n], obs, atol=1e-5, rtol=2e-6)
            np.testing.assert_allclose(output[0, n], reward, atol=2e-6, rtol=1e-6)
            assert bool(output[0, n+1]) == term
            assert bool(output[0, n+2]) == trunc
            if term or trunc:
                break
            np.testing.assert_array_equal(output[0, :n], output[0, n+3:])
        assert term or trunc


def test_paired_evaluation():
    with gym.make("Hopper-v4") as env:
        env.reset(seed=29)
        sim = Pool("Hopper-v4", env.unwrapped.fullpath, [0, 0], [29, 29], 2)
        factors = np.ones((1, 2))
        obs = sim.reset(factors, np.stack([env.unwrapped.state_vector()]*2))
        act = np.zeros((2, 3), np.float32)
        total = 0.
        for t in range(1000):
            _, reward, term, trunc, _ = env.step(act[0])
            total += reward
            active = sim.step(act, factors, obs, True)
            np.testing.assert_array_equal(obs[0], obs[1])
            if term or trunc:
                assert active == 0
                break
        returns, ages = sim.totals()
        np.testing.assert_allclose(returns, [total, total], rtol=1e-8)
        assert ages == [-(t+1), -(t+1)]
