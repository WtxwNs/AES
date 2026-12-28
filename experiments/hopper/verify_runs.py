import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from aestd_metrics import auc, recovery
from cleanrl.ppo_continuous_action import Agent, evaluate, make_env
from gymnasium.wrappers.normalize import RunningMeanStd
from measure import CHANGES, HORIZON, METHODS, SEEDS, events_for, read_table
from train_hopper import make_drift


def verify(folder):
    args = json.loads((folder / "run.json").read_text())
    ev = read_table(folder / "evaluations.csv")
    steps, scores = ev["step"], ev["mean_return"]
    total = args["run_steps"]
    assert steps[-1] == total
    points = list(zip(steps, scores))
    np.testing.assert_allclose(auc(points), np.trapz(scores, steps))
    if total == HORIZON:
        _, times = recovery(points, HORIZON, CHANGES)
        for w in [1,10]:
            events = events_for(ev, w, args["seed"], args["method"])
            if w == 1:
                assert times == [e["delay"] for e in events]
            for event in events:
                cp, stop = event["change"], event["stop"]
                idx = np.searchsorted(steps, cp)
                cutoff = scores[idx-w:idx].mean()
                crossing = None
                for j in range(idx,len(steps)):
                    if steps[j] >= stop and stop < HORIZON:
                        break
                    if scores[max(idx,j-w+1):j+1].mean() >= cutoff:
                        crossing = int(steps[j])
                        break
                assert crossing == event["recovery_step"]
                assert event["capped_delay"] == (stop if crossing is None else crossing) - cp

    # 使用原仓库评估函数重新运行终点策略。
    envs = gym.vector.SyncVectorEnv([make_env(args["env"], i, False, "verify", args["gamma"],
                                              evaluation=True) for i in args["eval_seeds"]])
    for env in envs.envs:
        wrapper = make_drift(env)
        wrapper.set_global_step(total)
        np.testing.assert_allclose(env.unwrapped.model.body_mass, wrapper.base_body_mass*ev["mass_scale"][-1])
        assert not np.any(env.unwrapped.model.dof_frictionloss)
    state = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    agent = Agent(envs)
    agent.load_state_dict(state["agent"])
    agent.eval()
    stats = RunningMeanStd(shape=(11,))
    stats.mean = state["obs_mean"].numpy()
    stats.var = state["obs_var"].numpy()
    value = evaluate(envs, agent, "cpu", stats)
    envs.close()
    np.testing.assert_allclose(value, scores[-1], rtol=1e-9, atol=1e-8)
    print(args["method"],args["seed"],total,"final",value,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("hopper_runs"))
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    opts = parser.parse_args()
    torch.set_num_threads(1)
    for seed in opts.seeds:
        for method in METHODS:
            verify(opts.root / method / str(seed))
