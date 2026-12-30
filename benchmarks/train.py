import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from driftlab.control import Rule
from driftlab.ppo import PPO
from driftlab.presets import SELECTED, selected_rule
from driftlab.run import Config, run
from driftlab.sac import SAC
from driftlab.variants.blend import BlendRule, BlendSAC
from driftlab.variants.explore import ActionPPO, ActionRule, CoolingPPO, StandardMEow, StandardSAC
from driftlab.variants.feedback import FeedbackMEow, FeedbackRule, FeedbackSQL
from driftlab.variants.values import Double, Flow

from .protocol import BATCHES, DEFAULTS, NAMES, PROFILES, TASKS, check_config, manifest, run_name


MODELS = {
    "sac": {"fast": SAC, "norm": StandardSAC, "boost": StandardSAC, "lag": StandardSAC,
            "blend": BlendSAC, "coupled": BlendSAC},
    "ppo": {"dense": PPO, "fast": PPO, "focus": PPO, "action": ActionPPO,
            "scaled": ActionPPO, "balance": CoolingPPO},
    "sql": {"dense": FeedbackSQL, "double": Double, "hazard": Double},
    "meow": {"fast": FeedbackMEow, "norm": StandardMEow, "recover": StandardMEow, "flow": Flow},
}


def restore_rule(params):
    if "heat_start" in params:
        return BlendRule(**params)
    if "action_power" in params:
        return ActionRule(**params)
    if "recovery" in params:
        return FeedbackRule(**params)
    return Rule(**params)


def jobs(algo, task, profile, batch=None, quick=False):
    if quick and profile != "five":
        raise ValueError("短程示例使用五段漂移")
    data = manifest(algo)
    chosen, method = SELECTED[algo]
    recipe = BATCHES[algo][chosen][0]
    if batch is None:
        groups = [(recipe, [DEFAULTS[algo]]), (chosen, [method])]
    else:
        groups = [(batch, list(data["rules"][batch]))]
    for group, methods in groups:
        name = run_name(algo, group, task, profile)
        saved = data["runs"][name]["config"]
        check_config(saved, algo, group, task, profile)
        config = Config(**saved)
        prefix = "pair" if batch is None else "batch"
        config = replace(config, name=f"{prefix}_{name}", labels=methods)
        if quick:
            config = replace(config, name="quick_" + config.name, steps=5000, every=1000,
                             patterns=["abrupt"], seeds=[73], episodes=2)
        rules = {label: restore_rule(data["rules"][group][label]) for label in methods}
        if group == chosen and asdict(selected_rule(algo)) != asdict(rules[method]):
            raise ValueError((algo, method))
        yield config, (rules, MODELS[algo][group])


def main():
    parser = argparse.ArgumentParser(description="Train a matched pair or a recorded search batch on CUDA.")
    parser.add_argument("algorithm", choices=NAMES)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--batch", help="Train the full named batch for this algorithm.")
    parser.add_argument("--quick", action="store_true", help="5,000 steps, five segments, abrupt drift, seed 73.")
    args = parser.parse_args()
    if args.batch is not None and args.batch not in BATCHES[args.algorithm]:
        parser.error(f"Choose a batch from {', '.join(BATCHES[args.algorithm])}")
    if args.quick and args.profile != "five":
        parser.error("--quick requires the five profile")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA. Run python -m benchmarks for CPU scoring.")
    training = list(jobs(args.algorithm, args.task, args.profile, args.batch, args.quick))
    for cfg, _ in training:
        folder = Path("runs") / cfg.name
        if folder.exists():
            raise FileExistsError(folder)
    for cfg, spec in training:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(cfg, model_spec=spec)
        folder = Path("runs") / cfg.name
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        auc = np.array(summary["auc"]).reshape(len(cfg.patterns), len(cfg.labels))
        for label, value in zip(cfg.labels, auc.mean(0), strict=True):
            print(f"{folder}  {label}  AUC {value / 1.e6:.4f}M")


if __name__ == "__main__":
    main()
