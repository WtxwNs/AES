import json
from pathlib import Path
from typing import NamedTuple


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NAMES = {"sac": "SAC", "ppo": "PPO", "sql": "SQL", "meow": "MEow"}
DEFAULTS = {"sac": "auto", "ppo": "fixed_0", "sql": "fixed_1", "meow": "fixed_0.2"}
TASKS = {"hc": "HalfCheetah-v4", "walker": "Walker2d-v4", "hopper": "Hopper-v4",
         "ant": "Ant-v4", "humanoid": "Humanoid-v4"}
DRIFTS = ("abrupt", "linear", "periodic", "mixed")
STEPS = 150_000
EPISODES = 10
HEADER = ["batch", "method", "drift", "step", "alpha", *[f"return_{i:02}" for i in range(1, EPISODES + 1)]]


class Profile(NamedTuple):
    seed: int
    segments: int
    drift_seed: int
    every: int
    weight: float


PROFILES = {
    "five": Profile(42, 5, 0, 10_000, .25),
    "ten": Profile(42, 10, 0, 5_000, .25),
    "six": Profile(17, 6, 17, 5_000, .50),
}

# 每个批次的第一个字段指定匹配的训练配置。扩展批次复用原始默认策略的记录。
BATCHES = {
    "sac": {
        "fast": ("fast", "t9 t2"),
        "norm": ("norm", "e5 e6 d0"),
        "lag": ("norm", "lag0 lag1 lag2 lag3 lag4 lag5"),
        "blend": ("norm", "mixs0 mixs1 mixs2 mixs3 mixs4 mixs5 mixs6"),
        "coupled": ("norm", "mixs7 mixs8 mixs9 mixs10 mixs11 mixs12"),
        "boost": ("boost", "b3 d6 d0"),
    },
    "ppo": {
        "dense": ("dense", "p7 v8 v2"),
        "action": ("dense", "dim0 dim1 dim2 dim3 dim4 dim5 dim6"),
        "fast": ("fast", "pa4 pa3 v8"),
        "scaled": ("fast", "dim1 dim0 dim5 dim7 dim8 dim9"),
        "focus": ("focus", "pa4 w8 cool6"),
        "balance": ("focus", "px0 px1 px2 px3 px4 px5"),
    },
    "sql": {
        "dense": ("dense", "u6 u4 qh4"),
        "double": ("double", "u6 u4 qh4"),
        "hazard": ("double", "qh6 qh7 qh8 qh9 qh10 qh11"),
    },
    "meow": {
        "fast": ("fast", "f2 m1 mh1 m0"),
        "flow": ("flow", "f2 m1 mh1 z0"),
        "norm": ("norm", "f2 broad mh1 mh6 mh7"),
        "recover": ("norm", "mh8 mh9 mh10 mh11 mh12 mh13"),
    },
}


def labels(algo, batch):
    recipe, methods = BATCHES[algo][batch]
    baseline = [DEFAULTS[algo]] if batch == recipe else []
    return baseline + methods.split()


def run_name(algo, batch, task, profile):
    return f"{batch}_{profile}_{task}_{algo}"


def manifest(algo, root=DATA):
    return json.loads((root / algo / "manifest.json").read_text(encoding="utf-8"))


def check_config(config, algo, batch, task, profile):
    p = PROFILES[profile]
    required = {
        "name": run_name(algo, batch, task, profile), "algo": algo, "task": TASKS[task],
        "seeds": [p.seed], "drift_seed": p.drift_seed, "segments": p.segments,
        "every": p.every, "episodes": EPISODES, "steps": STEPS, "patterns": list(DRIFTS),
        "labels": labels(algo, batch),
    }
    for key, value in required.items():
        if config[key] != value:
            raise ValueError((config["name"], key, config[key], value))
    return {k: v for k, v in config.items() if k not in {"labels", "name", "workers"}}
