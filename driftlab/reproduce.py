import argparse
import hashlib
import json
import shlex
from pathlib import Path

import numpy as np
import torch

from .batch import Streams
from .control import Rule, design
from .run import MODELS, Evaluator, environment, parse, run


def argv_for(cfg, name):
    args = [name]
    for key, value in cfg.items():
        if key == "name" or value is False:
            continue
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return args


def validate(manifest, cfg):
    catalog, cls = MODELS[cfg.algo]
    rows = design(catalog, cfg.labels, cfg.seeds, cfg.patterns)
    for saved, now in zip(manifest["rows"], rows, strict=True):
        if saved["seed"] != now["seed"] or saved["pattern"] != now["pattern"]:
            raise ValueError("训练排列不一致")
        if Rule(**saved["rule"]) != Rule(**now["rule"]):
            raise ValueError("调度配置不一致")
    return rows, cls


def verify(folder, cfg, rows, cls):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = Streams(rows, "cuda")
    world = environment(cfg, rows, True)
    agent = cls(rows, cfg, world, rng)
    state = torch.load(folder/"final.pt", map_location="cuda", weights_only=True)
    agent.load_state_dict(state, strict=True)
    if any(not torch.isfinite(p).all() for p in agent.parameters()):
        raise FloatingPointError("模型参数出现非有限值")
    evaluator = Evaluator(rows, cfg, agent, folder)
    last = json.loads((folder/"curve.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    if int(agent.schedule.count) != last["updates"]:
        raise ValueError("模型的更新次数与曲线记录不一致")
    np.testing.assert_array_equal(agent.schedule.log().tolist(), last["controller"])
    evaluator.rollout(cfg.steps)
    returns, lengths = evaluator.env.totals()
    np.testing.assert_array_equal(lengths, last["lengths"])
    np.testing.assert_allclose(returns, last["returns"], atol=1e-5, rtol=1e-6)
    print("verified", cfg.name, returns.size, "episodes")
    return {
        "run": cfg.name, "episodes": int(returns.size), "lengths_equal": True,
        "max_return_error": float(np.abs(returns-np.array(last["returns"])).max()),
        "updates": int(agent.schedule.count), "device": torch.cuda.get_device_name(),
        "sha256": {name: digest(folder/name) for name in
                   ("manifest.json", "curve.jsonl", "summary.json", "final.pt")},
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay(source, destination):
    record = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    config = parse(argv_for(record["config"], record["config"]["name"]))
    rows, model = validate(record, config)
    result = verify(source, config, rows, model)
    destination.mkdir(parents=True, exist_ok=True)
    (destination/(config.name+".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="+", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-as")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        with torch.cuda.stream(torch.cuda.Stream()):
            for source in args.source:
                replay(source, Path("results/verified"))
    else:
        if args.train_as and len(args.source) != 1:
            parser.error("重新训练时需要指定唯一的实验目录")
        for source in args.source:
            record = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
            argv = argv_for(record["config"], args.train_as or record["config"]["name"])
            config = parse(argv)
            validate(record, config)
            if args.train_as:
                with torch.cuda.stream(torch.cuda.Stream()):
                    run(config)
            else:
                print(shlex.join(["python", "-m", "driftlab.run", *argv]))
