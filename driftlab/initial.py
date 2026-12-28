import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .batch import Streams
from .reproduce import argv_for, digest, validate
from .run import Evaluator, environment, parse


@torch.no_grad()
def certify(folder, snapshot=False):
    record = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    cfg = parse(argv_for(record["config"], record["config"]["name"]))
    rows, cls = validate(record, cfg)
    rng = Streams(rows, "cuda")
    world = environment(cfg, rows, False)
    model = cls(rows, cfg, world, rng)
    evaluator = Evaluator(rows, cfg, model, folder)
    initial = evaluator.env.reset(0).cuda()
    actions = model.act(initial, True).cpu().numpy()
    # 自动熵系数属于受控实验变量。单独检查其余全部网络参数和评估初始状态。
    tensors = [p.cpu().numpy() for name, p in model.named_parameters() if name != "log_alpha"]
    tensors.append(initial.cpu().numpy())
    states, first = {}, {}
    for i, row in enumerate(rows):
        key = f'{row["pattern"]}/{row["seed"]}'
        code = hashlib.sha256()
        for array in tensors:
            code.update(array[i].tobytes())
        code = code.hexdigest()
        if key in states:
            if code != states[key]:
                raise ValueError(f"同一批次的初始状态不同 {key}")
            np.testing.assert_array_equal(first[key], actions[i])
        else:
            states[key] = code
            first[key] = actions[i].tolist()
    evaluator.rollout(0)
    returns, lengths = evaluator.env.totals()
    with (folder/"curve.jsonl").open("r", encoding="utf-8") as stream:
        event = json.loads(next(stream))
    np.testing.assert_array_equal(lengths, event["lengths"])
    np.testing.assert_allclose(returns, event["returns"], rtol=1e-7, atol=1e-5)
    result = {
        "run": cfg.name, "parameters_and_states": states, "first_actions": first,
        "max_return_error": float(np.max(np.abs(returns-event["returns"]))),
        "sha256": {name: digest(folder/name) for name in ("manifest.json", "curve.jsonl")},
        "episodes": int(returns.size), "device": torch.cuda.get_device_name(),
    }
    path = Path("results/initial")
    path.mkdir(parents=True, exist_ok=True)
    if snapshot:
        # 保存每个种子、每种条件的第一条策略，同行的初始权重和状态已逐项核验。
        samples = np.arange(0, len(rows), len(cfg.labels))
        arrays = {k: p.cpu().numpy()[samples] for k, p in model.named_parameters() if k != "log_alpha"}
        arrays["initial_observations"] = initial.cpu().numpy()[samples]
        file = path/(cfg.name+".npz")
        np.savez_compressed(file, **arrays)
        result["snapshot_sha256"] = digest(file)
    (path/(cfg.name+".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("initial", cfg.name, result["episodes"], result["max_return_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="+", type=Path)
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        for source in args.source:
            torch.manual_seed(0)
            certify(source, args.snapshot)
