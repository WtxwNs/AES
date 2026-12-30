import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .protocol import BATCHES, DRIFTS, EPISODES, HEADER, PROFILES, STEPS, TASKS, check_config, labels, run_name


def export_batch(folder, algo, batch, task, profile, writer, info):
    files = {name: (folder / name).read_bytes() for name in ("manifest.json", "curve.jsonl", "summary.json")}
    record = json.loads(files["manifest.json"])
    config = record["config"]
    methods = labels(algo, batch)
    original = config["labels"]
    config["labels"] = methods
    check_config(config, algo, batch, task, profile)
    p = PROFILES[profile]
    iterations = np.arange(0, STEPS + 1, p.every)
    events = [json.loads(line) for line in files["curve.jsonl"].splitlines()]
    np.testing.assert_array_equal([e["step"] for e in events], iterations)
    indices = []
    rules = info["rules"].setdefault(batch, {})
    for i, drift in enumerate(DRIFTS):
        for method in methods:
            index = i * len(original) + original.index(method)
            row = record["rows"][index]
            rule = row["rule"]
            if (row["pattern"], row["seed"], rule["name"]) != (drift, p.seed, method):
                raise ValueError((folder, index))
            if rules.setdefault(method, rule) != rule:
                raise ValueError((folder, method))
            indices.append(index)
            for event in events:
                writer.writerow([batch, method, drift, event["step"], event["controller"][index][0],
                                 *event["returns"][index]])
    # 曲线只选取默认基线和 AES 的原始行，保留每次评估的十个回合。
    returns = np.array([e["returns"] for e in events])[:, indices]
    if returns.shape != (len(iterations), len(indices), EPISODES) or not np.isfinite(returns).all():
        raise ValueError(folder)
    observed = np.trapezoid(returns.mean(axis=2), iterations, axis=0)
    expected = np.array(json.loads(files["summary.json"])["auc"])[indices]
    np.testing.assert_allclose(observed, expected, rtol=1.e-11, atol=.001)
    info["runs"][folder.name] = {
        "config": config, "source_rows": indices,
        "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
    }
    runtime = record["runtime"]
    details = {k: runtime[k] for k in ("torch", "cuda", "mujoco", "gpu", "python", "gymnasium", "numpy")}
    if info.setdefault("runtime", details) != details:
        raise ValueError((folder, details))


def export(source, output):
    for algo, batches in BATCHES.items():
        info = {"rules": {}, "runs": {}}
        for profile in PROFILES:
            dest = output / algo / profile
            dest.mkdir(parents=True, exist_ok=True)
            for task in TASKS:
                with (dest / f"{task}.csv").open("x", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(HEADER)
                    for batch in batches:
                        name = run_name(algo, batch, task, profile)
                        export_batch(source / name, algo, batch, task, profile, writer, info)
        path = output / algo / "manifest.json"
        with path.open("x", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        print(algo, len(info["runs"]), "batches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export benchmark episodes from the recorded training batches.")
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.runs, args.out)
