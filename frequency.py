import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, audit, check, identity, load, save_csv
from confirm import LOCK, NAMES, ROLES, match, read
from five import difference
from reference.config import make_run
from reference.drift import DriftSchedule


GROUPS = tuple(g for g in NAMES if g != "multigoal_60k")
PROFILES = ("逐任务选参", "跨任务共用参数")
MATCHED = {"sac": "sac/auto_peak", "ppo": "ppo/fixed_0.03",
           "sql": "sql/fixed_0.85", "meow": "meow/broad_time"}


def record_for(group, algo, root):
    suffix = NAMES[group]+"_"+algo
    key = "freq_"+suffix
    primary = load(LOCK/("check_"+suffix+".json"))
    common = load(LOCK/("common_"+suffix+".json"))
    original = primary["config"]
    profiles = {PROFILES[0]: dict(primary["methods"]),
                PROFILES[1]: dict(common["methods"], 关闭反馈=MATCHED[algo])}
    sources = {r["method"]: r["run"] for r in read(root/group/"ranking.csv")}
    # 仅切换反馈部分，延迟探索策略的开启时刻和基础系数保持不变。
    if profiles[PROFILES[0]]["AES"] == "ppo/explore_after_5120_750":
        profiles[PROFILES[0]]["关闭反馈"] = "ppo/switch_5120_750"
    if algo == "meow":
        sources.setdefault("meow/broad_time", "ant_meow_decay")
    methods = list(dict.fromkeys(k for profile in profiles.values() for k in profile.values()))
    params = dict(original, name=key, patterns=list(DRIFTS), segments=10, every=5000,
                  labels=[m.split("/")[1] for m in methods])
    check(params["steps"] == 150000 and params["episodes"] == 10, key)
    signatures = {}
    known = {**primary["signatures"], **common["signatures"]}
    for method in methods:
        meta = load(Path("runs")/sources[method]/"manifest.json")
        config = meta["config"]
        check(config["algo"] == algo and 42 not in config["seeds"], method)
        entry = next(r for r in meta["rows"] if algo+"/"+r["rule"]["name"] == method)
        row = {**entry, "seed": 42, "pattern": "steady"}
        if method in known:
            check(known[method] == identity(original, row), method)
        check(identity(original, row) == identity(dict(config, task=original["task"]), row), method)
        signatures[method] = identity(params, dict(row, pattern=DRIFTS[0]))
    return {"group": group, "config": params, "profiles": profiles,
            "origins": {m: sources[m] for m in methods}, "signatures": signatures}


def freeze(algos):
    entries = [record_for(g, a, Path("results")) for g in GROUPS for a in algos]
    for item in entries:
        key = item["config"]["name"]
        check(not (LOCK/(key+".json")).exists() and not (Path("runs")/key).exists(), key)
    for item in entries:
        key = item["config"]["name"]
        with (LOCK/(key+".json")).open("x", encoding="utf-8") as stream:
            json.dump(item, stream, indent=2, ensure_ascii=False)
        print(key, *item["config"]["labels"])


def evaluate(item):
    cfg = item["config"]
    path = Path("runs")/cfg["name"]
    meta = load(path/"manifest.json")
    check(meta["config"] == cfg, path)
    match(item, meta["rows"])
    schedules = {}
    for pattern in DRIFTS:
        src = make_run(cfg["task"], cfg["algo"], pattern, "aes", 42)
        schedules[pattern] = DriftSchedule(replace(src, task=replace(src.task, steps=cfg["steps"]),
                                            drift=replace(src.drift, seed=cfg["drift_seed"], segments=10)))
    events = [json.loads(s) for s in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    check(len(events) == 31, path)
    for e in events:
        for pattern, schedule in schedules.items():
            np.testing.assert_allclose(e["drift"][pattern], schedule.at(e["step"]), rtol=1.e-12, atol=1.e-12)
    _, rows = audit(path)
    values = {(cfg["algo"]+"/"+r["label"], r["pattern"]): r["auc"] for r in rows}
    return {name: np.array([[values[methods[role], p] for p in (*DRIFTS, "drift_mean")] for role in ROLES])
            for name, methods in item["profiles"].items()}


def comparisons(v):
    return {**difference(v[:3]), "关闭反馈平均AUC": v[3], "相对关闭反馈增加AUC": v[2]-v[3],
            "相对关闭反馈提高百分比": 100.*(v[2]/v[3]-1.)}


def publish_frequency(root):
    target = root/"加倍漂移频率"
    target.mkdir(exist_ok=True)
    detail, summary, samples = [], [], {}
    for algo in BASELINES:
        for group in GROUPS:
            key = "freq_"+NAMES[group]+"_"+algo
            item = load(LOCK/(key+".json"))
            check(item == record_for(group, algo, root), key)
            values = evaluate(item)
            for profile, matrix in values.items():
                np.testing.assert_allclose(matrix[:, :4].mean(1), matrix[:, 4], rtol=1.e-12)
                samples[algo, group, profile] = matrix
                for i, p in enumerate((*DRIFTS, "drift_mean")):
                    detail.append({"选参方式": profile, "任务": item["config"]["task"], "算法": algo,
                                   "环境": p, "种子": 42, "训练目录": "runs/"+key, **item["profiles"][profile],
                                   **comparisons(matrix[:, i])})
        for profile in PROFILES:
            x = np.array([samples[algo, g, profile] for g in GROUPS])
            for i, p in enumerate((*DRIFTS, "drift_mean")):
                summary.append({"选参方式": profile, "算法": algo, "环境": p,
                                **comparisons(x[:, :, i].mean(0)),
                                "超过调优对照的任务数量": (x[:, 2, i]>x[:, 1, i]).sum()})
    save_csv(target/"逐任务增幅和参数.csv", detail)
    save_csv(target/"主表增幅.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", required=True, nargs="+", choices=BASELINES)
    freeze(parser.parse_args().freeze)
