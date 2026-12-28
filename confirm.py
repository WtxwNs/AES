import argparse
import csv
import json
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, audit, check, identity, load, save_csv
from compare import batch_for, compare_initial
from five import CASES, TITLES, difference


LOCK = Path("results/locked")
NAMES = {"halfcheetah_150k": "hc", "walker2d_150k": "walker", "hopper_transfer_150k": "hopper",
         "ant_150k": "ant", "humanoid_150k": "humanoid", "multigoal_60k": "toy"}
ROLES = ("常规对照", "调优对照", "AES", "关闭反馈")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def lock_record(group, algo, root, seed):
    study = load(Path("studies.json"))[group]
    cfg = load(Path("runs")/study["anchor"]/"manifest.json")["config"]
    task = cfg["task"]
    toy = group == "multigoal_60k"
    result = root/(group if toy else "五任务")
    main = read(result/("主表增幅和参数.csv" if toy else "主表逐任务.csv"))
    row, = [r for r in main if r["环境"] == "drift_mean" and r["算法"] == algo
            and (toy or r["任务"] == task)]
    peers = read(result/"反馈消融.csv")
    peer, = [r for r in peers if r["算法"] == algo and
             (r["环境"] == "drift_mean" if toy else r["任务"] == task)]
    check(peer.get("调度", peer.get("AES")) == row["AES"], group)
    methods = {role: row[role] for role in ROLES[:3]}
    methods["关闭反馈"] = peer["关闭反馈"]
    check(methods["常规对照"] == algo+"/"+BASELINES[algo], group)
    labels = list(dict.fromkeys(k.split("/")[1] for k in methods.values()))
    key = "check_"+NAMES[group]+"_"+algo
    # 复制每种方法的真实训练配置，固定环境、网络和梯度更新预算。
    sources = {r["method"]: r["run"] for r in read(root/group/"ranking.csv")}
    origins = {k: sources[k] for k in methods.values()}
    signatures = {}
    for method, name in origins.items():
        data = load(Path("runs")/name/"manifest.json")
        config = data["config"]
        check(seed not in config["seeds"] and task == config["task"] and config["algo"] == algo, name)
        entry = next(r for r in data["rows"] if algo+"/"+r["rule"]["name"] == method)
        signatures[method] = identity(config, {**entry, "seed": seed, "pattern": "steady"})
    source = origins[methods["常规对照"]]
    base = load(Path("runs")/source/"manifest.json")["config"]
    params = dict(base, labels=labels, seeds=[seed], patterns=list(CASES),
                  workers=4, control=BASELINES[algo], name=key)
    return {"group": group, "config": params, "methods": methods, "origins": origins, "signatures": signatures}


def common_record(group, algo, root, seed):
    key = "common_"+NAMES[group]+"_"+algo
    parent = load(LOCK/("check_"+NAMES[group]+"_"+algo+".json"))
    original = parent["config"]
    check(original["seeds"] == [seed] and parent["group"] == group, key)
    rows = read(root/"五任务"/"跨任务共用调度参数.csv")
    selected, = [r for r in rows if r["算法"] == algo and r["环境"] == "drift_mean"]
    methods = {role: selected[role] for role in ROLES[:3]}
    ranking = {r["method"]: r["run"] for r in read(root/group/"ranking.csv")}
    signatures, origins, runs = {}, {}, {}
    for method in dict.fromkeys(methods.values()):
        source = ranking[method]
        meta = load(Path("runs")/source/"manifest.json")
        config = meta["config"]
        check(seed not in config["seeds"] and config["task"] == original["task"] and config["algo"] == algo, source)
        entry = next(r for r in meta["rows"] if algo+"/"+r["rule"]["name"] == method)
        signatures[method] = identity(config, {**entry, "seed": seed, "pattern": "steady"})
        origins[method] = source
        # 同一任务、算法和种子在两张表中只训练一次，每个条件共用同一条记录。
        if method in parent["signatures"]:
            check(parent["signatures"][method] == signatures[method], method)
            runs[method] = original["name"]
        else:
            runs[method] = key
    labels = [m.split("/")[1] for m in runs if runs[m] == key]
    check(labels and runs[methods["常规对照"]] == original["name"], key)
    params = dict(original, name=key, labels=labels, control=labels[0])
    return {"group": group, "config": params, "methods": methods, "origins": origins,
            "signatures": signatures, "runs": runs}


def freeze(algos, groups, common=False):
    LOCK.mkdir(exist_ok=True, parents=True)
    constructor = common_record if common else lock_record
    entries = [constructor(group, algo, Path("results"), 42) for group in groups for algo in algos
               if not common or group != "multigoal_60k"]
    for record in entries:
        key = record["config"]["name"]
        check(not (Path("runs")/key).exists() and not (LOCK/(key+".json")).exists(), key)
    for record in entries:
        key = record["config"]["name"]
        with (LOCK/(key+".json")).open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        print(key, *record["config"]["labels"])


def match(record, rows):
    cfg = record["config"]
    frequent = "profiles" in record
    unseen = record.get("unseen", False)
    patterns = DRIFTS if frequent or unseen else CASES
    check(cfg["seeds"] == ([17] if unseen else [42]) and cfg["patterns"] == list(patterns), cfg)
    check(cfg.get("segments", 5) == (6 if unseen else (10 if frequent else 5)), cfg)
    if unseen:
        check(cfg["drift_seed"] == 17 and cfg["steps"] == 150000 and cfg["every"] == 5000, cfg)
    check(len(rows) == len(patterns)*len(cfg["labels"]), cfg)
    for entry in rows:
        method = cfg["algo"]+"/"+entry["rule"]["name"]
        expected = record["signatures"][method]
        check(identity(cfg, {**entry, "pattern": patterns[0]}) == expected, method)


def equivalent(first, second):
    return {"segments": 5, **first} == {"segments": 5, **second}


def train(key):
    import torch
    from driftlab.control import design
    from driftlab.reproduce import argv_for
    from driftlab.run import MODELS, parse, run

    record = load(LOCK/(key+".json"))
    cfg = parse(argv_for(record["config"], key))
    check(equivalent(vars(cfg), record["config"]), key)
    match(record, design(MODELS[cfg.algo][0], cfg.labels, cfg.seeds, cfg.patterns))
    with torch.cuda.stream(torch.cuda.Stream()):
        run(cfg)


def samples_from(record):
    cfg, methods = record["config"], record["methods"]
    path = Path("runs")/cfg["name"]
    meta = load(path/"manifest.json")
    check(equivalent(cfg, meta["config"]), path)
    match(record, meta["rows"])
    _, rows = audit(path)
    auc = {(r["pattern"], cfg["algo"]+"/"+r["label"]): r["auc"] for r in rows}
    values = np.array([[auc[p, methods[k]] for p in (*CASES, "drift_mean")] for k in ROLES])
    np.testing.assert_allclose(values[:, 1:5].mean(axis=1), values[:, 5], rtol=1.e-12)
    return values


def common_samples(record):
    cfg = record["config"]
    samples = {}
    for name in sorted(set(record["runs"].values())):
        path = Path("runs")/name
        meta = load(path/"manifest.json")
        own = load(LOCK/(name+".json"))
        check(equivalent(meta["config"], own["config"]), path)
        match(own, meta["rows"])
        _, rows = audit(path)
        for r in rows:
            method = cfg["algo"]+"/"+r["label"]
            if record["runs"].get(method) == name:
                check(own["signatures"][method] == record["signatures"][method], method)
                samples[method, r["pattern"]] = r["auc"]
    values = np.array([[samples[record["methods"][role], p] for p in (*CASES, "drift_mean")]
                       for role in ROLES[:3]])
    np.testing.assert_allclose(values[:, 1:5].mean(axis=1), values[:, 5], rtol=1.e-12)
    return values


def publish_common(root):
    output = root/"独立种子"
    tasks, summary, values, checks = [], [], {}, []
    groups = [g for g in NAMES if g != "multigoal_60k"]
    for algo in BASELINES:
        for group in groups:
            key = "common_"+NAMES[group]+"_"+algo
            record = load(LOCK/(key+".json"))
            check(record == common_record(group, algo, root, 42), key)
            cfg = record["config"]
            peer = record["runs"][record["methods"]["常规对照"]]
            settings, events, _ = batch_for(key)
            standard, reference, _ = batch_for(peer)
            check([e["drift"] for e in events] == [e["drift"] for e in reference], key)
            cross_device = (load(Path("runs")/key/"manifest.json")["runtime"]["gpu"] !=
                            load(Path("runs")/peer/"manifest.json")["runtime"]["gpu"])
            checks.append(compare_initial(settings, standard, events, reference,
                                          inspect_ppo=cross_device and algo == "ppo"))
            array = common_samples(record)
            values[group, algo] = array
            for role, row in zip(ROLES[:3], array, strict=True):
                method = record["methods"][role]
                tasks.append({"任务": cfg["task"], "算法": algo, "方法": role, "配置": method, "种子": 42,
                              "训练目录": "runs/"+record["runs"][method], "选参记录": record["origins"][method],
                              **dict(zip(TITLES, row, strict=True))})
        matrix = np.array([values[g, algo] for g in groups])
        for i, p in enumerate((*CASES, "drift_mean")):
            summary.append({"算法": algo, "环境": p, **record["methods"], **difference(matrix[:, :, i].mean(0)),
                            "超过调优对照的任务数量": (matrix[:, 2, i]>matrix[:, 1, i]).sum()})
    save_csv(output/"共用参数逐任务AUC.csv", tasks)
    save_csv(output/"共用参数增幅.csv", summary)
    save_csv(output/"共用参数初始条件.csv", checks)


def publish(root):
    target = root/"独立种子"
    target.mkdir(exist_ok=True)
    tasks, results, paired, main, labels = [], {}, [], [], []
    files = sorted(LOCK.glob("check_*.json"))
    check(len(files) == len(BASELINES)*len(NAMES), LOCK)
    for path in files:
        record = load(path)
        cfg = record["config"]
        task, algo = cfg["task"], cfg["algo"]
        group = record["group"]
        check(record == lock_record(group, algo, root, 42), path)
        check(path.stem == cfg["name"], path)
        array = samples_from(record)
        results[group, algo] = array
        entries = record["methods"]
        for role, values in zip(ROLES, array, strict=True):
            tasks.append({"任务": task, "算法": algo, "方法": role, "配置": entries[role],
                          "种子": 42, "训练目录": "runs/"+path.stem, "选参记录": record["origins"][entries[role]],
                          **dict(zip(TITLES, values, strict=True))})
        for i, pattern in enumerate((*CASES, "drift_mean")):
            paired.append({"任务": task, "算法": algo, "环境": pattern, **entries, **difference(array[:3, i]),
                           "关闭反馈平均AUC": array[3, i], "相对关闭反馈增加AUC": array[2, i]-array[3, i]})
    for family, names in (("MuJoCo", [g for g in NAMES if g != "multigoal_60k"]),
                          ("MultiGoal", ["multigoal_60k"])):
        for algo in BASELINES:
            values = np.array([results[g, algo] for g in names])
            avg = values.mean(axis=0)
            for role, scores in zip(ROLES, avg, strict=True):
                main.append({"任务组": family, "算法": algo, "方法": role,
                             **dict(zip(TITLES, scores, strict=True))})
            for i, p in enumerate((*CASES, "drift_mean")):
                labels.append({"任务组": family, "算法": algo, "环境": p, **difference(avg[:3, i]),
                               "关闭反馈平均AUC": avg[3, i], "相对关闭反馈增加AUC": avg[2, i]-avg[3, i],
                               "超过调优对照的任务数量": (values[:, 2, i]>values[:, 1, i]).sum(),
                               "任务数量": len(names)})
    save_csv(target/"逐任务AUC.csv", tasks)
    save_csv(target/"逐任务增幅和参数.csv", paired)
    save_csv(target/"AUC主表.csv", main)
    save_csv(target/"主表增幅.csv", labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", nargs="+", choices=BASELINES)
    action.add_argument("--train")
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=list(NAMES))
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze, args.groups, args.common)
    else:
        train(args.train)
