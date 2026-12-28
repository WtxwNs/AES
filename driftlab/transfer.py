import argparse
import json
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, check, identity, load, save_csv
from compare import batch_for, compare_initial
from confirm import LOCK, NAMES, ROLES, equivalent, match, read
from driftlab.paired import controls, sample
from five import difference
from frequency import GROUPS, PROFILES
from suite import catalog_for


PEAK = "保持全部领先的最高均值"
MEAN = "各任务四种漂移平均最高"
HISTORY = "历史误差比共用参数"
SELECTIONS = (PEAK, MEAN, HISTORY)


def choices(root, task, algo):
    directory = root/"五任务"
    peak, = [r for r in read(directory/"维持全部领先时的最高漂移平均AUC.csv") if r["算法"] == algo]
    best, = [r for r in read(directory/"各任务分别调参后按漂移汇总.csv")
             if r["算法"] == algo and r["环境"] == "drift_mean"]
    history = [r for r in read(directory/"跨任务候选排名.csv")
               if r["算法"] == algo and r["类型"] in ("td_ratio", "relative")]
    return {PEAK: peak[task], MEAN: best[task], HISTORY: history[0]["配置"]}


def extra(root, group, algo, segments):
    suffix = NAMES[group]+"_"+algo
    freq = load(LOCK/("freq_"+suffix+".json"))
    if segments == 5:
        sources, _ = controls(group, algo)
        original = load(LOCK/("check_"+suffix+".json"))["config"]
        name = "peak_"+suffix
    else:
        original = freq["config"]
        sources = {m: original["name"] for m in freq["origins"]}
        name = "dense_"+suffix
    selected = choices(root, original["task"], algo)
    ranking = {r["method"]: r["run"] for r in read(root/group/"ranking.csv")}
    signatures, origins, profiles = {}, {}, {}
    for kind, method in selected.items():
        parent = freq["profiles"][PROFILES[int(kind == HISTORY)]]
        profiles[kind] = {role: parent[role] if role != "AES" else method for role in ROLES[:3]}
        origin = ranking[method]
        meta = load(Path("runs")/origin/"manifest.json")
        check(42 not in meta["config"]["seeds"], origin)
        entry = next(r for r in meta["rows"] if algo+"/"+r["rule"]["name"] == method)
        if kind == HISTORY:
            rule = entry["rule"]
            check(rule["long_weight"] == 1. and rule["ratio_power"] > 0., method)
        if method in sources:
            continue
        origins[method] = origin
        row = dict(entry, pattern=original["patterns"][0], seed=42)
        signatures[method] = identity(original, row)
        check(signatures[method] == identity(dict(meta["config"], segments=segments), row), method)
        sources[method] = name
    if not origins:
        return profiles, sources, None
    labels = [m.split("/")[1] for m in origins]
    config = dict(original, name=name, control=labels[0], labels=labels)
    item = {"group": group, "config": config, "signatures": signatures, "origins": origins}
    item["profiles" if segments == 10 else "selections"] = profiles
    return profiles, sources, item


def freeze():
    items = [extra(Path("results"), g, a, n)[2] for g in GROUPS for a in BASELINES for n in (5, 10)]
    for item in filter(None, items):
        key = item["config"]["name"]
        check(not (LOCK/(key+".json")).exists() and not (Path("runs")/key).exists(), key)
    for item in filter(None, items):
        key = item["config"]["name"]
        with (LOCK/(key+".json")).open("x", encoding="utf-8") as stream:
            json.dump(item, stream, ensure_ascii=False, indent=2)
        print(key, *item["config"]["labels"])


def export(root, groups):
    rules = load(root/"entropy_rules.json")
    rules["history_shared"] = {}
    data, records = {}, []
    for group in GROUPS:
        catalog, task = catalog_for(groups[group])
        values = {(r["method"], r["pattern"]): float(r["auc"]) for r in read(root/group/"ranking.csv")}
        rules["peak_"+group], rules["mean_"+group] = {}, {}
        for algo in BASELINES:
            methods, _, _ = extra(root, group, algo, 5)
            for selection, profile in methods.items():
                label = profile["AES"]
                entry = catalog[label]
                if selection == HISTORY:
                    known = rules["history_shared"].setdefault(algo, entry)
                    check(known["method"] == label, task)
                else:
                    prefix = "peak_" if selection == PEAK else "mean_"
                    rules[prefix+group][algo] = entry
                data[group, selection, algo] = np.array([[values[profile[r], p] for p in DRIFTS]
                                                         for r in ROLES[:3]])
    for selection in SELECTIONS:
        for algo in BASELINES:
            series = np.mean([data[g, selection, algo] for g in GROUPS], axis=0)
            for i, p in enumerate((*DRIFTS, "drift_mean")):
                vector = series[:, i] if p in DRIFTS else series.mean(axis=1)
                records.append({"选参方式": selection, "算法": algo, "环境": p, **difference(vector)})
    save_csv(root/"五任务"/"补充选参结果.csv", records)
    (root/"entropy_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8", newline="\n")


def publish_transfer(root):
    output = root/"独立种子"
    records, checks, results, plans = [], [], [], set()
    for algo in BASELINES:
        values = {}
        for group in GROUPS:
            for segments, every in ((5, 10000), (10, 5000)):
                profiles, sources, plan = extra(root, group, algo, segments)
                names = {sources[m] for profile in profiles.values() for m in profile.values()}
                batches = {k: batch_for(k) for k in sorted(names)}
                if plan:
                    name = plan["config"]["name"]
                    plans.add(name)
                    check(plan == load(LOCK/(name+".json")), name)
                    meta = load(Path("runs")/name/"manifest.json")
                    check(equivalent(meta["config"], plan["config"]), name)
                    match(plan, meta["rows"])
                    a, b, _ = batches[name]
                    x, y, _ = batches[sources[algo+"/"+BASELINES[algo]]]
                    check([e["drift"] for e in b] == [e["drift"] for e in y], name)
                    checks.append(compare_initial(a, x, b, y))
                for kind, profile in profiles.items():
                    origins, rows = {}, []
                    for role in ROLES[:3]:
                        method = profile[role]
                        name = sources[method]
                        origins[role+"目录"] = "runs/"+name
                        rows.append(sample(batches[name], name, DRIFTS, method.split("/")[1], every))
                    v = np.stack(rows)
                    values[group, kind, segments] = v
                    for i, p in enumerate((*DRIFTS, "drift_mean")):
                        vector = v[:, i] if p in DRIFTS else v.mean(axis=1)
                        records.append({"选参方式": kind, "算法": algo, "任务": batches[name][0]["task"],
                                        "分段数": segments, "环境": p, **profile, **origins, **difference(vector)})
        for kind in SELECTIONS:
            single, double = [np.mean([values[g, kind, n] for g in GROUPS], axis=0) for n in (5, 10)]
            for title, matrix in (("五段", single), ("十段", double), ("两种频率等权平均", (single+double)*.5)):
                for i, p in enumerate((*DRIFTS, "drift_mean")):
                    vector = matrix[:, i] if p in DRIFTS else matrix.mean(axis=1)
                    results.append({"选参方式": kind, "漂移频率": title, "算法": algo,
                                    "环境": p, **difference(vector)})
    check(plans == {p.stem for tag in ("peak", "dense") for p in LOCK.glob(tag+"_*.json")}, plans)
    save_csv(output/"补充选参逐任务.csv", records)
    save_csv(output/"补充选参初始条件.csv", checks)
    save_csv(output/"补充选参结果.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    freeze()
