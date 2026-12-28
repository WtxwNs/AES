import argparse
import json
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, check, delta_pct, identity, load, save_csv
from compare import batch_for, compare_initial
from confirm import LOCK, NAMES, ROLES, equivalent, match
from frequency import GROUPS, PROFILES, comparisons


def controls(group, algo):
    suffix = NAMES[group]+"_"+algo
    parent = load(LOCK/("check_"+suffix+".json"))
    common = load(LOCK/("common_"+suffix+".json"))
    experiment = load(LOCK/("freq_"+suffix+".json"))
    original = parent["config"]
    sources = {k: original["name"] for k in parent["signatures"]}
    sources.update(common["runs"])
    missing = [k for k in experiment["origins"] if k not in sources]
    key = "paired_"+suffix
    signatures, origins = {}, {}
    for method in missing:
        check(method in [v["关闭反馈"] for v in experiment["profiles"].values()], method)
        name = experiment["origins"][method]
        data = load(Path("runs")/name/"manifest.json")
        row = next(r for r in data["rows"] if algo+"/"+r["rule"]["name"] == method)
        entry = {**row, "seed": 42, "pattern": DRIFTS[0]}
        check(identity(experiment["config"], entry) == experiment["signatures"][method], key)
        signatures[method] = identity(original, dict(entry, pattern="steady"))
        origins[method] = name
        sources[method] = key
    if not missing:
        return sources, None
    labels = [m.split("/")[1] for m in missing]
    params = dict(original, name=key, labels=labels, control=labels[0])
    return sources, {"group": group, "config": params, "signatures": signatures, "origins": origins}


def freeze(algos):
    entries = [controls(g, a)[1] for g in GROUPS for a in algos]
    for item in filter(None, entries):
        key = item["config"]["name"]
        check(not (LOCK/(key+".json")).exists() and not (Path("runs")/key).exists(), key)
    for item in filter(None, entries):
        key = item["config"]["name"]
        with (LOCK/(key+".json")).open("x", encoding="utf-8") as stream:
            json.dump(item, stream, indent=2, ensure_ascii=False)
        print(key, *item["config"]["labels"])


def sample(folder, key, patterns, label, interval):
    cfg, events, scores = folder
    check(cfg["name"] == key and cfg["seeds"] == [42], key)
    kept = [e for e in events if e["step"] % interval == 0]
    t = np.array([e["step"] for e in kept])
    np.testing.assert_array_equal(t, np.arange(0, 150001, interval))
    indices = [scores[p, 42, label]["row"] for p in patterns]
    values = np.array([e["returns"] for e in kept])[:, indices].mean(2)
    areas = (.5*(values[1:]+values[:-1])*np.diff(t)[:, None]).sum(0)
    if cfg["every"] == interval:
        np.testing.assert_allclose(areas, [scores[p, 42, label]["auc"] for p in patterns], rtol=1.e-12)
    return areas


def publish_paired(root):
    output = root/"独立种子"
    detail, diagnostics, summary, sensitivity = [], [], [], []
    plans = set()
    # 两种频率分别按各自的记录积分，另以相同的一万步评估间隔复核。
    for algo in BASELINES:
        values = {}
        for group in GROUPS:
            suffix = NAMES[group]+"_"+algo
            sources, plan = controls(group, algo)
            experiment = load(LOCK/("freq_"+suffix+".json"))
            regular = {k: batch_for(k) for k in sorted(set(sources.values()))}
            fast = batch_for(experiment["config"]["name"])
            if plan:
                name = plan["config"]["name"]
                plans.add(name)
                check(plan == load(LOCK/(name+".json")), name)
                meta = load(Path("runs")/name/"manifest.json")
                check(equivalent(meta["config"], plan["config"]), name)
                match(plan, meta["rows"])
                for profile in experiment["profiles"].values():
                    if sources[profile["关闭反馈"]] != name:
                        continue
                    a, b, _ = regular[name]
                    x, y, _ = regular[sources[profile["AES"]]]
                    check([e["drift"] for e in b] == [e["drift"] for e in y], name)
                    diagnostics.append(compare_initial(a, x, b, y))
            for profile in PROFILES:
                methods = experiment["profiles"][profile]
                for segments, every in ((5, 10000), (10, 5000), (10, 10000)):
                    series, origins = [], {}
                    for role in ROLES:
                        method = methods[role]
                        name = sources[method] if segments == 5 else experiment["config"]["name"]
                        origins[role+"目录"] = "runs/"+name
                        data = regular[name] if segments == 5 else fast
                        series.append(sample(data, name, DRIFTS, method.split("/")[1], every))
                    scores = np.asarray(series)
                    values[group, profile, segments, every] = scores
                    for i, p in enumerate((*DRIFTS, "drift_mean")):
                        vector = scores[:, i] if i < len(DRIFTS) else scores.mean(1)
                        detail.append({"任务": fast[0]["task"], "算法": algo, "选参方式": profile,
                                       "分段数": segments, "评估间隔": every, "环境": p,
                                       **methods, **origins, **comparisons(vector)})
        for profile in PROFILES:
            for kind, intervals in (("原始间隔", (10000, 5000)), ("统一间隔", (10000, 10000))):
                parts = [np.stack([values[g, profile, n, every] for g in GROUPS])
                         for n, every in zip((5, 10), intervals, strict=True)]
                for category, data in zip(("五段", "十段", "两种频率等权平均"),
                                          (*parts, (parts[0]+parts[1])*.5), strict=True):
                    for i, p in enumerate((*DRIFTS, "drift_mean")):
                        v = data[:, :, i] if i < len(DRIFTS) else data.mean(2)
                        summary.append({"选参方式": profile, "积分方式": kind, "漂移频率": category,
                                        "算法": algo, "环境": p, **comparisons(v.mean(0)),
                                        "超过调优对照的任务数量": int((v[:, 2]>v[:, 1]).sum())})
        # 同一个跨任务调度同时与两套预先确定的基线比较，逐个剔除任务时保留所有配置。
        tasks = [load(LOCK/("check_"+NAMES[g]+"_"+algo+".json"))["config"]["task"] for g in GROUPS]
        for label, freq in (("五段", [(5, 10000)]), ("十段", [(10, 5000)]),
                            ("两种频率等权平均", [(5, 10000), (10, 5000)])):
            a, b = [np.array([np.mean([values[g, profile, n, every] for n, every in freq], axis=(0, 2))
                              for g in GROUPS]) for profile in PROFILES]
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            for omitted in (None, *tasks):
                keep = np.array([name != omitted for name in tasks])
                x = b[keep, 2]
                references = {"常规对照": b[:, 0], "共用调优对照": b[:, 1], "逐任务调优对照": a[:, 1],
                              "关闭反馈": b[:, 3], "逐任务事后最高对照": np.maximum.reduce([b[:, 0], a[:, 1], b[:, 1]])}
                for kind, raw in references.items():
                    y = raw[keep]
                    check(np.all(y > 0), algo)
                    sensitivity.append({"算法": algo, "漂移频率": label, "排除任务": omitted or "无", "对照": kind,
                                        "共用AES平均AUC": x.mean(), "对照平均AUC": y.mean(),
                                        "相对提高百分比": delta_pct(x.mean(), y.mean()),
                                        "逐任务百分比的平均值": 100.*np.mean(x/y-1.),
                                        "领先任务数量": int((x>y).sum()), "任务数": len(x)})
    check(plans == {p.stem for p in LOCK.glob("paired_*.json")}, plans)
    save_csv(output/"两种频率逐任务.csv", detail)
    save_csv(output/"两种频率AUC.csv", summary)
    save_csv(output/"反馈消融初始条件.csv", diagnostics)
    save_csv(output/"共用参数与不同对照.csv", sensitivity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", required=True, nargs="+", choices=BASELINES)
    freeze(parser.parse_args().freeze)
