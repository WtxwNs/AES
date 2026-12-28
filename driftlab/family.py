import json

import numpy as np

from audit import BASELINES, DRIFTS, check, load, save_csv
from driftlab.budget import search_budget
from driftlab.heldout import summarize
from five import CONTROLS, difference, report
from suite import catalog_for, collect, matched_scores, read, reference_for


def across_tasks(tables, names, modes, choices, main, output):
    comparisons, shared, ranking = [], [], []
    all_keys = set.intersection(*(set(t) for t in tables.values()))
    for algo, default in BASELINES.items():
        keys = sorted(k for k in all_keys if k.startswith(algo+"/"))

        def mean(k, pattern="drift_mean"):
            return np.mean([table[k][pattern] for table in tables.values()])

        ordered = sorted(keys, key=mean, reverse=True)
        same = [algo+"/"+default, next(k for k in ordered if modes[k] in ("fixed", "constant_target")),
                next(k for k in ordered if modes[k] not in CONTROLS)]
        for name in ordered:
            ranking.append({"算法": algo, "配置": name, "类型": modes[name], "平均AUC": mean(name),
                            **{names[g]: t[name]["drift_mean"] for g, t in tables.items()}})
        for p in (*DRIFTS, "drift_mean"):
            scores = [np.mean([tables[g][choices[g, algo][i]][p] for g in names]) for i in range(3)]
            comparisons.append({"算法": algo, "环境": p, **difference(scores),
                                **{task: choices[g, algo][2] for g, task in names.items()}})
            shared.append({"算法": algo, "环境": p, "AES": same[2], "常规对照": same[0], "调优对照": same[1],
                           **difference([mean(k, p) for k in same])})
        # 用任务内均值重算主表，独立检查各任务的权重。
        primary = main[algo]
        values = [tables[g][primary[t]]["drift_mean"] for g, t in names.items()]
        np.testing.assert_allclose(np.mean(values), float(primary["AES平均AUC"]), rtol=1.e-12)
    save_csv(output/"各任务分别调参后按漂移汇总.csv", comparisons)
    save_csv(output/"跨任务共用调度参数.csv", shared)
    save_csv(output/"跨任务候选排名.csv", ranking)


def extended(groups, root):
    tables, names, modes = collect(groups, root, expanded=True)
    check(len(names) == 5, names)
    output = root/"五任务"
    output.mkdir(parents=True, exist_ok=True)
    selected, sources, scores, anchors, choices = [], {}, {}, [], {}
    for g, task in names.items():
        for row in read(root/g/"各算法固定一组调度参数.csv"):
            selected.append({"任务": task, **row})
            choices[g, row["算法"]] = (row["常规对照"], row["最强对照"], row["调度配置"])
        records = read(root/g/"稳态归一化AUC.csv")
        scores[g] = {(r["算法与配置"], r["情形"]): float(r["平均AUC"]) for r in records}
        anchors.append(scores[g]["sac/auto", "steady"])
        sources[g], name = catalog_for(groups[g])
        check(name == task, g)
    save_csv(output/"各任务分别调参.csv", selected)
    report(scores, names, choices, modes, output, np.mean(anchors), source=root)
    main = {r["算法"]: r for r in read(output/"主表增幅和参数.csv") if r["环境"] == "drift_mean"}
    across_tasks(tables, names, modes, choices, main, output)
    summarize(tables, names, modes, main, output)
    search_budget(root, names)
    controls = []
    rules = load(root/"entropy_rules.json")
    rules["full_shared"] = {r["算法"]: sources[next(iter(names))][r["AES"]]
                            for r in read(output/"跨任务共用调度参数.csv") if r["环境"] == "drift_mean"}
    for g, task in names.items():
        rules["full_"+g] = {a: sources[g][row[task]] for a, row in main.items()}
        before = read(root/g/"启用反馈前核对.csv")
        steady = read(root/g/"稳态启用反馈前核对.csv")
        seeds = read(root/g/"paired_seeds.csv")
        for algo, row in main.items():
            method = row[task]
            ref = reference_for(method, sources[g], algo, modes)
            if ref is None:
                check(not groups[g].get("complete_controls", False), (g, method))
                print("待补充消融", g, method)
                continue
            controls.append(matched_scores("五任务共同筛选", task, algo, method, ref,
                                           tables[g], before, steady, seeds))
    save_csv(output/"反馈消融.csv", controls)
    (root/"entropy_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8", newline="\n")
