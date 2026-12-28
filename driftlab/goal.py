import json

import numpy as np

from audit import BASELINES, DRIFTS, check, load, save_csv
from five import CASES, CONTROLS, LABELS, TITLES, difference
from suite import catalog_for, read, reference_for


def report_goal(groups, root):
    group = "multigoal_60k"
    folder = root/group
    catalog, task = catalog_for(groups[group])
    check(task == "NonStationaryMultiGoal-v0", task)
    rows = read(folder/"ranking.csv")
    modes = {r["method"]: r["controller"] for r in rows}
    values = {(r["method"], r["pattern"]): float(r["auc"]) for r in rows}
    values.update({(r["算法与配置"], "steady"): float(r["平均AUC"])
                   for r in read(folder/"稳态原始AUC.csv")})
    choices = {r["算法"]: r for r in read(folder/"各算法固定一组调度参数.csv")}
    scores = {(r["method"], r["pattern"], int(r["seed"])): float(r["auc"])
              for r in read(folder/"paired_seeds.csv")}
    rules = load(root/"entropy_rules.json")
    rules["main_"+group] = {}
    table, summary, feedback, details = [], [], [], []

    def curve(name):
        return np.array([values[name, p] for p in (*CASES, "drift_mean")])

    for algo, default in BASELINES.items():
        baseline = algo+"/"+default
        tuned = choices[algo]["最强对照"]
        ref = np.maximum(curve(baseline), curve(tuned))
        keys = sorted(k for k in modes if k.startswith(algo+"/") and modes[k] not in CONTROLS
                      and (k, "steady") in values)
        check(keys and choices[algo]["常规对照"] == baseline, algo)

        def rank(k):
            v = curve(k)
            return int((v[:-1]>ref[:-1]).sum()), v[-1], v[0]

        selected = max(keys, key=rank)
        peer = reference_for(selected, catalog, algo, modes)
        check(peer and (peer, "steady") in values, (selected, peer))
        rules["main_"+group][algo] = catalog[selected]
        names = (baseline, tuned, selected)
        for label, name in zip((*LABELS, "关闭反馈"), (*names, peer), strict=True):
            table.append({"算法": algo, "方法": label, "配置": name,
                          **dict(zip(TITLES, curve(name), strict=True))})
        for i, p in enumerate((*CASES, "drift_mean")):
            metric = [curve(k)[i] for k in names]
            summary.append({"算法": algo, "环境": p, **dict(zip(LABELS, names, strict=True)),
                            **difference(metric), "五种环境领先数量": rank(selected)[0],
                            "候选数量": len(keys), "五种环境均领先的候选数量": sum(rank(k)[0]==5 for k in keys)})
            feedback.append({"算法": algo, "环境": p, "AES": selected, "关闭反馈": peer,
                             "AES平均AUC": metric[2], "关闭反馈平均AUC": values[peer, p],
                             "增加AUC": metric[2]-values[peer, p]})
            if p in DRIFTS:
                pairs = []
                for s in sorted(seed for k, pat, seed in scores if k == baseline and pat == p):
                    sample = [scores[k, p, s] for k in names]
                    pairs.append(sample)
                    details.append({"算法": algo, "环境": p, "种子": s,
                                    **dict(zip(LABELS, names, strict=True)), **difference(sample)})
                np.testing.assert_allclose(np.mean(pairs, axis=0), metric, rtol=1.e-12)
    save_csv(folder/"AUC主表.csv", table)
    save_csv(folder/"主表增幅和参数.csv", summary)
    save_csv(folder/"反馈消融.csv", feedback)
    save_csv(folder/"主表漂移逐种子.csv", details)
    (root/"entropy_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8", newline="\n")
