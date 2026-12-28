import json
from itertools import product

import numpy as np

from audit import BASELINES, DRIFTS, check, delta_pct, load, save_csv
from frequency import GROUPS
from suite import catalog_for, read


DATASETS = ("选参种子五段", "种子42五段", "种子42十段")
REFERENCES = ("常规对照", "逐任务调优对照", "共用调优对照")


def publish_joint(root, groups):
    candidates = read(root/"独立种子"/"两种频率逐任务.csv")
    rows = [r for r in candidates if r["分段数"] == "5" or r["评估间隔"] == "5000"]
    rows.extend(read(root/"独立种子"/"补充选参逐任务.csv"))
    values, names, catalog, lookup = {}, {}, {}, {}
    for group in GROUPS:
        catalog[group], task = catalog_for(groups[group])
        names[group] = task
        lookup[task] = group
        for r in read(root/group/"ranking.csv"):
            values[group, r["method"], 0, r["pattern"]] = float(r["auc"])
    available, refs = {}, {}
    for r in rows:
        group, algo = lookup[r["任务"]], r["算法"]
        available.setdefault((group, algo), set()).add(r["AES"])
        for role in ("AES", "常规对照", "调优对照"):
            key = group, r[role], int(r["分段数"])//5, r["环境"]
            v = float(r[role+"平均AUC"])
            np.testing.assert_allclose(values.setdefault(key, v), v, rtol=1.e-12)
        if r["选参方式"] in ("逐任务选参", "跨任务共用参数"):
            refs[group, algo, "常规对照"] = r["常规对照"]
            ref = REFERENCES[1 if r["选参方式"] == "逐任务选参" else 2]
            refs[group, algo, ref] = r["调优对照"]

    def vector(g, k):
        return np.array([[values[g, k, d, p] for p in DRIFTS] for d in range(3)])

    rules = load(root/"entropy_rules.json")
    for g in GROUPS:
        rules["joint_"+g] = {}
    summary, detail, ranking = [], [], []
    for algo in BASELINES:
        controls = np.array([[vector(g, refs[g, algo, k]) for g in GROUPS] for k in REFERENCES])
        comparable = controls.mean(1)
        target = comparable.mean(2).max(0)
        proposals = [sorted(available[g, algo]) for g in GROUPS]
        options = list(product(*proposals))
        arrays = np.array([[vector(g, m) for g, m in zip(GROUPS, option, strict=True)] for option in options])
        pooled = arrays.mean(1)
        mean = pooled.mean(2)
        ratios = mean/target-1.
        worst = ratios.min(1)
        counts = (pooled>comparable.max(0)).sum((1, 2))
        order = np.lexsort((mean.mean(1), counts, worst))[::-1]
        idx = order[0]
        for rank, j in enumerate(order, start=1):
            ranking.append({"算法": algo, "排名": rank, "最小提高百分比": worst[j]*100.,
                            "十二项漂移领先数量": counts[j], **dict(zip(DATASETS, mean[j], strict=True)),
                            **dict(zip(names.values(), options[j], strict=True))})
        for i, g in enumerate(GROUPS):
            entry = options[idx][i]
            rules["joint_"+g][algo] = catalog[g][entry]
            for d, label in enumerate(DATASETS):
                scores = {k: controls[j, i, d].mean() for j, k in enumerate(REFERENCES)}
                detail.append({"算法": algo, "任务": names[g], "数据": label, "配置": entry,
                               "AES平均AUC": arrays[idx, i, d].mean(), **scores})
        for d, label in enumerate(DATASETS):
            for i, p in enumerate((*DRIFTS, "drift_mean")):
                score = pooled[idx, d, i] if p in DRIFTS else mean[idx, d]
                ref = comparable[:, d, i] if p in DRIFTS else comparable[:, d].mean(1)
                check(np.all(ref > 0.), (algo, label))
                summary.append({"算法": algo, "数据": label, "环境": p, "组合数": len(options),
                                "AES平均AUC": score, **dict(zip(REFERENCES, ref, strict=True)),
                                "相对最高对照提高百分比": delta_pct(score, max(ref)),
                                **dict(zip(names.values(), options[idx], strict=True))})
    folder = root/"事后联合筛选"
    folder.mkdir(exist_ok=True)
    save_csv(folder/"全部组合.csv", ranking)
    save_csv(folder/"逐任务AUC.csv", detail)
    save_csv(folder/"分条件AUC.csv", summary)
    (root/"entropy_rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8", newline="\n")
