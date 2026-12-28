import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, check, delta_pct, load, save_csv
from five import CASES, LABELS, difference
from suite import read


def pooled(rows, algorithm, pattern):
    matched = [r for r in rows if r["算法"] == algorithm and r["环境"] == pattern]
    check(len(matched) == len({r["任务"] for r in matched}) == 5, (algorithm, pattern))
    return [np.mean([float(r[label+"平均AUC"]) for r in matched]) for label in LABELS]


def best_per_condition(root):
    folder = root/"五任务"
    raw = read(folder/"主表增幅和参数.csv")
    wider = read(folder/"主表加入纯时间调度对照.csv")
    comparisons, ceiling = [], []
    for pattern in (*CASES, "drift_mean"):
        points = [r for r in raw if r["环境"] == pattern]
        check(len(points) == 4, pattern)
        # 每列单独取最大值，仅用于显示这一列领先的算法。
        winners = [max(points, key=lambda r: float(r[k+"平均AUC"])) for k in LABELS]
        roles = {label: entry["算法"] for label, entry in zip(LABELS, winners, strict=True)}
        means = [float(entry[label+"平均AUC"]) for label, entry in zip(LABELS, winners, strict=True)]
        ceiling.append({"环境": pattern, **roles, **difference(means)})
        if pattern != "steady":
            for algo in BASELINES:
                values = pooled(wider, algo, pattern)
                comparisons.append({"算法": algo, "环境": pattern, **difference(values)})
    save_csv(folder/"每种条件的最高AUC.csv", ceiling)
    save_csv(folder/"加入纯时间调度的五任务平均.csv", comparisons)


def compare_switches(root):
    folder = root/"hopper_transfer_150k"
    primary = read(root/"五任务"/"主表逐任务.csv")
    selected, = {r["AES"] for r in primary if r["任务"] == "Hopper-v4" and r["算法"] == "ppo"}
    paired = {}
    for name in ("hopper_ppo_switch", "hopper_ppo_explore"):
        for suffix in ("", "_stationary"):
            path = Path("runs")/(name+suffix)
            meta = load(path/"manifest.json")
            events = [json.loads(s) for s in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
            steps = np.array([e["step"] for e in events])
            updates = np.array([e["updates"] for e in events])
            rewards = np.array([e["returns"] for e in events])
            auc = np.sum((rewards[1:]+rewards[:-1])*.5*np.diff(steps)[:, None, None], 0).mean(1)
            for i, row in enumerate(meta["rows"]):
                rule = row["rule"]
                condition = rule["base"], rule["adapt_after"], row["pattern"], row["seed"]
                first = paired.setdefault(condition, {})
                feedback = rule["ratio_power"] != 0.
                check(feedback not in first and rule["initial_coef"] == 0., (path, i))
                first[feedback] = ("ppo/"+rule["name"], auc[i], rewards[updates<=rule["adapt_after"], i])
    output = []
    for base, after in sorted({k[:2] for k in paired}):
        for p in (*CASES, "drift_mean"):
            rows = [v for (b, a, t, _), v in paired.items() if b == base and a == after and
                    (t == p or (p == "drift_mean" and t in DRIFTS))]
            check(len(rows) == (8 if p == "drift_mean" else 2), (p, base, after))
            for pair in rows:
                np.testing.assert_array_equal(pair[True][2], pair[False][2])
            score, ref = [np.mean([r[flag][1] for r in rows]) for flag in (True, False)]
            key = rows[0][True][0]
            output.append({"环境": p, "AES": key, "主表入选": key == selected,
                           "纯时间调度": rows[0][False][0], "开启前更新次数": after, "基础系数": base,
                           "开启前相同回合数": sum(r[True][2].size for r in rows),
                           "AES平均AUC": score, "纯时间调度平均AUC": ref, "增加AUC": score-ref,
                           "提高百分比": delta_pct(score, ref)})
    save_csv(folder/"固定开启时刻的反馈消融.csv", output)


def overview(root):
    data = defaultdict(list)
    folder = root/"五任务"

    def append(task, sample, selection, rows):
        for r in rows:
            if r["环境"] != "drift_mean":
                continue
            key = task, sample, selection
            values = [float(r[k+"平均AUC"]) for k in LABELS]
            data[key].append({"任务组": task, "数据": sample, "选参": selection,
                              "算法": r["算法"], **difference(values)})

    append("MuJoCo", "筛选", "五种条件共同筛选", read(folder/"主表增幅和参数.csv"))
    append("MuJoCo", "筛选", "各任务四种漂移平均最高", read(folder/"各任务分别调参后按漂移汇总.csv"))
    extra = read(folder/"补充选参结果.csv")
    for label in ("保持全部领先的最高均值", "历史误差比共用参数"):
        append("MuJoCo", "筛选", label, [r for r in extra if r["选参方式"] == label])
    append("MuJoCo", "筛选", "跨任务共用参数", read(folder/"跨任务共用调度参数.csv"))
    append("MuJoCo", "筛选", "主表与含纯时间调度的对照", read(folder/"加入纯时间调度的五任务平均.csv"))
    append("MuJoCo", "轮流留出一种漂移", "其余三种漂移选参", read(folder/"轮流留出一种漂移汇总.csv"))
    equal = read(folder/"相同候选数的预期AUC.csv")
    for protocol in ("四种漂移共同选参", "轮流留出一种漂移"):
        for kind in ("固定系数与固定目标熵", "加入纯时间调度"):
            append("MuJoCo", "相同候选数的期望值", protocol+"，"+kind,
                   [r for r in equal if r["选择方式"] == protocol and r["对照范围"] == kind])
    selected = read(root/"独立种子"/"主表增幅.csv")
    append("MuJoCo", "独立种子42", "五种条件共同筛选", [r for r in selected if r["任务组"] == "MuJoCo"])
    append("MuJoCo", "独立种子42", "跨任务共用参数", read(root/"独立种子"/"共用参数增幅.csv"))
    frequent = read(root/"加倍漂移频率"/"主表增幅.csv")
    for label in ("逐任务选参", "跨任务共用参数"):
        append("MuJoCo", "加倍漂移频率的种子42", label, [r for r in frequent if r["选参方式"] == label])
    pairs = root/"独立种子"/"两种频率AUC.csv"
    if pairs.is_file():
        for label in ("逐任务选参", "跨任务共用参数"):
            append("MuJoCo", "种子42两种频率平均", label,
                   [r for r in read(pairs) if r["选参方式"] == label and r["积分方式"] == "原始间隔"
                    and r["漂移频率"] == "两种频率等权平均"])
    supplement = root/"独立种子"/"补充选参结果.csv"
    if supplement.is_file():
        results = read(supplement)
        for title, frequency in (("独立种子42", "五段"), ("加倍漂移频率的种子42", "十段"),
                                 ("种子42两种频率平均", "两种频率等权平均")):
            for label in ("保持全部领先的最高均值", "各任务四种漂移平均最高", "历史误差比共用参数"):
                append("MuJoCo", title, label,
                       [r for r in results if r["选参方式"] == label and r["漂移频率"] == frequency])
    append("MultiGoal", "筛选", "五种条件共同筛选", read(root/"multigoal_60k"/"主表增幅和参数.csv"))
    append("MultiGoal", "独立种子42", "五种条件共同筛选", [r for r in selected if r["任务组"] == "MultiGoal"])
    joint = read(root/"事后联合筛选"/"分条件AUC.csv")
    for r in joint:
        if r["环境"] == "drift_mean":
            ref = max(float(r[k]) for k in ("常规对照", "逐任务调优对照", "共用调优对照"))
            v = [float(r["常规对照"]), ref, float(r["AES平均AUC"])]
            append("MuJoCo", r["数据"], "事后联合筛选，与三组对照最高值比较", [{**r, **difference(v)}])
    fresh = read(root/"六段独立验证"/"AUC主表.csv")
    for r in fresh:
        if r["环境"] == "drift_mean":
            for choice, ref in (("联合筛选AES", "逐任务调优对照"), ("共用AES", "共用调优对照")):
                v = [float(r[k]) for k in ("常规对照", ref, choice)]
                append("MuJoCo", "独立种子17六段", choice, [{**r, **difference(v)}])
    append("MuJoCo", "留出种子42和17等权", "跨任务共用参数", read(root/"共用参数留出种子等权AUC.csv"))
    detailed = read(root/"留出验证"/"积分间隔与任务敏感性.csv")
    append("MuJoCo", "留出种子42和17等权，统一间隔", "跨任务共用参数",
           [r for r in detailed if r["积分方式"] == "统一间隔" and r["排除任务"] == "无"])
    for title, rows in data.items():
        check(len(rows) == 4 and {r["算法"] for r in rows} == set(BASELINES), title)
    save_csv(root/"漂移平均AUC总表.csv", [r for rows in data.values() for r in rows])
