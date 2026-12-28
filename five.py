import csv
import math
from itertools import combinations

import numpy as np

from audit import BASELINES, DRIFTS, TIME_ONLY, check, delta_pct, save_csv


CASES = ("steady", *DRIFTS)
TITLES = ("稳态", "突变", "线性", "周期", "混合", "四种漂移平均")
LABELS = ("常规对照", "调优对照", "AES")
CONTROLS = {"fixed", "constant_target"} | TIME_ONLY


def averages(values):
    return np.concatenate((values, values[..., 1:].mean(-1, keepdims=True)), axis=-1)


def pick(scores, choices, modes, algo, excluded=None, feasible=None):
    tasks = list(scores)

    def vector(t, k):
        return [scores[t][k, p] for p in CASES]

    controls = np.array([[vector(t, choices[t, algo][j]) for t in tasks] for j in range(2)])
    options = []
    for t in tasks:
        names = sorted(k for k, p in scores[t] if p == "steady" and k.startswith(algo+"/")
                       and modes.get(k) not in CONTROLS and all((k, d) in scores[t] for d in DRIFTS))
        if excluded is not None:
            names = [k for k in names if k not in excluded[t]]
        check(names and all(k in modes for k in names), (t, algo))
        options.append(names)
    arrays = [np.array([vector(t, k) for k in keys]) for t, keys in zip(tasks, options, strict=True)]
    shape = tuple(map(len, options))
    total = math.prod(shape)
    case_ref = controls.mean(1).max(0)
    task_ref = controls[:, :, 1:].mean(2).max(0)
    check(np.all(case_ref > 0) and np.all(task_ref > 0), algo)
    # 按漂移平均 AUC 领先的任务数量分组。四种漂移均领先后，任务胜数更少的组合不可能胜出。
    winner, complete = (), 0
    gains = [x[:, 1:].mean(1)/ref-1. for x, ref in zip(arrays, task_ref, strict=True)]
    for count in range(len(tasks), -1, -1):
        for won in combinations(range(len(tasks)), count):
            sets = [np.flatnonzero((g > 0) == (j in won)) for j, g in enumerate(gains)]
            sizes = tuple(map(len, sets))
            size = math.prod(sizes)
            for first in range(0, size, 32768):
                local = np.unravel_index(np.arange(first, min(first+32768, size)), sizes)
                indices = tuple(s[i] for s, i in zip(sets, local, strict=True))
                candidates = np.stack([x[i] for x, i in zip(arrays, indices, strict=True)], axis=1)
                by_case = candidates.mean(1)
                case_gain = by_case/case_ref-1.
                wins = (case_gain[:, 1:] > 0).sum(1)
                steady = case_gain[:, 0] > 0
                if count == len(tasks):
                    complete += int(((wins == len(DRIFTS)) & steady).sum())
                minimum = np.minimum.reduce([g[i] for g, i in zip(gains, indices, strict=True)])
                lowest = np.minimum(case_gain.min(1), minimum)
                average = by_case[:, 1:].mean(1)
                if feasible is not None and count == len(tasks):
                    # 保留满足全部比较的组合，便于独立检查最大均值和最小增幅的取舍。
                    for j in np.flatnonzero((wins == len(DRIFTS)) & steady):
                        selected = [keys[i[j]] for keys, i in zip(options, indices, strict=True)]
                        cell_wins = candidates[j] > controls.max(0)
                        feasible.append({"算法": algo, "最小增幅百分比": 100.*lowest[j],
                                         "任务与条件分别比较领先数量": int(cell_wins.sum()),
                                         "任务与漂移分别比较领先数量": int(cell_wins[:, 1:].sum()),
                                         **difference([*controls[:, :, 1:].mean((1, 2)), average[j]]),
                                         **dict(zip(TITLES[:5], by_case[j], strict=True)),
                                         **dict(zip(tasks, selected, strict=True))})
                idx = np.lexsort((average, lowest, steady, wins))[-1]
                ordinal = np.ravel_multi_index(tuple(i[idx] for i in indices), shape)
                rank = (int(wins[idx]), count, int(steady[idx]), lowest[idx], average[idx], ordinal)
                if rank > winner:
                    winner = rank
        if winner and winner[0] == len(DRIFTS):
            break
    chosen = np.unravel_index(winner[-1], shape)
    selected = [keys[j] for keys, j in zip(options, chosen, strict=True)]
    best = np.stack([x[j] for x, j in zip(arrays, chosen, strict=True)])
    methods = [[choices[t, algo][i] for t in tasks] for i in range(2)]+[selected]
    summary = {"候选组合数量": total, "全部领先的组合数量": complete,
               "五种环境领先数量": winner[0]+winner[2], "任务均值领先数量": winner[1],
               "最小增幅百分比": 100.*winner[3]}
    return methods, averages(np.concatenate((controls, best[None]), axis=0)), summary


def difference(x):
    b, c, a = x
    return {"AES平均AUC": a, "常规对照平均AUC": b, "调优对照平均AUC": c,
            "相对常规对照增加AUC": a-b, "相对调优对照增加AUC": a-c,
            "相对常规对照提高百分比": delta_pct(a, b), "相对调优对照提高百分比": delta_pct(a, c)}


def comparable_runs(names, source, output):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    blocked, diagnostics = {}, []
    for g, task in names.items():
        folder = source/g
        blocked[g] = set()
        initial = {r["run"]: float(r["max_initial_episode_return_gap"])
                   for r in read(folder/"initial_comparison.csv")}
        returns, weights = {}, {}
        for r in read(folder/"启用反馈前核对.csv"):
            key = r["调度"]
            returns[key] = max(returns.get(key, 0.), float(r["启用前回合回报最大差值"]))
            weights[key] = max(weights.get(key, 0.), float(r["启用前熵系数最大差值"]))
        for row in read(folder/"ranking.csv"):
            if row["pattern"] != "drift_mean":
                continue
            key = row["method"]
            gap = initial[row["run"]]
            # 比较漂移训练时核对初始回合和延迟启动之前的每个评估点。
            same = gap == 0. and returns.get(key, 0.) == 0. and weights.get(key, 0.) == 0.
            if not same:
                blocked[g].add(key)
            diagnostics.append({"任务": task, "配置": key, "训练批次": row["run"],
                                "初始回合最大差值": gap, "反馈前回合最大差值": returns.get(key, ""),
                                "反馈前熵系数最大差值": weights.get(key, ""), "漂移前段一致": same})
    save_csv(output/"主表漂移初始条件.csv", diagnostics)
    return blocked


def report(scores, names, choices, modes, output, anchor, source=None):
    check(list(scores) == list(names), names)
    main, normalized, comparisons, details = [], [], [], []
    excluded = comparable_runs(names, source or output, output)
    sensitivity, eligible, optima = [], [], []
    settings = {}
    for algo in BASELINES:
        for g in names:
            check(not (set(choices[g, algo][:2]) & excluded[g]), (g, algo))
        feasible = [] if len(names) == 5 else None
        methods, values, summary = pick(scores, choices, modes, algo, excluded, feasible)
        if feasible is not None:
            check(len(feasible) == summary["全部领先的组合数量"], algo)
            for item in feasible:
                item["主表入选"] = [item[t] for t in names] == methods[2]
                for t, task in names.items():
                    item[task] = item.pop(t)
            eligible.extend(feasible)
            if feasible:
                optimal = max(feasible, key=lambda r: (r["AES平均AUC"], r["最小增幅百分比"], r["主表入选"]))
                optima.append(optimal)
        unconstrained, raw, counts = pick(scores, choices, modes, algo)
        for j, p in enumerate((*CASES, "drift_mean")):
            sensitivity.append({"算法": algo, "环境": p, **difference(raw.mean(1)[:, j]),
                                **dict(zip(names.values(), unconstrained[2], strict=True)), **counts})
        settings[algo] = methods
        means = values.mean(1)
        for i, label in enumerate(LABELS):
            fields = {"算法": algo, "方法": label}
            main.append({**fields, **dict(zip(TITLES, means[i], strict=True))})
            normalized.append({**fields, **dict(zip(TITLES, means[i]/anchor, strict=True))})
        for j, p in enumerate((*CASES, "drift_mean")):
            comparisons.append({"算法": algo, "环境": p, **difference(means[:, j]),
                                **dict(zip(names.values(), methods[-1], strict=True)), **summary})
            for i, task in enumerate(names.values()):
                details.append({"算法": algo, "任务": task, "环境": p, "AES": methods[2][i],
                                "常规对照": methods[0][i], "调优对照": methods[1][i],
                                **difference(values[:, i, j])})
    save_csv(output/"AUC主表.csv", main)
    save_csv(output/"nAUC主表.csv", normalized)
    save_csv(output/"主表增幅和参数.csv", comparisons)
    save_csv(output/"主表逐任务.csv", details)
    if eligible:
        save_csv(output/"满足全部领先条件的组合.csv", eligible)
        save_csv(output/"维持全部领先时的最高漂移平均AUC.csv", optima)
    save_csv(output/"包含全部初始条件的筛选.csv", sensitivity)
    paired(output, names, settings, comparisons, source or output)
    return settings


def paired(output, names, settings, comparisons, source):
    records, summary = [], []
    store = {}
    for i, (study, task) in enumerate(names.items()):
        with (source/study/"paired_seeds.csv").open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                key = task, r["method"], r["pattern"]
                samples = store.setdefault(key, {})
                seed = int(r["seed"])
                check(seed not in samples, key)
                samples[seed] = float(r["auc"])
        for algo, methods in settings.items():
            for p in (*DRIFTS, "drift_mean"):
                a, b, c = [store[task, k[i], p] for k in methods]
                check(a.keys() == b.keys() == c.keys(), (task, algo, p))
                for seed in sorted(a):
                    records.append({"算法": algo, "任务": task, "环境": p, "种子": seed,
                                    "AES": methods[2][i], "常规对照": methods[0][i], "调优对照": methods[1][i],
                                    **difference([a[seed], b[seed], c[seed]])})
    for algo, methods in settings.items():
        seeds = sorted({r["种子"] for r in records if r["算法"] == algo})
        for omitted in [None, *seeds]:
            scores = []
            for method in methods:
                values = []
                for task, k in zip(names.values(), method, strict=True):
                    data = store[task, k, "drift_mean"]
                    keep = [v for seed, v in data.items() if seed != omitted]
                    check(keep, (task, k, omitted))
                    values.append(np.mean(keep))
                scores.append(np.mean(values))
            row = difference(scores)
            if omitted is None:
                original = next(r for r in comparisons if r["算法"] == algo and r["环境"] == "drift_mean")
                for key, value in row.items():
                    np.testing.assert_allclose(value, original[key], rtol=1.e-11, atol=1.e-8)
            summary.append({"算法": algo, "排除的种子": omitted or "无", **row})
    save_csv(output/"主表漂移逐种子.csv", records)
    save_csv(output/"主表逐个排除种子.csv", summary)
