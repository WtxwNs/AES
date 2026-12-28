import math

import numpy as np

from audit import BASELINES, DRIFTS, TIME_ONLY, check, save_csv
from five import difference
from suite import read


def expected_best(entries, size, train, test):
    # 从 n 个已运行配置中等概率选 k 个，训练排名第 i 的配置获选时，其余候选都在它之后。
    check(1 <= size <= len(entries), size)
    ordered = sorted(entries, key=lambda m: (-math.fsum(entries[m][j] for j in train), m))
    n = len(ordered)
    denom = math.comb(n, size)
    weights = [math.comb(n-i-1, size-1) for i in range(n-size+1)]
    check(sum(weights) == denom, size)
    return math.fsum(w*entries[ordered[i]][test] for i, w in enumerate(weights))/denom


def search_budget(root, groups):
    output = root/"五任务"
    allowed = {(r["任务"], r["配置"]) for r in read(output/"主表漂移初始条件.csv") if r["漂移前段一致"] == "True"}
    comparisons, summary = [], []
    protocols = ("四种漂移共同选参", "轮流留出一种漂移")
    kinds = ("固定系数与固定目标熵", "加入纯时间调度")
    for group, task in groups.items():
        rows = read(root/group/"ranking.csv")
        modes = {r["method"]: r["controller"] for r in rows if (task, r["method"]) in allowed}
        scores = {(r["method"], r["pattern"]): float(r["auc"]) for r in rows}
        for algo, name in BASELINES.items():
            base = algo+"/"+name
            values = {k: [scores[k, p] for p in DRIFTS] for k in modes if k.startswith(algo+"/")}
            fixed = {k: v for k, v in values.items() if modes[k] in ("fixed", "constant_target")}
            time = {k: v for k, v in values.items() if modes[k] in TIME_ONLY}
            aes = {k: v for k, v in values.items() if k not in fixed and k not in time}
            for kind, other in zip(kinds, (fixed, {**fixed, **time}), strict=True):
                k = min(len(aes), len(other))
                check(base in other and k > 0, (task, algo))
                for protocol in protocols:
                    for i, p in enumerate(DRIFTS):
                        train = [j for j in range(4) if protocol == protocols[0] or i != j]
                        selected = [expected_best(pool, k, train, i) for pool in (other, aes)]
                        comparisons.append({"算法": algo, "任务": task, "对照范围": kind, "选择方式": protocol,
                                            "环境": p, "调度候选总数": len(aes), "对照候选总数": len(other),
                                            "每方候选数": k, **difference([values[base][i], *selected])})
    for kind in kinds:
        for protocol in protocols:
            for algo in BASELINES:
                matched = [r for r in comparisons if r["算法"] == algo and r["对照范围"] == kind
                           and r["选择方式"] == protocol]
                for p in (*DRIFTS, "drift_mean"):
                    chosen = [r for r in matched if p in ("drift_mean", r["环境"])]
                    check(len(chosen) == len(groups)*(4 if p == "drift_mean" else 1), p)
                    vector = [np.mean([r[h+"平均AUC"] for r in chosen]) for h in ("常规对照", "调优对照", "AES")]
                    summary.append({"算法": algo, "对照范围": kind, "选择方式": protocol,
                                    "环境": p, **difference(vector)})
    save_csv(output/"相同候选数逐任务.csv", comparisons)
    save_csv(output/"相同候选数的预期AUC.csv", summary)
