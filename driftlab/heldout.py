import numpy as np

from audit import BASELINES, DRIFTS, check, save_csv
from five import CONTROLS, difference


def summarize(tables, names, modes, selected, output):
    detail, summary, comparisons = [], [], []
    for algo, baseline in BASELINES.items():
        standard = algo+"/"+baseline
        for group, table in tables.items():
            methods = sorted(k for k in table if k.startswith(algo+"/"))
            controls = [k for k in methods if modes[k] in ("constant_target", "fixed")]
            adaptive = [k for k in methods if modes[k] not in CONTROLS]
            extended = [k for k in methods if modes[k] in CONTROLS]
            check(standard in controls and adaptive, (group, algo))
            task = names[group]
            main = selected[algo][task]
            best = max(extended, key=lambda k: table[k]["drift_mean"])
            meta = {"算法": algo, "任务": task, "调度候选数": len(adaptive),
                    "固定或自动调温候选数": len(controls), "纯时间调度候选数": len(extended)-len(controls)}
            for p in (*DRIFTS, "drift_mean"):
                scores = [table[k][p] for k in (standard, best, main)]
                comparisons.append({**meta, "环境": p, "AES": main, "常规对照": standard, "调优对照": best,
                                    **difference(scores)})
            for p in DRIFTS:
                training = [other for other in DRIFTS if other != p]

                def score(k):
                    return np.mean([table[k][q] for q in training])

                # 本次选参仅使用其余三种漂移，AES 与对照遵循相同规则。
                aes = max(adaptive, key=score)
                tuned = max(controls, key=score)
                scores = [table[k][p] for k in (standard, tuned, aes)]
                detail.append({**meta, "未参与选参的漂移": p, "AES": aes, "常规对照": standard, "调优对照": tuned,
                               "选参时AES平均AUC": score(aes), "选参时对照平均AUC": score(tuned),
                               **difference(scores)})
        for p in (*DRIFTS, "drift_mean"):
            rows = [r for r in detail if r["算法"] == algo and
                    (p == "drift_mean" or p == r["未参与选参的漂移"])]
            check(len(rows) == len(names)*(len(DRIFTS) if p == "drift_mean" else 1), (algo, p))
            means = [np.mean([r[key+"平均AUC"] for r in rows]) for key in ("常规对照", "调优对照", "AES")]
            summary.append({"算法": algo, "环境": p, **difference(means)})
    save_csv(output/"主表加入纯时间调度对照.csv", comparisons)
    save_csv(output/"轮流留出一种漂移.csv", detail)
    save_csv(output/"轮流留出一种漂移汇总.csv", summary)
