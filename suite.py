import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, check, delta_pct, identity, load, save_csv
from driftlab.heldout import summarize
from five import CONTROLS, report


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def catalog_for(cfg):
    names = cfg["runs"]+[name for pair in cfg.get("joint", []) for name in pair]
    catalog = {}
    for name in names:
        meta = load(Path("runs")/name/"manifest.json")
        conf = meta["config"]
        for row in meta["rows"][:len(conf["labels"])]:
            rule = row["rule"]
            key = conf["algo"]+"/"+rule["name"]
            origin = catalog.setdefault(key, {"method": key, "rule": rule, "source": []})
            check(origin["rule"] == rule, key)
            origin["source"].append(name)
            if rule["mode"] == "auto":
                origin.update(temperature_lr=conf["alpha_lr"]*rule.get("lr_factor", 1.),
                              entropy_per_action=rule.get("final_entropy", -1.))
    return catalog, conf["task"]


def collect(groups, output, expanded=False):
    tables, names, modes, signatures = {}, {}, {}, {}
    for study, cfg in groups.items():
        if not cfg.get("mujoco") and not (expanded and cfg.get("additional")):
            continue
        path = output/study
        records = read(path/"ranking.csv")
        data = {}
        for r in records:
            k, p = r["method"], r["pattern"]
            check(modes.setdefault(k, r["controller"]) == r["controller"], k)
            data.setdefault(k, {})[p] = float(r["auc"])
        for name in cfg["runs"]+[n for pair in cfg.get("joint", []) for n in pair]:
            m = load(Path("runs")/name/"manifest.json")
            meta = m["config"]
            check(names.setdefault(study, meta["task"]) == meta["task"], study)
            for row in m["rows"][:len(meta["labels"])]:
                key = meta["algo"]+"/"+row["rule"]["name"]
                if key not in data:
                    continue
                code = identity(dict(meta, task="MuJoCo"), dict(row, seed=0, pattern="shared"))
                check(signatures.setdefault(key, code) == code, key)
        for k, auc in data.items():
            check(set(auc) == {"drift_mean", *DRIFTS}, k)
            np.testing.assert_allclose(np.mean([auc[p] for p in DRIFTS]), auc["drift_mean"], rtol=1.e-12)
        tables[study] = data
    check(len(names) == len(set(names.values())), names)
    return tables, names, modes


def aggregate(tables, names, modes, by_task, anchor, output):
    # 每个任务只允许一组参数。各任务等权，种子数量不会改变任务权重。
    selected, details, maxima = [], [], []
    for algo, standard in BASELINES.items():
        default = algo+"/"+standard
        if not all(default in table for table in tables.values()):
            continue
        entries = list(tables)
        trials = []
        for study in entries:
            keys = sorted(key for key in tables[study] if key.startswith(algo+"/") and
                          modes[key] not in CONTROLS)
            trials.append(keys)
        grid = np.array(list(product(*(range(len(t)) for t in trials))))
        scores = []
        for j, study in enumerate(entries):
            v = np.array([[tables[study][k][p] for p in DRIFTS] for k in trials[j]])
            scores.append(v[grid[:, j]])
        scores = np.stack(scores, axis=1)
        regular, strongest = [], []
        for study in entries:
            optimal = by_task[study][algo]["最强对照"]
            regular.append([tables[study][default][p] for p in DRIFTS])
            strongest.append([tables[study][optimal][p] for p in DRIFTS])
        regular, strongest = np.asarray(regular), np.asarray(strongest)
        reg, ref = regular.mean(0), strongest.mean(0)
        means = scores.mean(1)
        per_drift = np.logical_and(means > reg, means > ref)
        per_task = scores.mean(2) > strongest.mean(1)
        average = means.mean(1)
        # 同时记录单纯按平均 AUC 排序和优先覆盖漂移类型的选择。
        counts = per_drift.sum(1)
        eligible = average > ref.mean()
        robust = np.lexsort((average, per_task.sum(1), counts, eligible))[-1]
        full = int(((counts == len(DRIFTS)) & per_task.all(1)).sum())
        # 多种配置取得相同积分时沿用任务内排名，保证两张表的参数名称相同。
        local = tuple(trials[j].index(by_task[s][algo]["调度配置"]) for j, s in enumerate(entries))
        best_mean = np.ravel_multi_index(local, tuple(map(len, trials)))
        np.testing.assert_allclose(average[best_mean], average.max(), rtol=1.e-12)
        for index, dest in ((best_mean, maxima), (robust, selected)):
            labels = [keys[ix] for keys, ix in zip(trials, grid[index], strict=True)]
            if dest is maxima:
                np.testing.assert_allclose(scores[index].mean(1),
                                           [float(by_task[s][algo]["调度平均AUC"]) for s in entries],
                                           rtol=1.e-12)
            for j, p in enumerate((*DRIFTS, "drift_mean")):
                def group(v):
                    return v[j] if p in DRIFTS else v.mean()

                a, b, c = (group(v) for v in (means[index], reg, ref))
                dest.append({"算法": algo, "漂移": p, **dict(zip(names.values(), labels, strict=True)),
                             "调度AUC": a, "常规对照AUC": b, "任务内最强对照AUC": c,
                             "相对常规对照提高百分比": delta_pct(a, b),
                             "相对任务内最强对照提高百分比": delta_pct(a, c),
                             "调度nAUC": a/anchor if anchor else "", "常规对照nAUC": b/anchor if anchor else "",
                             "任务内最强对照nAUC": c/anchor if anchor else "",
                             "同时超过两类对照的漂移数量": counts[index],
                             "平均超过最强对照的任务数量": per_task[index].sum(),
                             "候选组合数量": len(grid), "所有漂移和所有任务均值领先的组合数量": full})
        for i, study in enumerate(entries):
            label = trials[i][grid[robust, i]]
            for j, p in enumerate((*DRIFTS, "drift_mean")):
                a, b, c = (v[i, j] if p in DRIFTS else v[i].mean()
                           for v in (scores[robust], regular, strongest))
                details.append({"算法": algo, "任务": names[study], "漂移": p, "调度": label,
                                "常规对照": default, "任务内最强对照": by_task[study][algo]["最强对照"],
                                "调度AUC": a, "常规对照AUC": b, "任务内最强对照AUC": c,
                                "相对常规对照提高百分比": delta_pct(a, b),
                                "相对任务内最强对照提高百分比": delta_pct(a, c)})
    if maxima:
        save_csv(output/"各任务分别调参后按漂移汇总.csv", maxima)
        save_csv(output/"四种漂移共同筛选.csv", selected)
        save_csv(output/"四种漂移共同筛选逐任务结果.csv", details)


def sensitivity(names, output, common):
    samples, paired, omissions = {}, [], []
    for group, task in names.items():
        for r in read(output/group/"paired_seeds.csv"):
            if r["pattern"] == "drift_mean":
                samples.setdefault((task, r["method"]), {})[int(r["seed"])] = float(r["auc"])
    for r in common:
        if r["漂移"] != "drift_mean":
            continue
        keys = (r["调度"], r["常规对照"], r["最强共用对照"])
        seeds = set()
        for task in names.values():
            a, b, c = (samples[task, k] for k in keys)
            check(a.keys() == b.keys() == c.keys(), task)
            seeds.update(a)
            for seed in sorted(a):
                paired.append({"算法": r["算法"], "任务": task, "种子": seed, "调度": keys[0],
                               "常规对照": keys[1], "最强共用对照": keys[2], "调度AUC": a[seed],
                               "常规对照AUC": b[seed], "最强共用对照AUC": c[seed],
                               "相对常规对照增加AUC": a[seed]-b[seed],
                               "相对最强共用对照增加AUC": a[seed]-c[seed]})
        for exclude in [None, *sorted(seeds)]:
            def trimmed(key):
                return np.mean([np.mean([area for seed, area in samples[t, key].items() if seed != exclude])
                                for t in names.values()])
            x, y, z = map(trimmed, keys)
            if exclude is None:
                np.testing.assert_allclose([x, y, z], [float(r[k]) for k in
                                           ("调度AUC", "常规对照AUC", "最强共用对照AUC")], rtol=1.e-12)
            omissions.append({"算法": r["算法"], "调度": keys[0], "排除的种子": exclude or "无",
                              "调度AUC": x, "常规对照AUC": y, "最强共用对照AUC": z,
                              "相对常规对照提高百分比": delta_pct(x, y),
                              "相对最强共用对照提高百分比": delta_pct(x, z)})
    save_csv(output/"跨任务共用参数逐种子结果.csv", paired)
    save_csv(output/"共用参数逐个排除种子.csv", omissions)


def conditions(tables, names, by_task, groups, output, common, anchor, modes):
    scores = {}
    selections = {}
    coverage = []
    for study in tables:
        data = read(output/study/"稳态归一化AUC.csv")
        scores[study] = {(r["算法与配置"], r["情形"]): float(r["平均AUC"]) for r in data}
        for algo, row in by_task[study].items():
            selections[study, algo] = (row["常规对照"], row["最强对照"], row["调度配置"])
    measures = {"AUC": 1., "nAUC": anchor}
    balanced = {r["算法"]: r for r in read(output/"四种漂移共同筛选.csv") if r["漂移"] == "drift_mean"}
    sd = {r["算法"]: r for r in common if r["漂移"] == "drift_mean"}
    for title, denominator in measures.items():
        rows = []
        for algo, row in sd.items():
            shared = (row["常规对照"], row["最强共用对照"], row["调度"])
            for scope in ("跨任务共用参数", "各任务分别调参", "四种漂移共同筛选"):
                for i, label in enumerate(("常规对照", "最强对照", "调度")):
                    methods = {s: shared[i] if scope == "跨任务共用参数" else selections[s, algo][i] for s in tables}
                    if scope == "四种漂移共同筛选" and label == "调度":
                        methods = {s: balanced[algo][names[s]] for s in tables}
                    r = {"算法": algo, "选参方式": scope, "类别": label, "指标": title,
                         **{names[s]: k for s, k in methods.items()}}
                    for p in ("steady", *DRIFTS, "drift_mean"):
                        missing = [s for s, k in methods.items() if (k, p) not in scores[s]]
                        if missing:
                            check(p == "steady", (missing, p))
                            for s in missing:
                                check(not groups[s].get("complete_steady", False), (s, methods[s]))
                                coverage.append((s, methods[s]))
                            r[p] = ""
                        else:
                            r[p] = np.mean([scores[s][k, p] for s, k in methods.items()])/denominator
                    rows.append(r)
        save_csv(output/("三个任务五种环境条件"+title+".csv"), rows)
    for item in sorted(set(coverage)):
        print("待补充稳态", *item)
    report(scores, names, selections, modes, output, anchor)


def profile(tables, names, modes, output, groups):
    common = set.intersection(*(set(data) for data in tables.values()))
    averages, unified, tuned, transfer = [], [], [], []
    by_task = {}
    anchors = []
    for study in tables:
        rows = read(output/study/"各算法固定一组调度参数.csv")
        by_task[study] = {r["算法"]: r for r in rows}
        if "anchor" in groups[study]:
            norm = read(output/study/"稳态归一化AUC.csv")
            anchors.append(next(float(r["平均AUC"]) for r in norm
                                if r["情形"] == "steady" and r["算法与配置"] == "sac/auto"))
    anchor = np.mean(anchors) if len(anchors) == len(tables) else None
    patterns = ("drift_mean", *DRIFTS)
    for algo, standard in BASELINES.items():
        default = algo+"/"+standard
        if default not in common:
            continue
        methods = sorted(k for k in common if k.startswith(algo+"/"))
        control = [k for k in methods if modes[k] in ("constant_target", "fixed")]
        feedback = [k for k in methods if modes[k] not in CONTROLS]
        check(feedback and control, algo)

        def scores(k, p="drift_mean"):
            return np.array([table[k][p] for table in tables.values()])

        best = max(feedback, key=lambda k: scores(k).mean())
        strongest = max(control, key=lambda k: scores(k).mean())
        for key in sorted(methods, key=lambda k: -scores(k).mean()):
            values = scores(key)
            averages.append({"算法": algo, "配置": key, "类别": modes[key], "平均AUC": values.mean(),
                             **{name: v for name, v in zip(names.values(), values, strict=True)},
                             **{p: scores(key, p).mean() for p in DRIFTS}})
        for pattern in patterns:
            x, y, z = (scores(k, pattern) for k in (best, default, strongest))
            a, b, c = (u.mean() for u in (x, y, z))
            unified.append({"算法": algo, "漂移": pattern, "调度": best, "常规对照": default,
                            "最强共用对照": strongest, "调度AUC": a, "常规对照AUC": b, "最强共用对照AUC": c,
                            "相对常规对照提高百分比": delta_pct(a, b), "相对最强共用对照提高百分比": delta_pct(a, c),
                            "调度nAUC": a/anchor if anchor else "", "常规对照nAUC": b/anchor if anchor else "",
                            "最强共用对照nAUC": c/anchor if anchor else "",
                            "超过常规对照的任务数量": int((x>y).sum()), "超过最强共用对照的任务数量": int((x>z).sum()),
                            "任务数量": len(x), "调度候选数量": len(feedback), "对照候选数量": len(control)})
        for study, task in names.items():
            row = by_task[study][algo]
            tuned.append({"任务": task, **row})
            key = groups[study]["mujoco"][algo]
            check(key in feedback, key)
            for pattern in patterns:
                val = tables[study]
                a, b, c = (val[k][pattern] for k in (key, default, row["最强对照"]))
                transfer.append({"任务": task, "算法": algo, "漂移": pattern, "迁移调度": key,
                                 "常规对照": default, "任务内最强对照": row["最强对照"],
                                 "调度AUC": a, "常规对照AUC": b, "任务内最强对照AUC": c,
                                 "相对常规对照提高百分比": delta_pct(a, b),
                                 "相对任务内最强对照提高百分比": delta_pct(a, c)})
    if unified:
        sensitivity(names, output, unified)
        aggregate(tables, names, modes, by_task, anchor, output)
        if anchor is not None:
            conditions(tables, names, by_task, groups, output, unified, anchor, modes)
        save_csv(output/"跨任务共用调度参数.csv", unified)
        save_csv(output/"跨任务候选排名.csv", averages)
        save_csv(output/"各任务分别调参.csv", tuned)
        save_csv(output/"固定参数迁移.csv", transfer)


def reference_for(method, catalog, algo, modes):
    record = catalog[method]
    rule = record["rule"]
    source = rule["base"] if rule.get("initial_coef") is None else rule["initial_coef"]
    matched = []
    for key, other in catalog.items():
        if not key.startswith(algo+"/") or key not in modes:
            continue
        ref = other["rule"]
        if rule["mode"] == "auto" and modes[key] == "constant_target":
            if (ref["base"] == source and record["temperature_lr"] == other["temperature_lr"]
                    and record["entropy_per_action"] == other["entropy_per_action"]):
                matched.append(key)
        if rule["mode"] == "relative" and modes[key] == "fixed" and ref["base"] == source:
            matched.append(key)
        if rule["mode"] == "adaptive" and modes[key] == "time_decay":
            if all(rule.get(k, 1.) == ref.get(k, 1.) for k in ("base", "floor", "cap", "decay", "decay_power")):
                matched.append(key)
    check(len(matched) <= 1, (method, matched))
    return next(iter(matched), None)


def matched_scores(title, task, algo, method, ref, data, before, steady, seeds):
    def values(k):
        return {(r["pattern"], r["seed"]): float(r["auc"]) for r in seeds
                if r["method"] == k and r["pattern"] in DRIFTS}

    x, y = [data[m]["drift_mean"] for m in (method, ref)]
    prefix = [r for r in before if r["调度"] == method and r["参照"] == ref]
    initial = [r for r in steady if r["调度"] == method and r["参照"] == ref]
    check(len(initial) <= 1, (method, ref))
    if prefix:
        check(sorted(r["漂移"] for r in prefix) == sorted(DRIFTS), method)
    a, b = values(method), values(ref)
    check(a.keys() == b.keys(), method)
    np.testing.assert_allclose([x, y], [np.mean(list(v.values())) for v in (a, b)], rtol=1.e-12)
    return {"选参方式": title, "任务": task, "算法": algo, "调度": method, "关闭反馈": ref,
            "调度AUC": x, "关闭反馈AUC": y, "增加AUC": x-y, "提高百分比": delta_pct(x, y),
            "配对胜出": sum(a[k] > b[k] for k in a), "总配对数": len(a),
            "反馈前更新次数": prefix[0]["启用反馈前更新次数"] if prefix else 0,
            "启用前核对回合数": sum(int(r["核对回合数"]) for r in prefix),
            "启用前回合回报最大差值": max((float(r["启用前回合回报最大差值"]) for r in prefix), default=""),
            "启用前熵系数最大差值": max((float(r["启用前熵系数最大差值"]) for r in prefix), default=""),
            "稳态启用前核对回合数": sum(int(r["核对回合数"]) for r in initial),
            "稳态启用前回合回报最大差值": initial[0]["启用前回合回报最大差值"] if initial else "",
            "稳态启用前熵系数最大差值": initial[0]["启用前熵系数最大差值"] if initial else ""}


def save_rules(groups, output):
    shared = read(output/"跨任务共用调度参数.csv")
    balanced = read(output/"四种漂移共同筛选.csv")
    featured = read(output/"主表增幅和参数.csv")
    result = {}
    for group, cfg in groups.items():
        catalog, task = catalog_for(cfg)
        rows = read(output/group/"各算法固定一组调度参数.csv")
        result[group] = {r["算法"]: catalog[r["调度配置"]] for r in rows}
        if "sac/fast_late" in catalog and task == "HalfCheetah-v4":
            result["fast_late"] = {"sac": catalog["sac/fast_late"]}
        if cfg.get("mujoco"):
            if "shared" not in result:
                result["shared"] = {r["算法"]: catalog[r["调度"]] for r in shared if r["漂移"] == "drift_mean"}
            result["balanced_"+group] = {r["算法"]: catalog[r[task]] for r in balanced if r["漂移"] == "drift_mean"}
            result["main_"+group] = {r["算法"]: catalog[r[task]] for r in featured if r["环境"] == "drift_mean"}
    (output/"entropy_rules.json").write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")


def ablations(groups, output, tables, modes):
    chosen = read(output/"主表增幅和参数.csv")
    rows = []
    for group, data in tables.items():
        catalog, task = catalog_for(groups[group])
        before = read(output/group/"启用反馈前核对.csv")
        steady = read(output/group/"稳态启用反馈前核对.csv")
        cases = [("五种环境共同筛选", r["算法"], r[task]) for r in chosen if r["环境"] == "drift_mean"]
        cases.append(("三个任务共用延迟反馈", "sac", "sac/shift_mid_blend"))
        seeds = read(output/group/"paired_seeds.csv")
        for title, algo, method in cases:
            ref = reference_for(method, catalog, algo, modes)
            if ref is None:
                check(not groups[group].get("complete_controls", False), (group, method))
                print("待补充消融", group, method)
                continue
            rows.append(matched_scores(title, task, algo, method, ref, data, before, steady, seeds))
    save_csv(output/"反馈消融.csv", rows)


def suite(groups, output):
    tables, names, modes = collect(groups, output)
    if len(tables) > 1:
        settings = [groups[k]["mujoco"] for k in names]
        check(all(v == settings[0] for v in settings), settings)
        profile(tables, names, modes, output, groups)
        main = {r["算法"]: r for r in read(output/"主表增幅和参数.csv") if r["环境"] == "drift_mean"}
        summarize(tables, names, modes, main, output)
        save_rules(groups, output)
        ablations(groups, output, tables, modes)


if __name__ == "__main__":
    suite(load(Path("studies.json")), Path("results"))
