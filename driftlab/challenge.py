import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, audit, check, delta_pct, identity, load, save_csv
from confirm import LOCK, NAMES, match, read
from frequency import GROUPS, PROFILES, comparisons
from reference.config import make_run
from reference.drift import DriftSchedule
from suite import catalog_for, reference_for


ROLES = ("常规对照", "逐任务调优对照", "共用调优对照", "联合筛选AES", "共用AES", "联合筛选关闭反馈", "共用关闭反馈")


def unseen(root, group, algo):
    suffix = NAMES[group]+"_"+algo
    key = "unseen_"+suffix
    freq = load(LOCK/("freq_"+suffix+".json"))
    primary, shared = [freq["profiles"][p] for p in PROFILES]
    task = freq["config"]["task"]
    best, = [r for r in read(root/"事后联合筛选"/"全部组合.csv")
             if r["算法"] == algo and r["排名"] == "1"]
    method = best[task]
    selection = load(root/"entropy_rules.json")
    check(method == selection["joint_"+group][algo]["method"], task)
    catalog, label = catalog_for(load(Path("studies.json"))[group])
    check(task == label and shared["AES"] == selection["full_shared"][algo]["method"], task)
    ranking = read(root/group/"ranking.csv")
    modes = {r["method"]: r["controller"] for r in ranking}
    if method == shared["AES"]:
        paired = shared["关闭反馈"]
    else:
        paired = reference_for(method, catalog, algo, modes)
    check(paired and catalog[method]["rule"].get("initial_coef") is None, method)
    methods = dict(zip(ROLES, (primary["常规对照"], primary["调优对照"], shared["调优对照"],
                               method, shared["AES"], paired, shared["关闭反馈"]), strict=True))
    labels = list(dict.fromkeys(k.split("/")[1] for k in methods.values()))
    cfg = dict(freq["config"], name=key, seeds=[17], drift_seed=17, segments=6, labels=labels)
    sources = {r["method"]: r["run"] for r in ranking}
    sources.update(freq["origins"])
    origins = {k: sources[k] for k in methods.values()}
    signatures = {}
    for k, origin in origins.items():
        meta = load(Path("runs")/origin/"manifest.json")
        check(17 not in meta["config"]["seeds"], k)
        row = next(r for r in meta["rows"] if algo+"/"+r["rule"]["name"] == k)
        entry = dict(row, seed=17, pattern=DRIFTS[0])
        signatures[k] = identity(cfg, entry)
        standard = dict(meta["config"], segments=6, drift_seed=17, task=task)
        check(signatures[k] == identity(standard, entry), k)
    return {"group": group, "config": cfg, "methods": methods, "origins": origins,
            "signatures": signatures, "unseen": True}


def freeze():
    root = Path("results")
    entries = [unseen(root, g, a) for g in GROUPS for a in BASELINES]
    for item in entries:
        key = item["config"]["name"]
        check(not (LOCK/(key+".json")).exists() and not (Path("runs")/key).exists(), key)
    for item in entries:
        key = item["config"]["name"]
        with (LOCK/(key+".json")).open("x", encoding="utf-8") as f:
            json.dump(item, f, indent=2, ensure_ascii=False)
        print(key, *item["config"]["labels"])


def samples(item, checks=None):
    cfg = item["config"]
    path = Path("runs")/cfg["name"]
    meta = load(path/"manifest.json")
    check(cfg == meta["config"], path)
    match(item, meta["rows"])
    events = [json.loads(s) for s in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    np.testing.assert_array_equal([e["step"] for e in events], np.arange(0, 150001, 5000))
    for p in DRIFTS:
        source = make_run(cfg["task"], cfg["algo"], p, "aes", 17)
        model = replace(source, task=replace(source.task, steps=150000),
                        drift=replace(source.drift, seed=17, segments=6))
        schedule = DriftSchedule(model)
        np.testing.assert_allclose([e["drift"][p] for e in events],
                                   [schedule.at(e["step"]) for e in events], rtol=1.e-12, atol=1.e-12)
    rows, _ = audit(path)
    values = {(cfg["algo"]+"/"+r["label"], r["pattern"]): r["auc"] for r in rows}
    if checks is not None:
        # 比较同一批次内延迟启用反馈的策略与其对应对照，逐回合核对第一段和开启前的时间点。
        methods = item["methods"]
        for name, off in zip(ROLES[3:5], ROLES[5:], strict=True):
            current = methods[name].split("/")[1]
            peer = methods[off].split("/")[1]
            rule = next(r["rule"] for r in meta["rows"] if r["rule"]["name"] == current)
            limit = rule.get("adapt_after", 0)
            for p in DRIFTS:
                left, right = [next(r["row"] for r in rows if r["label"] == k and r["pattern"] == p)
                               for k in (current, peer)]
                before = [e for e in events if e["updates"] <= limit]
                if limit:
                    np.testing.assert_array_equal([e["controller"][left][0] for e in before],
                                                  [e["controller"][right][0] for e in before])
                np.testing.assert_array_equal([e["returns"][left] for e in before],
                                              [e["returns"][right] for e in before])
                np.testing.assert_array_equal([e["lengths"][left] for e in before],
                                              [e["lengths"][right] for e in before])
                checks.append({"训练目录": "runs/"+cfg["name"], "任务": cfg["task"], "算法": cfg["algo"],
                               "环境": p, "方案": name, "调度": methods[name], "关闭反馈": methods[off],
                               "开启前更新次数": limit, "最后核对步数": before[-1]["step"],
                               "核对回合数": len(before)*cfg["episodes"], "回报和长度完全相同": True,
                               "策略编号": left, "对照编号": right})
    return np.array([[values[item["methods"][h], p] for p in DRIFTS] for h in ROLES])


def compare(v):
    result = dict(zip(ROLES, v, strict=True))
    for name, off in zip(ROLES[3:5], ROLES[5:], strict=True):
        for ref in (*ROLES[:3], off):
            result[name+"相对"+ref+"提高百分比"] = delta_pct(result[name], result[ref])
    return result


def publish_unseen(root):
    target = root/"六段独立验证"
    target.mkdir(exist_ok=True)
    detail, summary, controls, checks = [], [], [], []
    paths = sorted(LOCK.glob("unseen_*.json"))
    check(len(paths) == len(GROUPS)*len(BASELINES), LOCK)
    for algo in BASELINES:
        matrices = []
        for g in GROUPS:
            key = "unseen_"+NAMES[g]+"_"+algo
            item = load(LOCK/(key+".json"))
            check(item == unseen(root, g, algo), key)
            v = samples(item, checks)
            matrices.append(v)
            info = {"任务": item["config"]["task"], "算法": algo, "训练目录": "runs/"+key}
            controls.append({**info, **item["methods"]})
            for i, p in enumerate((*DRIFTS, "drift_mean")):
                scores = v[:, i] if p in DRIFTS else v.mean(1)
                detail.append({**info, "环境": p, **compare(scores)})
        array = np.stack(matrices)
        for i, p in enumerate((*DRIFTS, "drift_mean")):
            v = array[:, :, i] if p in DRIFTS else array.mean(2)
            summary.append({"算法": algo, "环境": p, **compare(v.mean(0)),
                            "联合筛选超过逐任务调优的任务数": int((v[:, 3]>v[:, 1]).sum()),
                            "共用参数超过共用调优的任务数": int((v[:, 4]>v[:, 2]).sum())})
    save_csv(target/"参数和训练目录.csv", controls)
    save_csv(target/"逐任务AUC.csv", detail)
    save_csv(target/"AUC主表.csv", summary)
    save_csv(target/"反馈启用前核对.csv", checks)
    aggregate_shared(root, summary)


def aggregate_shared(root, summary):
    # 每个留出种子只占一半。种子 42 的两种频率在该种子内等权平均。
    rows = read(root/"独立种子"/"两种频率AUC.csv")
    first = {(r["算法"], r["环境"]): r for r in rows if r["选参方式"] == "跨任务共用参数" and
             r["积分方式"] == "原始间隔" and r["漂移频率"] == "两种频率等权平均"}
    check(len(first) == len(summary) == 20, root)
    output = []
    for r in summary:
        a = first[r["算法"], r["环境"]]
        x = np.array([float(a[k+"平均AUC"]) for k in ("常规对照", "调优对照", "AES", "关闭反馈")])
        y = np.array([r[h] for h in ("常规对照", "共用调优对照", "共用AES", "共用关闭反馈")])
        output.append({"算法": r["算法"], "环境": r["环境"], "种子42两种频率平均": x[2],
                       "种子17六段": y[2], **comparisons(.5*(x+y))})
    save_csv(root/"共用参数留出种子等权AUC.csv", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    freeze()
