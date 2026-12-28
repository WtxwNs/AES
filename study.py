import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, analyze, audit, check, controller_type, delta_pct, load, save_csv
from compare import combine
from confirm import LOCK, publish, publish_common
from driftlab.challenge import publish_unseen
from driftlab.family import extended
from driftlab.goal import report_goal
from driftlab.joint import publish_joint
from driftlab.paired import publish_paired
from driftlab.summary import best_per_condition, compare_switches, overview as auc_overview
from driftlab.transfer import export as export_choices, publish_transfer
from driftlab.validation import publish_heldout
from frequency import publish_frequency
from suite import suite


def validate_files(folder, records, require_weights):
    cert = load(records / (folder.name+".json"))
    check(cert["run"] == folder.name and cert["lengths_equal"], folder)
    meta = load(folder/"manifest.json")
    check(cert["episodes"] == len(meta["rows"])*meta["config"]["episodes"], folder)
    keep = (folder/"final.pt").is_file()
    check(keep or not require_weights, folder)
    for name in ("manifest.json", "summary.json", "curve.jsonl", "final.pt"):
        if name == "final.pt" and not keep:
            continue
        with (folder/name).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        check(sha == cert["sha256"][name], folder/name)
    return {"run": folder.name, "gpu": meta["runtime"]["gpu"], "checkpoint_present": keep,
            "models": len(meta["rows"]), "episodes_verified": cert["episodes"],
            "max_return_error": cert["max_return_error"], "updates": cert["updates"]}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize(cfg, target):
    folder = Path("runs")/cfg["anchor"]
    meta = load(folder/"manifest.json")
    steady = meta["config"]
    check(steady["patterns"] == ["steady"] and steady["algo"] == "sac", folder)
    check("auto" in steady["labels"], folder)
    toy = steady["task"] == "NonStationaryMultiGoal-v0"
    labels, sources = {}, {}
    keys = ("task", "steps", "seeds", "every", "episodes", "drift_seed")
    shared = {}
    for name in cfg["runs"]+[item for batch in cfg.get("joint", []) for item in batch]:
        run = load(Path("runs")/name/"manifest.json")["config"]
        check(all(steady[k] == run[k] for k in keys), name)
        check(run.get("segments", 5) == 5, name)
        shared[run["algo"]] = {"segments": 5, **run}
    for name in [cfg["anchor"]]+cfg.get("stationary", []):
        folder = Path("runs")/name
        run = load(folder/"manifest.json")["config"]
        check(run["patterns"] == ["steady"], folder)
        reference = shared[run["algo"]]
        for k, v in run.items():
            if k not in ("name", "control", "labels", "patterns", "workers"):
                check(reference[k] == v, (name, k))
        for event in events_in(name):
            check(event["drift"] == {"steady": ([0., 0.] if toy else [1., 1.])}, folder)
        _, rows = audit(folder)
        for r in rows:
            if r["pattern"] != "steady":
                continue
            key = run["algo"]+"/"+r["label"]
            check(key not in labels, key)
            labels[key] = r["auc"]
            sources[key] = name
    anchor = labels["sac/auto"]
    if toy:
        # MultiGoal 的回报为负，保留积分方向，避免除以负值造成顺序倒置。
        check(anchor < 0, anchor)
        scores = {(k, "steady"): v for k, v in labels.items()}
        scores.update({(r["method"], r["pattern"]): float(r["auc"]) for r in read_rows(target/"ranking.csv")})
        write_conditions(cfg, target, scores, [("AUC", 1.)])
        save_csv(target/"稳态原始AUC.csv", [{"算法与配置": k, "平均AUC": v, "实验目录": sources[k]}
                                        for k, v in labels.items()])
        return
    check(anchor > 0, anchor)
    values = [{"情形": "steady", "算法与配置": k, "平均AUC": v,
               "稳态SAC平均AUC": anchor, "nAUC": v/anchor, "实验目录": sources[k]}
              for k, v in labels.items()]
    for r in read_rows(target/"ranking.csv"):
        values.append({"情形": r["pattern"], "算法与配置": r["method"], "平均AUC": float(r["auc"]),
                       "稳态SAC平均AUC": anchor, "nAUC": float(r["auc"])/anchor, "实验目录": r["run"]})
    save_csv(target/"稳态归一化AUC.csv", values)
    display = []
    for r in read_rows(target/"固定参数分漂移结果.csv"):
        display.append({
            "算法": r["算法"], "漂移": r["漂移"], "调度": r["调度"], "常规对照": r["常规对照"],
            "最强对照": r["最强对照"], "调度nAUC": float(r["调度AUC均值"])/anchor,
            "常规对照nAUC": float(r["常规对照AUC均值"])/anchor,
            "最强对照nAUC": float(r["最强对照AUC均值"])/anchor, "稳态SAC平均AUC": anchor,
        })
    save_csv(target/"固定参数归一化AUC.csv", display)
    lookup = {(r["算法与配置"], r["情形"]): r["平均AUC"] for r in values}
    write_conditions(cfg, target, lookup, [("AUC", 1.), ("nAUC", anchor)])


def write_conditions(cfg, target, lookup, factors):
    for measure, factor in factors:
        complete = []
        for row in read_rows(target/"各算法固定一组调度参数.csv"):
            for role in ("常规对照", "最强对照", "调度配置"):
                key = row[role]
                if cfg.get("complete_steady", False):
                    check((key, "steady") in lookup, "缺少稳态实验 "+key)
                cols = {"算法": row["算法"], "类别": role, "配置": key, "指标": measure}
                for p in ("steady", *DRIFTS, "drift_mean"):
                    cols[p] = lookup[key, p]/factor if (key, p) in lookup else ""
                complete.append(cols)
        save_csv(target/("五种环境条件"+measure+".csv"), complete)


def experiments(cfg):
    names = cfg["runs"]+([cfg["anchor"]] if "anchor" in cfg else [])+cfg.get("focused", [])
    names += cfg.get("stationary", [])
    return list(dict.fromkeys(names+[item for batch in cfg.get("joint", []) for item in batch]))


def events_in(name):
    path = Path("runs")/name/"curve.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_activation(cfg, target):
    peers, delayed, batches = {}, [], {}
    for name in experiments(cfg):
        data = load(Path("runs")/name/"manifest.json")
        conf = data["config"]
        algo = conf["algo"]
        groups = {}
        for i, row in enumerate(data["rows"]):
            r = row["rule"]
            if r.get("terminal_gain", 0.) > 0.:
                if conf["task"] != "HalfCheetah-v4":
                    continue
                if name not in batches:
                    batches[name] = events_in(name)
                column = data["controller_columns"].index("terminal_rate")
                check(all(e["controller"][i][column] == 0. for e in batches[name]), (name, i))
            if controller_type(r) not in ("constant_target", "fixed") and r.get("adapt_after", 0) == 0:
                continue
            start = r["initial_coef"] if r.get("initial_coef") is not None else r["base"]
            scale = (algo, row["pattern"], start)
            if r["mode"] == "auto":
                scale += (r.get("initial_entropy", -1.), r.get("final_entropy", -1.),
                          conf["alpha_lr"]*r.get("lr_factor", 1.))
            groups.setdefault((scale, algo+"/"+r["name"], r.get("adapt_after", 0)), {})[row["seed"]] = i
        for (scale, key, after), indices in groups.items():
            if after > 0:
                delayed.append((scale, key, after, name, indices))
            else:
                check(scale not in peers, scale)
                peers[scale] = (key, name, indices)
    rows = []
    for scale, key, after, name, indices in delayed:
        if scale not in peers:
            continue
        peer, other, paired = peers[scale]
        check(indices.keys() == paired.keys(), key)
        for item in (name, other):
            if item not in batches:
                batches[item] = events_in(item)
        errs, weights, counts, ends = [], [], [], []
        for e, f in zip(batches[name], batches[other], strict=True):
            check((e["step"], e["updates"]) == (f["step"], f["updates"]), key)
            if e["updates"] > after:
                break
            ends.append(e["step"])
            for seed, ix in indices.items():
                j = paired[seed]
                counts.append(len(e["returns"][ix]))
                errs.append(np.max(np.abs(np.array(e["returns"][ix])-f["returns"][j])))
                weights.append(abs(e["controller"][ix][0]-f["controller"][j][0]))
        rows.append({"调度": key, "参照": peer, "漂移": scale[1], "启用反馈前更新次数": after,
                     "启用前已评估次数": len(ends), "最后核对步数": ends[-1], "核对回合数": sum(counts),
                     "启用前回合回报最大差值": max(errs), "启用前熵系数最大差值": max(weights),
                     "调度实验目录": name, "参照实验目录": other})
    for steady, filename in ((False, "启用反馈前核对.csv"), (True, "稳态启用反馈前核对.csv")):
        selected = [r for r in rows if (r["漂移"] == "steady") == steady]
        if selected:
            save_csv(target/filename, selected)


def focus(cfg, target):
    main = read_rows(target/"ranking.csv")
    method_run = {r["method"]: r["run"] for r in main}
    origins = {(r["method"], r["pattern"]): r["run"] for r in main}
    values = {(r["method"], r["pattern"]): (r["controller"], float(r["auc"]))
              for r in main if r["pattern"] in DRIFTS}
    seeds = {(r["method"], r["pattern"], int(r["seed"])): float(r["auc"])
             for r in read_rows(target/"paired_seeds.csv") if r["pattern"] in DRIFTS}
    choices = []
    for name in cfg["focused"]:
        folder = Path("runs")/name
        meta = load(folder/"manifest.json")
        config = meta["config"]
        algo = config["algo"]
        reference = method_run[algo+"/"+BASELINES[algo]]
        origin = load(Path("runs")/reference/"manifest.json")["config"]
        for k, value in config.items():
            if k not in ("name", "labels", "patterns", "workers", "control"):
                check(origin[k] == value, (name, k))
        events, original = events_in(name), events_in(reference)
        parts, _ = audit(folder)
        for pattern in config["patterns"]:
            check(pattern in DRIFTS, pattern)
            for a, b in zip(events, original, strict=True):
                check(a["step"] == b["step"] and a["drift"][pattern] == b["drift"][pattern], name)
            for i, seed in enumerate(config["seeds"]):
                j = (origin["patterns"].index(pattern)*len(origin["seeds"])+i)*len(origin["labels"])
                current = next(r["row"] for r in parts if r["pattern"] == pattern and r["seed"] == seed)
                np.testing.assert_allclose(events[0]["returns"][current], original[0]["returns"][j],
                                           rtol=1.e-7, atol=1.e-5)
            for label in config["labels"]:
                key = algo+"/"+label
                selected = [r for r in parts if r["pattern"] == pattern and r["label"] == label]
                mode = selected[0]["mode"]
                mean = np.mean([r["auc"] for r in selected])
                if (key, pattern) in values:
                    check(mode == values[key, pattern][0], key)
                    np.testing.assert_allclose(mean, values[key, pattern][1], atol=1.e-6, rtol=1.e-12)
                values[key, pattern] = mode, mean
                method_run[key] = name
                origins[key, pattern] = name
                for r in selected:
                    seeds[key, pattern, r["seed"]] = r["auc"]
                choices.append({"算法": algo, "漂移": pattern, "配置": key, "类别": mode,
                                "平均AUC": mean, "实验目录": name})
    records = []
    for algo, default in BASELINES.items():
        base = algo+"/"+default
        if base not in method_run:
            continue
        for p in DRIFTS:
            methods = {k: pair for (k, pattern), pair in values.items()
                       if pattern == p and k.startswith(algo+"/")}
            controls = [k for k, (m, _) in methods.items() if m in ("constant_target", "fixed")]
            schedules = [k for k, (m, _) in methods.items() if m not in
                         ("constant_target", "fixed", "time_decay", "time_target")]
            w = max(schedules, key=lambda k: methods[k][1])
            c = max(controls, key=lambda k: methods[k][1])
            wa, ca, ba = methods[w][1], methods[c][1], methods[base][1]
            ids = sorted(s for k, pattern, s in seeds if k == c and pattern == p)
            records.append({
                "算法": algo, "漂移": p, "选定调度": w, "实验目录": origins[w, p], "调度平均AUC": wa,
                "常规对照": base, "常规对照平均AUC": ba, "相对常规对照提高百分比": delta_pct(wa, ba),
                "选定对照": c, "选定对照平均AUC": ca, "相对选定对照提高百分比": delta_pct(wa, ca),
                "相对选定对照增加AUC": wa-ca, "胜出种子数量": sum(seeds[w, p, s] > seeds[c, p, s] for s in ids),
                "种子数量": len(ids), "参与筛选的调度数量": len(schedules), "参与筛选的对照数量": len(controls),
            })
    save_csv(target/"补充实验候选.csv", choices)
    save_csv(target/"专项调参后按漂移分别筛选.csv", records)


def trace_records(groups, out, expanded=False):
    target = out/"五任务" if expanded else out
    names = {n for cfg in groups.values() if cfg.get("mujoco") or (expanded and cfg.get("additional"))
             for n in experiments(cfg)}
    samples = {}
    for item in read_rows(out/"by_seed.csv"):
        if item["run"] in names:
            k = item["task"], item["algorithm"]+"/"+item["label"], item["pattern"]
            samples.setdefault(k, []).append(item)
    selected = [r for r in read_rows(target/"主表逐任务.csv") if r["环境"] != "drift_mean"]
    sources, curves, logs = [], [], {}
    for r in selected:
        for role in ("常规对照", "调优对照", "AES"):
            rows = sorted(samples[r["任务"], r[role], r["环境"]], key=lambda s: int(s["seed"]))
            metadata = {"任务": r["任务"], "算法": r["算法"], "方法": role, "配置": r[role], "环境": r["环境"]}
            check(len({item["seed"] for item in rows}) == len(rows), metadata)
            returns, alphas = [], []
            for item in rows:
                name, row = item["run"], int(item["row"])
                if name not in logs:
                    logs[name] = events_in(name)
                events = logs[name]
                steps = [e["step"] for e in events]
                returns.append([np.mean(e["returns"][row]) for e in events])
                alphas.append([e["controller"][row][0] for e in events])
                sources.append({**metadata, "种子": item["seed"], "AUC": item["auc"],
                                "训练平均熵系数": item["alpha_mean"], "目录": "runs/"+name,
                                "策略编号从零开始": row, "训练配置摘要": item["training_id"]})
            avg = np.mean(returns, axis=0)
            total = np.cumsum(np.r_[0., .5*(avg[1:]+avg[:-1])*np.diff(steps)])
            np.testing.assert_allclose(total[-1], float(r[role+"平均AUC"]), rtol=1.e-11, atol=1.e-6)
            for i, t in enumerate(steps):
                curves.append({**metadata, "交互步数": t, "评估平均回报": avg[i], "累计AUC": total[i],
                               "评估时平均熵系数": np.mean([a[i] for a in alphas]), "种子数量": len(rows)})
    save_csv(target/"主表原始记录索引.csv", sources)
    save_csv(target/"主表评估曲线.csv", curves)


def generate(groups, out, require_weights, studies_only, selection_only=False):
    primary = [] if selection_only else [p.stem for p in sorted(LOCK.glob("check_*.json"))]
    common = [] if selection_only else [p.stem for p in sorted(LOCK.glob("common_*.json"))]
    frequent = [] if selection_only else [p.stem for p in sorted(LOCK.glob("freq_*.json"))]
    paired = [] if selection_only else [p.stem for p in sorted(LOCK.glob("paired_*.json"))]
    supplement = [] if selection_only else [p.stem for tag in ("peak", "dense")
                                           for p in sorted(LOCK.glob(tag+"_*.json"))]
    unseen = [] if selection_only else [p.stem for p in sorted(LOCK.glob("unseen_*.json"))]
    extra = primary+common+frequent+paired+supplement+unseen
    if studies_only:
        names = {name for cfg in groups.values() for name in experiments(cfg)}
        paths = sorted(Path("runs")/name for name in names.union(extra))
    else:
        paths = sorted(d for d in Path("runs").iterdir() if d.is_dir())
    analyze(paths, out, False)
    overview = load(out/"audit.json")
    check(overview["unique_training_ids"] == overview["runs"], "存在重复训练配置")
    verified = []
    for study, cfg in groups.items():
        for name in experiments(cfg):
            verification = validate_files(Path("runs")/name, Path("results/verified"), require_weights)
            verified.append({"study": study, **verification})
        combine(cfg["runs"]+cfg.get("joint", []), cfg["primary"], out/study)
        check_activation(cfg, out/study)
        if "anchor" in cfg:
            normalize(cfg, out/study)
        if cfg.get("focused"):
            focus(cfg, out/study)
    suite(groups, out)
    trace_records(groups, out)
    if sum(bool(cfg.get("additional")) for cfg in groups.values()) == 2:
        extended(groups, out)
        trace_records(groups, out, expanded=True)
        best_per_condition(out)
        compare_switches(out)
        if len(list(LOCK.glob("freq_*.json"))) == 20:
            export_choices(out, groups)
    if "multigoal_60k" in groups:
        report_goal(groups, out)
    if extra:
        publish(out)
        if common:
            publish_common(out)
        if frequent:
            publish_frequency(out)
            if paired:
                publish_paired(out)
            if supplement:
                publish_transfer(out)
                publish_joint(out, groups)
            if unseen:
                publish_unseen(out)
                publish_heldout(out)
            auc_overview(out)
        for name in extra:
            verification = validate_files(Path("runs")/name, Path("results/verified"), require_weights)
            group = {"check": "independent_seed", "common": "shared_seed", "freq": "frequency",
                     "paired": "paired_control", "peak": "extra_seed", "dense": "extra_frequency",
                     "unseen": "unseen_seed"}[name.split("_")[0]]
            verified.append({"study": group, **verification})
    save_csv(out/"verified.csv", verified)
    info = {
        "studies": len(groups), "verified_batches": len(verified),
        "verified_models": sum(r["models"] for r in verified),
        "episodes_verified": sum(r["episodes_verified"] for r in verified),
        "max_return_error": max(r["max_return_error"] for r in verified),
        "checkpoints_present": sum(r["checkpoint_present"] for r in verified),
        "confirmation_batches": len(primary), "shared_batches": len(common), "frequency_batches": len(frequent),
        "paired_control_batches": len(paired),
        "extra_selection_batches": len(supplement),
        "unseen_batches": len(unseen),
    }
    (out/"verification.json").write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--require-weights", action="store_true")
    parser.add_argument("--studies-only", action="store_true")
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    generate(load(Path("studies.json")), args.output, args.require_weights,
             args.studies_only or args.selection_only, args.selection_only)
