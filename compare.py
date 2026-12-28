import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, TIME_ONLY, audit, check, delta_pct, load, save_csv


def batch_for(name):
    folder = Path("runs")/name
    samples, _ = audit(folder)
    meta = load(folder/"manifest.json")
    cfg = meta["config"]
    events = [json.loads(line) for line in (folder/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = {(r["pattern"], r["seed"], r["label"]): r for r in samples}
    return cfg, events, scores


def data_for(name):
    if isinstance(name, str):
        cfg, events, scores = batch_for(name)
        check(set(cfg["patterns"]) == set(DRIFTS), name)
        return cfg, events, scores
    # 专项试验和补充试验使用互不重叠的漂移类型，合并时仅保留完整覆盖四类的配置。
    batches = [batch_for(part) for part in name]
    cfg = batches[0][0].copy()
    labels = [k for k in cfg["labels"] if all(k in c["labels"] for c, _, _ in batches)]
    patterns = [p for c, _, _ in batches for p in c["patterns"]]
    check(labels and sorted(patterns) == sorted(DRIFTS), name)
    merged, scores, origins, rules = [], {}, {}, {}
    for c, events, samples in batches:
        for k in cfg:
            if k not in ("name", "patterns", "labels", "control", "workers"):
                check(c[k] == cfg[k], (name, k))
        rows = load(Path("runs")/c["name"]/"manifest.json")["rows"]
        for p in c["patterns"]:
            origins[p] = c["name"]
            for s in cfg["seeds"]:
                for k in labels:
                    sample = samples[p, s, k]
                    rule = rows[sample["row"]]["rule"]
                    check(rules.setdefault(k, rule) == rule, k)
                    scores[p, s, k] = {**sample, "row": len(scores)}
    for section in zip(*(e for _, e, _ in batches), strict=True):
        event = {"step": section[0]["step"], "drift": {}, "returns": [], "mean": [], "controller": []}
        for (c, _, samples), sub in zip(batches, section, strict=True):
            check(event["step"] == sub["step"], c["name"])
            event["drift"].update(sub["drift"])
            for p in c["patterns"]:
                for s in cfg["seeds"]:
                    for k in labels:
                        i = samples[p, s, k]["row"]
                        for item in ("returns", "mean", "controller"):
                            event[item].append(sub[item][i])
        merged.append(event)
    cfg.update(patterns=patterns, origins=origins, labels=labels, name=" + ".join(name), batches=name)
    return cfg, merged, scores


def certificate(name):
    cert = load(Path("results/initial")/(name+".json"))
    check(cert["run"] == name, name)
    for filename in ("manifest.json", "curve.jsonl"):
        digest = hashlib.sha256((Path("runs")/name/filename).read_bytes()).hexdigest()
        check(digest == cert["sha256"][filename], name)
    return cert


def initial_data(cfg):
    data = {"parameters_and_states": {}, "first_actions": {}}
    for name in cfg.get("batches", [cfg["name"]]):
        cert = certificate(name)
        for key in data:
            data[key].update(cert[key])
    return data


def snapshot_data(cfg):
    name = cfg["name"]
    path = Path("results/initial")/(name+".npz")
    cert = certificate(name)
    check(hashlib.sha256(path.read_bytes()).hexdigest() == cert["snapshot_sha256"], path)
    with np.load(path, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    keys = [f"{p}/{s}" for p in cfg["patterns"] for s in cfg["seeds"]]
    for i, key in enumerate(keys):
        digest = hashlib.sha256()
        for value in arrays.values():
            digest.update(value[i].tobytes())
        check(digest.hexdigest() == cert["parameters_and_states"][key], (name, key))
    return arrays


def compare_initial(cfg, peer, events, peer_events, *, inspect_ppo=False):
    name, ref = cfg["name"], peer["name"]
    seeds = cfg["seeds"]
    diffs, actions = [], []
    for p in DRIFTS:
        for i, seed in enumerate(seeds):
            idx = (cfg["patterns"].index(p)*len(seeds)+i)*len(cfg["labels"])
            j = (peer["patterns"].index(p)*len(seeds)+i)*len(peer["labels"])
            diff = np.array(events[0]["returns"][idx])-peer_events[0]["returns"][j]
            diffs.append(diff)
    max_error = float(np.abs(diffs).max())
    parameter_gap = ""
    if max_error > 1e-5 or inspect_ppo:
        # 不同并行规模可能使 GPU 矩阵乘法选择不同的归约顺序。
        # 此时额外核验初始权重、状态和首个动作，并保留实际的完整回报。
        a, b = initial_data(cfg), initial_data(peer)
        if inspect_ppo:
            check(cfg["algo"] == peer["algo"] == "ppo", name)
            check(cfg["seeds"] == peer["seeds"] and cfg["patterns"] == peer["patterns"], name)
            # 跨机器的正交初始化逐层比较，环境初始状态始终要求完全一致。
            x, y = snapshot_data(cfg), snapshot_data(peer)
            np.testing.assert_array_equal(x.pop("initial_observations"), y.pop("initial_observations"))
            check(x.keys() == y.keys(), name)
            parameter_gap = max(float(np.abs(x[k]-y[k]).max()) for k in x)
            check(parameter_gap < 1.e-5, (name, parameter_gap))
        else:
            check(a["parameters_and_states"] == b["parameters_and_states"], name)
            parameter_gap = 0.
        for k, first in a["first_actions"].items():
            d = np.asarray(first)-b["first_actions"][k]
            actions.append(np.abs(d).max())
        check(max(actions) < 1.e-4, (name, max(actions)))
    return {
        "run": name, "reference_run": ref, "algorithm": cfg["algo"],
        "max_initial_episode_return_gap": max_error,
        "initial_contribution_to_auc_difference": np.mean(diffs)*cfg["every"]*.5,
        "extra_parameter_check": bool(actions), "first_action_max_diff": max(actions) if actions else "",
        "initial_weight_max_diff": parameter_gap,
    }


def combine(names, primary, out):
    base, reference, _ = data_for(names[0])
    meta, scores, later, shifted, curves, initial, origins = {}, {}, {}, {}, [], [], {}
    seeds = base["seeds"]
    s = base["steps"]
    checks = ("task", "steps", "every", "episodes", "drift_seed", "seeds")
    carriers = {}
    for name in names:
        cfg, events, parts = data_for(name)
        algo = cfg["algo"]
        check(all(base[k] == cfg[k] for k in checks), name)
        check(all(e["step"] == r["step"] and e["drift"] == r["drift"]
                  for e, r in zip(events, reference, strict=True)), name)
        if algo not in carriers:
            carriers[algo] = cfg, events
        peer, peer_events = carriers[algo]
        shared = ("copies", "batch", "width", "warmup", "gamma", "tau", "actor_lr",
                  "critic_lr", "alpha_lr", "capacity", "reward_scale", "obs_scale",
                  "particles", "kernel", "rollout", "minibatches", "epochs", "ppo_log_std")
        for k in shared:
            check(cfg.get(k) == peer.get(k), f"{name} {k}")
        initial.append(compare_initial(cfg, peer, events, peer_events))
        for label in cfg["labels"]:
            key = f"{cfg['algo']}/{label}"
            check(key not in scores, key)
            rule = parts[DRIFTS[0], seeds[0], label]
            mode = rule["mode"]
            alpha_mean = np.mean([parts[p, seed, label]["alpha_mean"] for p in DRIFTS for seed in seeds])
            meta[key] = {"method": key, "controller": mode, "run": cfg["name"], "training_alpha_mean": alpha_mean}
            scores[key] = np.array([[parts[p, seed, label]["auc"] for seed in seeds] for p in DRIFTS])
            later[key] = scores[key].copy()
            shifted[key] = scores[key].copy()
            for p in DRIFTS:
                origins[key, p] = cfg.get("origins", {}).get(p, cfg["name"])
                indices = [parts[p, seed, label]["row"] for seed in seeds]
                first = np.array([e["mean"] for e in events[:2]])[:, indices].mean(0)
                later[key][DRIFTS.index(p)] -= first*cfg["every"]
                segment = np.array([e["mean"] for e in events if e["step"] <= s/5])[:, indices]
                shifted[key][DRIFTS.index(p)] -= (segment[1:]+segment[:-1]).sum(0)*cfg["every"]*.5
                for e in events:
                    means = np.array(e["mean"])[indices]
                    alpha = np.array(e["controller"])[indices, 0]
                    curves.append({**meta[key], "run": origins[key, p],
                                   "pattern": p, "step": e["step"], "mean": means.mean(),
                                   "sd": means.std(ddof=1), "mean_alpha": alpha.mean(),
                                   **{f"seed_{k}": x for k, x in zip(seeds, means, strict=True)}})
    check(primary in scores, primary)
    rows, paired, byseed = [], [], []
    order = sorted(scores, key=lambda k: -scores[k].mean())
    for pattern in ("drift_mean", *DRIFTS):
        def by_pattern(key):
            if pattern == "drift_mean":
                return scores[key].mean(axis=0)
            return scores[key][DRIFTS.index(pattern)]

        method = by_pattern(primary)
        for rank, key in enumerate(sorted(order, key=lambda k: -by_pattern(k).mean()), 1):
            ctrl = by_pattern(key)
            diff = method-ctrl
            info = {**meta[key], "run": origins.get((key, pattern), meta[key]["run"])}
            rows.append({"pattern": pattern, "rank": rank, **info,
                         "auc": ctrl.mean(), "auc_per_step": ctrl.mean()/s,
                         "auc_sd": ctrl.std(ddof=1), "auc_per_step_sd": ctrl.std(ddof=1)/s,
                         "primary": primary, "primary_minus_method": diff.mean(),
                         "primary_pct_over_method": delta_pct(method.mean(), ctrl.mean()),
                         "primary_wins": int((diff>0).sum()), "n": len(seeds)})
            byseed.extend({"pattern": pattern, **info, "seed": seed, "auc": c,
                           "auc_per_step": c/s, "primary": primary, "delta_auc": m-c,
                           "delta_per_step": (m-c)/s}
                          for seed, m, c in zip(seeds, method, ctrl, strict=True))
    for key in order:
        if key == primary:
            continue
        diff = scores[primary]-scores[key]
        paired.append({"primary": primary, **meta[key], "primary_auc": scores[primary].mean(),
                       "control_auc": scores[key].mean(), "diff_auc": diff.mean(),
                       "diff_auc_per_step": diff.mean()/s,
                       "pct": delta_pct(scores[primary].mean(), scores[key].mean()),
                       "patterns_won": int((diff.mean(1)>0).sum()), "patterns": len(DRIFTS),
                       "seeds_won": int((diff.mean(0)>0).sum()), "seeds": len(seeds),
                       "pairs_won": int((diff>0).sum()), "pairs": diff.size})
    out.mkdir(exist_ok=True, parents=True)
    save_csv(out/"initial_comparison.csv", initial)
    save_csv(out/"ranking.csv", rows)
    save_csv(out/"comparisons.csv", paired)
    save_csv(out/"paired_seeds.csv", byseed)
    save_csv(out/"return_curves.csv", curves)
    within, selected, cases, common, matched, means, time_controls = [], [], [], [], [], [], []
    for algo in carriers:
        methods = [k for k in order if k.startswith(algo+"/")]
        controls = [k for k in methods if meta[k]["controller"] in ("fixed", "constant_target")]
        adaptive = [k for k in methods if k not in controls]
        time_only = [k for k in methods if meta[k]["controller"] in TIME_ONLY]
        feedback = [k for k in adaptive if k not in time_only]
        if feedback and controls:
            best, strongest = feedback[0], controls[0]
            default = f"{algo}/{BASELINES[algo]}"
            if default in controls:
                selected.append({
                    "算法": algo, "调度配置": best, "调度平均AUC": scores[best].mean(),
                    "调度AUC除以步数": scores[best].mean()/s, "常规对照": default,
                    "常规对照平均AUC": scores[default].mean(), "常规对照AUC除以步数": scores[default].mean()/s,
                    "相对常规对照增加AUC": (scores[best]-scores[default]).mean(),
                    "相对常规对照提高百分比": delta_pct(scores[best].mean(), scores[default].mean()),
                    "最强对照": strongest, "最强对照平均AUC": scores[strongest].mean(),
                    "最强对照AUC除以步数": scores[strongest].mean()/s,
                    "相对最强对照增加AUC": (scores[best]-scores[strongest]).mean(),
                    "相对最强对照提高百分比": delta_pct(scores[best].mean(), scores[strongest].mean()),
                    "超过常规对照的配对数量": int((scores[best]>scores[default]).sum()),
                    "超过最强对照的配对数量": int((scores[best]>scores[strongest]).sum()),
                    "总配对数量": scores[best].size,
                    "参与筛选的调度数量": len(feedback), "参与筛选的对照数量": len(controls),
                    "仅使用时间的调度数量": len(time_only),
                })
                print("selected", best, strongest)
                for pattern in ("drift_mean", *DRIFTS):
                    def values(k):
                        if pattern == "drift_mean":
                            return scores[k].mean(axis=0)
                        return scores[k][DRIFTS.index(pattern)]

                    a, b, c = (values(k) for k in (best, default, strongest))
                    fields = {"算法": algo, "漂移": pattern, "调度": best,
                              "常规对照": default, "最强对照": strongest}
                    common.append({
                        **fields, "调度AUC均值": a.mean(), "调度AUC标准差": a.std(ddof=1),
                        "常规对照AUC均值": b.mean(), "最强对照AUC均值": c.mean(),
                        "相对常规对照增加AUC": (a-b).mean(),
                        "相对常规对照提高百分比": delta_pct(a.mean(), b.mean()),
                        "相对最强对照增加AUC": (a-c).mean(),
                        "相对最强对照提高百分比": delta_pct(a.mean(), c.mean()),
                        "超过常规对照的种子数量": int((a>b).sum()),
                        "超过最强对照的种子数量": int((a>c).sum()), "种子数量": len(seeds),
                    })
                    for j, seed in enumerate(seeds):
                        matched.append({
                            **fields, "种子": seed, "调度AUC": a[j], "常规对照AUC": b[j],
                            "最强对照AUC": c[j], "相对常规对照增加AUC": a[j]-b[j],
                            "相对最强对照增加AUC": a[j]-c[j],
                        })
                for i, p in enumerate(DRIFTS):
                    schedule = max(feedback, key=lambda k: scores[k][i].mean())
                    control = max(controls, key=lambda k: scores[k][i].mean())
                    cases.append({
                        "算法": algo, "漂移": p, "按漂移选择的调度": schedule, "调度平均AUC": scores[schedule][i].mean(),
                        "常规对照": default, "常规对照平均AUC": scores[default][i].mean(),
                        "相对常规对照提高百分比": delta_pct(scores[schedule][i].mean(), scores[default][i].mean()),
                        "按漂移选择的最强对照": control, "最强对照平均AUC": scores[control][i].mean(),
                        "相对最强对照提高百分比": delta_pct(scores[schedule][i].mean(), scores[control][i].mean()),
                    })
        for chosen in adaptive:
            for ctrl in time_only if chosen in feedback else []:
                delta = scores[chosen]-scores[ctrl]
                time_controls.append({
                    "算法": algo, "误差反馈调度": chosen, "时间调度对照": ctrl,
                    "反馈调度AUC": scores[chosen].mean(), "时间调度AUC": scores[ctrl].mean(),
                    "增加AUC": delta.mean(),
                    "提高百分比": delta_pct(scores[chosen].mean(), scores[ctrl].mean()),
                    "胜出配对数量": int((delta>0).sum()), "总配对数量": delta.size,
                })
            for ctrl in controls:
                delta = scores[chosen]-scores[ctrl]
                avg_alpha = meta[chosen]["training_alpha_mean"]
                if meta[ctrl]["controller"] == "fixed" and abs(avg_alpha-meta[ctrl]["training_alpha_mean"]) < 1.e-6:
                    means.append({
                        "算法": algo, "调度配置": chosen, "调度训练平均熵系数": avg_alpha,
                        "固定对照": ctrl, "固定对照训练平均熵系数": meta[ctrl]["training_alpha_mean"],
                        "调度AUC": scores[chosen].mean(), "固定对照AUC": scores[ctrl].mean(),
                        "增加AUC": delta.mean(), "提高百分比": delta_pct(scores[chosen].mean(), scores[ctrl].mean()),
                        "胜出配对数量": int((delta>0).sum()), "总配对数量": delta.size,
                    })
                within.append({
                    "carrier": algo, "schedule": chosen, "control": ctrl,
                    "schedule_auc": scores[chosen].mean(), "control_auc": scores[ctrl].mean(),
                    "delta_auc": delta.mean(),
                    "schedule_per_step": scores[chosen].mean()/s, "control_per_step": scores[ctrl].mean()/s,
                    "pct": delta_pct(scores[chosen].mean(), scores[ctrl].mean()),
                    "auc_start_step": base["every"],
                    "schedule_later_auc": later[chosen].mean(), "control_later_auc": later[ctrl].mean(),
                    "later_pct": delta_pct(later[chosen].mean(), later[ctrl].mean()),
                    "after_first_segment_from": (s//5//base["every"])*base["every"],
                    "schedule_remaining_auc": shifted[chosen].mean(),
                    "control_remaining_auc": shifted[ctrl].mean(),
                    "remaining_auc_delta": (shifted[chosen]-shifted[ctrl]).mean(),
                    "remaining_pct": delta_pct(shifted[chosen].mean(), shifted[ctrl].mean()),
                    "pattern_wins": int((delta.mean(1)>0).sum()),
                    "pair_wins": int((delta>0).sum()), "pairs": delta.size,
                    "seed_wins": int((delta.mean(0)>0).sum()), "seeds": len(seeds),
                    **{p+"_pct": delta_pct(scores[chosen][i].mean(), scores[ctrl][i].mean())
                       for i, p in enumerate(DRIFTS)},
                })
    if within:
        save_csv(out/"within_algorithm.csv", within)
    if means:
        save_csv(out/"同均值熵系数对照.csv", means)
    if time_controls:
        save_csv(out/"时间调度对照.csv", time_controls)
    if selected:
        save_csv(out/"各算法固定一组调度参数.csv", selected)
        save_csv(out/"固定参数分漂移结果.csv", common)
        save_csv(out/"固定参数逐种子对照.csv", matched)
        save_csv(out/"按漂移类型分别筛选.csv", cases)
    for r in rows:
        if r["pattern"] == "drift_mean":
            print(r["method"], f'{r["auc_per_step"]:.3f}', r["primary_pct_over_method"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--joint", nargs="+", action="append", default=[])
    parser.add_argument("--primary", default="sac/entropy_peak")
    parser.add_argument("--output", default=Path("results/halfcheetah_150k"), type=Path)
    args = parser.parse_args()
    combine(args.names+args.joint, args.primary, args.output)
