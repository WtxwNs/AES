import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


BASELINES = {"sac": "auto", "ppo": "fixed_0", "sql": "fixed_1", "meow": "fixed_0.2"}
DRIFTS = ("abrupt", "linear", "periodic", "mixed")
TIME_ONLY = {"time_decay", "time_target", "time_switch"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, where):
    if not condition:
        raise ValueError(str(where))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def delta_pct(score, baseline):
    return 100*(score-baseline)/baseline if baseline > 0 else ""


def controller_type(rule):
    if rule["mode"] == "relative" and rule.get("initial_coef") is not None and rule["ratio_power"] == 0.:
        return "time_switch"
    if rule.get("terminal_gain", 0.):
        return "survival"
    if rule.get("calibrate_at", 0):
        return "calibrated"
    if rule["mode"] == "auto":
        if rule.get("ratio_power", 0.) != 0.:
            return "td_ratio"
        start = rule.get("initial_entropy", -1.)
        end = rule.get("final_entropy", -1.)
        if start != end and rule["boost"] == 0.:
            return "time_target"
        if start != end or rule["boost"] != 0.:
            return "scheduled_target"
        return "constant_target"
    if rule["mode"] == "adaptive" and not (rule["boost"] or rule["scale"]):
        return "time_decay"
    return rule["mode"]


def identity(cfg, row):
    fields = ["algo", "task", "steps", "drift_seed", "copies", "width", "gamma", "warmup"]
    if cfg["algo"] == "ppo":
        fields += ["rollout", "epochs", "minibatches", "actor_lr", "ppo_log_std"]
    else:
        fields += ["batch", "critic_lr", "tau"]
        if cfg["algo"] != "meow":
            fields += ["actor_lr"]
        if cfg["algo"] == "sql":
            fields += ["particles", "kernel"]
    key = {k: cfg[k] for k in fields}
    if cfg.get("segments", 5) != 5 and row["pattern"] != "steady":
        key.update(segments=cfg["segments"])
    key.update(seed=row["seed"], pattern=row["pattern"])
    if cfg["algo"] != "ppo":
        key.update(capacity=min(cfg["capacity"], cfg["steps"]),
                   reward_scale=cfg.get("reward_scale", 1.), obs_scale=cfg.get("obs_scale", 1.))
    rule = row["rule"]
    kind = controller_type(rule)
    key.update(controller=kind, base=float(rule["base"]))
    if kind in ("sqrt", "adaptive", "time_decay", "td_ratio", "relative", "calibrated", "survival"):
        key.update(floor=rule["floor"], cap=rule["cap"])
    if kind in ("adaptive", "time_decay"):
        key.update(decay=rule["decay"], boost=rule["boost"], scale=rule["scale"], power=rule["power"])
        key.update(decay_power=rule.get("decay_power", 1.))
    if rule["mode"] == "auto":
        key.update(alpha_lr=cfg["alpha_lr"]*rule.get("lr_factor", 1.),
                   target=rule.get("final_entropy", -1.))
        if kind in ("scheduled_target", "time_target"):
            key.update(start=rule["initial_entropy"], decay=rule["decay"], boost=rule["boost"])
    if kind in ("td_ratio", "relative", "calibrated", "survival"):
        key.update(exponent=rule["ratio_power"], long_weight=rule["long_weight"],
                   heating_only=rule["heating_only"], adapt_after=rule.get("adapt_after", 0))
    if kind == "time_switch":
        key.update(adapt_after=rule["adapt_after"])
    if rule.get("temperature_scale", 0.):
        key.update(temperature_scale=rule["temperature_scale"])
    if kind == "survival":
        key.update(terminal_gain=rule["terminal_gain"], terminal_scale=rule["terminal_scale"])
    if kind == "calibrated":
        key.update({k: rule[k] for k in ("calibrate_at", "center", "bandwidth", "history_base")})
        key["history_first"] = rule.get("history_first", False)
    if rule.get("initial_coef") is not None:
        key.update(initial_coef=rule["initial_coef"])
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()


def audit(run_dir):
    m = load(run_dir/"manifest.json")
    saved = load(run_dir/"summary.json")
    cfg = m["config"]
    rows = m["rows"]
    events = [json.loads(line) for line in (run_dir/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = np.array([e["step"] for e in events])
    np.testing.assert_array_equal(steps, np.arange(0, cfg["steps"]+1, cfg["every"]))
    updates = np.maximum(steps-cfg["warmup"], 0)//cfg["copies"]
    if cfg["algo"] == "ppo":
        updates = steps//(cfg["rollout"]*cfg["copies"])*cfg["epochs"]*cfg["minibatches"]
    np.testing.assert_array_equal([e["updates"] for e in events], updates)
    ret = np.array([e["returns"] for e in events], dtype=np.float64)
    lengths = np.array([e["lengths"] for e in events])
    check(ret.shape == lengths.shape == (len(steps), len(rows), cfg["episodes"]), run_dir)
    check(((lengths>0)&(lengths<=1000)).all() and np.isfinite(ret).all(), run_dir)
    values = ret.mean(axis=2)
    np.testing.assert_allclose(values, [e["mean"] for e in events], rtol=1e-11, atol=1e-9)
    traces = np.asarray([e["controller"] for e in events], dtype=np.float64)
    check(np.isfinite(traces).all() and (traces >= 0).all(), run_dir)
    check(traces.shape[-1] == len(m["controller_columns"]), run_dir)
    check(np.isfinite([e["train_total"] for e in events]).all(), run_dir)
    area = (np.diff(steps)[:, None]*(values[1:]+values[:-1])*.5).sum(axis=0)
    avg = area / cfg["steps"]
    np.testing.assert_allclose(area, saved["auc"], rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(avg, saved["average"], rtol=1e-12, atol=1e-9)
    labels = cfg["labels"]
    keys = [(r["pattern"], r["seed"], r["rule"]["name"]) for r in rows]
    expected = [(p, s, name) for p in cfg["patterns"] for s in cfg["seeds"] for name in labels]
    check(keys == expected and len(keys) == len(set(keys)), run_dir)
    index = {k: i for i, k in enumerate(keys)}
    control = cfg.get("control") or BASELINES[cfg["algo"]]
    check(control in labels, run_dir)
    prefix = {"run": cfg["name"], "task": cfg["task"], "algorithm": cfg["algo"],
              "gpu": m["runtime"]["gpu"], "checkpoint": (run_dir/"final.pt").is_file(),
              "steps": cfg["steps"], "episodes": cfg["episodes"], "every": cfg["every"],
              "segments": cfg.get("segments", 5)}
    samples, leaderboard = [], []
    for i, (pattern, seed, name) in enumerate(keys):
        j = index[pattern, seed, control]
        np.testing.assert_allclose(ret[0, i], ret[0, j], rtol=1e-7, atol=1e-5)
        rule = rows[i]["rule"]
        alpha = traces[:, i, 0]
        if controller_type(rule) == "time_switch":
            expected = np.where(updates <= rule["adapt_after"], rule["initial_coef"], rule["base"])
            np.testing.assert_allclose(alpha, expected, rtol=1.e-6)
        if controller_type(rule) == "survival":
            h = traces[:, i, m["controller_columns"].index("terminal_rate")]
            check(h[0] == 0. and h.max() <= 1., run_dir)
            if cfg["task"] == "HalfCheetah-v4":
                check(h.max() == 0., run_dir)
            b = rule["base"] - rule["terminal_gain"]*np.expm1(-h/rule["terminal_scale"])
            early = updates <= rule["adapt_after"]
            np.testing.assert_allclose(alpha[early], b[early], rtol=2.e-6)
            if rule["long_weight"] == 0.:
                ratio = (traces[:, i, 2]+1.e-6)/(traces[:, i, 3]+1.e-6)
                factor = np.clip(ratio**rule["ratio_power"], 1. if rule["heating_only"] else .25, 4.)
                expected = np.clip(b*np.where(early, 1., factor), rule["floor"], rule["cap"])
                np.testing.assert_allclose(alpha, expected, rtol=2.e-6)
        if rule.get("calibrate_at", 0):
            pos = m["controller_columns"].index("history_mix")
            active = updates >= rule["calibrate_at"]
            coeff = traces[:, i, pos]
            initial_mix = float(rule.get("history_first", False))
            check(active.any() and np.all(coeff[~active] == initial_mix), run_dir)
            check(coeff[-1] <= 1. and np.all(coeff[active] == coeff[-1]), run_dir)
            at = updates == rule["calibrate_at"]
            if at.any():
                gap = (traces[at, i, 2]-rule["center"])/rule["bandwidth"]
                np.testing.assert_allclose(coeff[at], -np.expm1(-.5*gap**2), atol=1.e-6)
        avg_alpha = traces[-1, i, 5]/updates[-1]
        if rule["mode"] == "fixed":
            np.testing.assert_allclose(alpha, rule["base"], rtol=1e-6)
            avg_alpha = alpha[0]
        if rule["mode"] in ("adaptive", "sqrt", "relative") or controller_type(rule) == "td_ratio":
            actual = alpha[updates > 0]
            check(actual.min() >= rule["floor"]-1e-6 and actual.max() <= rule["cap"]+1e-6, run_dir)
        samples.append({**prefix, "pattern": pattern, "seed": seed, "label": name,
                        "mode": controller_type(rule), "auc": area[i], "auc_per_step": avg[i],
                        "baseline": control, "baseline_auc": area[j], "delta_auc": area[i]-area[j],
                        "delta_per_step": avg[i]-avg[j], "pct": delta_pct(area[i], area[j]),
                        "alpha_mean": avg_alpha, "row": i,
                        "training_id": identity(cfg, rows[i])})
    groups = {p: [p] for p in cfg["patterns"]}
    if set(DRIFTS) <= set(cfg["patterns"]):
        groups["drift_mean"] = list(DRIFTS)
    if len(cfg["patterns"]) > 1 and set(cfg["patterns"]) != set(DRIFTS):
        groups["all_mean"] = cfg["patterns"]
    for group, patterns in groups.items():
        def per_seed(label):
            return np.array([np.mean([avg[index[p, s, label]] for p in patterns]) for s in cfg["seeds"]])

        base = per_seed(control)
        for name in labels:
            scores = per_seed(name)
            diff = scores-base
            leaderboard.append({**prefix, "pattern": group, "label": name, "seeds": len(scores),
                                "auc": scores.mean()*cfg["steps"], "auc_per_step": scores.mean(),
                                "baseline": control, "baseline_auc": base.mean()*cfg["steps"],
                                "baseline_per_step": base.mean(), "delta_per_step": diff.mean(),
                                "pct": delta_pct(scores.mean(), base.mean()), "wins": int((diff>0).sum()),
                                "sd": scores.std(ddof=1) if len(scores) > 1 else "",
                                "min_diff": diff.min(), "max_diff": diff.max()})
    return samples, leaderboard


def analyze(paths, target, details):
    all_samples, all_scores = [], []
    for folder in paths:
        samples, scores = audit(folder)
        all_samples.extend(samples)
        all_scores.extend(scores)
        groups = list(dict.fromkeys(r["pattern"] for r in scores))
        for group in groups:
            if not details and len(groups) > 1 and group != ("drift_mean" if "drift_mean" in groups else "all_mean"):
                continue
            rank = sorted([r for r in scores if r["pattern"] == group], key=lambda r: -r["auc"])
            print(folder.name, group, " ".join(f'{r["label"]}={r["auc_per_step"]:.2f}' for r in rank))
    if target:
        target.mkdir(exist_ok=True, parents=True)
        save_csv(target/"by_seed.csv", all_samples)
        save_csv(target/"auc.csv", all_scores)
        info = {"batches": len(paths), "runs": len(all_samples), "interactions": sum(r["steps"] for r in all_samples),
                "unique_training_ids": len({r["training_id"] for r in all_samples}),
                "total_assessments": sum((r["steps"]//r["every"]+1)*r["episodes"] for r in all_samples),
                "checkpoints": sum((p/"final.pt").is_file() for p in paths),
                "files": [p.name for p in paths]}
        (target/"audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
        print("checked", info["batches"], info["runs"], info["interactions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = args.names or sorted(p.name for p in Path("runs").iterdir() if p.is_dir())
    analyze([Path("runs")/name for name in names], args.output, args.details)
