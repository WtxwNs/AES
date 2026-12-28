import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from audit import BASELINES, DRIFTS, check, delta_pct, load, save_csv
from confirm import ROLES, read
from frequency import PROFILES, comparisons


LABELS = (*ROLES, "逐任务调优对照")
UNSEEN = ("常规对照", "共用调优对照", "共用AES", "共用关闭反馈", "逐任务调优对照")
SETTINGS = ("原始间隔", "统一间隔")


@lru_cache(maxsize=12)
def curves(folder):
    path = Path(folder)
    manifest = load(path/"manifest.json")
    cfg = manifest["config"]
    indices = {(cfg["algo"]+"/"+r["rule"]["name"], r["pattern"]): i
               for i, r in enumerate(manifest["rows"])}
    check(len(indices) == len(manifest["rows"]), folder)
    events = [json.loads(line) for line in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = np.array([e["step"] for e in events])
    np.testing.assert_array_equal(steps, np.arange(0, 150001, cfg["every"]))
    scores = np.array([e["returns"] for e in events])
    check(scores.shape == (len(steps), len(indices), 10), folder)
    return cfg, indices, steps, scores.mean(2), np.array([e["controller"] for e in events])[:, :, 0]


def integrate(t, y):
    return np.cumsum(np.r_[0., np.diff(t)*.5*(y[1:]+y[:-1])])


def measure(config, sources, seed, segments, records):
    # 各组只使用实际评估点，统一间隔时每一万步取值一次。
    task = config["任务"]
    algorithm = config["算法"]
    result = np.empty((2, len(DRIFTS), len(LABELS)))
    for j, (role, source) in enumerate(zip(LABELS, sources, strict=True)):
        folder, method, reference = source
        cfg, indices, steps, returns, coefficients = curves(folder)
        check(cfg["seeds"] == [seed] and cfg.get("segments", 5) == segments, folder)
        check(cfg["task"] == task and cfg["algo"] == algorithm, folder)
        check(cfg["every"] == (10000 if segments == 5 else 5000), folder)
        keep = steps % 10000 == 0
        for i, pattern in enumerate(DRIFTS):
            row = indices[method, pattern]
            y = returns[:, row]
            raw = integrate(steps, y)
            uniform = integrate(steps[keep], y[keep])
            result[:, i, j] = raw[-1], uniform[-1]
            metadata = {**config, "训练种子": seed, "分段数": segments, "环境": pattern,
                        "方法": role, "配置": method, "训练目录": folder, "策略编号从零开始": row}
            for n, t in enumerate(steps):
                records.append({**metadata, "交互步数": t, "评估平均回报": y[n],
                                "评估时熵系数": coefficients[n, row], "累计AUC": raw[n],
                                "统一间隔累计AUC": uniform[t//10000] if keep[n] else ""})
        np.testing.assert_allclose(result[0, :, j].mean(), float(reference), rtol=1.e-12)
    return result


def compare(scores):
    return {**comparisons(scores[:4]), "逐任务调优对照平均AUC": scores[4],
            "相对逐任务调优对照提高百分比": delta_pct(scores[2], scores[4])}


def heldout_tables(root):
    cases = read(root/"独立种子"/"两种频率逐任务.csv")
    earlier = {(r["任务"], r["算法"], r["选参方式"], int(r["分段数"])): r for r in cases
               if r["环境"] == "drift_mean" and (r["分段数"] == "5" or r["评估间隔"] == "5000")}
    plan = {(r["任务"], r["算法"]): r for r in read(root/"六段独立验证"/"参数和训练目录.csv")}
    final = {(r["任务"], r["算法"]): r for r in read(root/"六段独立验证"/"逐任务AUC.csv")
             if r["环境"] == "drift_mean"}
    baseline = {(r["算法"], r["环境"]): r for r in read(root/"共用参数留出种子等权AUC.csv")}
    check(len(earlier) == 80 and len(plan) == len(final) == len(baseline) == 20, root)
    tasks = sorted({r[0] for r in plan})
    traces, individual, summary = [], [], []
    for algo in BASELINES:
        batch = []
        for task in tasks:
            key = task, algo
            meta = {"算法": algo, "任务": task}
            values = []
            for segments in (5, 10):
                a, b = [earlier[task, algo, p, segments] for p in PROFILES]
                original = [(b[k+"目录"], b[k], b[k+"平均AUC"]) for k in ROLES]
                original.append((a["调优对照目录"], a["调优对照"], a["调优对照平均AUC"]))
                check([name for _, name, _ in original] == [plan[key][k] for k in UNSEEN], key)
                values.append(measure(meta, original, 42, segments, traces))
            fresh = [(plan[key]["训练目录"], plan[key][k], final[key][k]) for k in UNSEEN]
            values.append(measure(meta, fresh, 17, 6, traces))
            avg = .25*values[0]+.25*values[1]+.5*values[2]
            batch.append(avg)
            for j, rule in enumerate(SETTINGS):
                for i, p in enumerate((*DRIFTS, "drift_mean")):
                    v = avg[j, i] if p in DRIFTS else avg[j].mean(0)
                    individual.append({**meta, "积分方式": rule, "环境": p, **compare(v)})
        array = np.stack(batch)
        for j, rule in enumerate(SETTINGS):
            for excluded in (None, *tasks):
                rows = array[[t != excluded for t in tasks], j]
                for i, p in enumerate((*DRIFTS, "drift_mean")):
                    v = rows[:, i] if p in DRIFTS else rows.mean(1)
                    scores = compare(v.mean(0))
                    if j == 0 and excluded is None:
                        for k in ROLES:
                            h = k+"平均AUC"
                            np.testing.assert_allclose(scores[h], float(baseline[algo, p][h]), rtol=1.e-12)
                    summary.append({"算法": algo, "积分方式": rule, "排除任务": excluded or "无", "环境": p,
                                    **scores, "超过共用调优对照的任务数": int((v[:, 2]>v[:, 1]).sum()),
                                    "任务数": len(v)})
    curves.cache_clear()
    return traces, individual, summary


def publish_heldout(root):
    traces, individual, summary = heldout_tables(root)
    out = root/"留出验证"
    out.mkdir(exist_ok=True)
    save_csv(out/"评估曲线与来源.csv", traces)
    save_csv(out/"逐任务AUC.csv", individual)
    save_csv(out/"积分间隔与任务敏感性.csv", summary)


if __name__ == "__main__":
    # 只显示原始间隔下五个任务的漂移均值，保留仓库中的结果文件。
    _, _, summary = heldout_tables(Path("results"))
    for row in summary:
        if (row["积分方式"], row["排除任务"], row["环境"]) != (SETTINGS[0], "无", "drift_mean"):
            continue
        name = "MEow" if row["算法"] == "meow" else row["算法"].upper()
        aes = row["AES平均AUC"]/1e6
        tuned = row["调优对照平均AUC"]/1e6
        gain = row["相对调优对照提高百分比"]
        print(f"{name} {gain:+.2f}%  (AES {aes:.2f}M vs tuned {tuned:.2f}M)")
