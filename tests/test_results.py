import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


SUITES = [("", 3), ("五任务/", 5)]


def records(name):
    with (Path("results")/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_auc_from_episodes():
    rows = records("by_seed.csv")
    areas = {(r["run"], int(r["row"])): float(r["auc"]) for r in rows}
    assert len(areas) == len(rows) == len({r["training_id"] for r in rows})
    meta = json.loads(Path("results/audit.json").read_text(encoding="utf-8"))
    count = 0
    for name in meta["files"]:
        path = Path("runs")/name
        events = [json.loads(s) for s in (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()]
        # 逐回合分别积分，再对积分求平均。与先求回报均值的计算顺序独立。
        curves = np.asarray([r["returns"] for r in events], dtype=np.float64)
        integrated = np.trapezoid(curves, x=[e["step"] for e in events], axis=0)
        actual = [math.fsum(x)/len(x) for x in integrated]
        expected = [areas[name, i] for i in range(len(actual))]
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-6)
        count += len(actual)
    assert count == len(areas)


def test_task_averages():
    groups = json.loads(Path("studies.json").read_text(encoding="utf-8"))
    tasks, data, common = [], {}, []
    for study, cfg in groups.items():
        if "mujoco" not in cfg:
            continue
        first = Path("runs")/cfg["runs"][0]/"manifest.json"
        task = json.loads(first.read_text(encoding="utf-8"))["config"]["task"]
        tasks.append(task)
        for r in records(study+"/paired_seeds.csv"):
            if r["pattern"] != "drift_mean":
                data.setdefault((task, r["method"], r["pattern"]), []).append(float(r["auc"]))
        if "anchor" in cfg:
            steady = records(study+"/稳态归一化AUC.csv")
            common.append(next(float(r["平均AUC"]) for r in steady
                               if r["情形"] == "steady" and r["算法与配置"] == "sac/auto"))
    for row in records("跨任务共用调度参数.csv"):
        for role in ("调度", "常规对照", "最强共用对照"):
            patterns = [row["漂移"]] if row["漂移"] != "drift_mean" else ["abrupt", "linear", "periodic", "mixed"]
            auc = np.mean([np.mean(data[t, row[role], p]) for t in tasks for p in patterns])
            np.testing.assert_allclose(auc, float(row[role+"AUC"]), rtol=1.e-12)
            if len(common) == len(tasks):
                np.testing.assert_allclose(auc/np.mean(common), float(row[role+"nAUC"]), rtol=1.e-12)


def test_parameter_selection():
    for row in records("各任务分别调参.csv"):
        base = float(row["常规对照平均AUC"])
        tuned = float(row["最强对照平均AUC"])
        scheduled = float(row["调度平均AUC"])
        assert tuned >= base
        for suffix, ref in (("常规对照", base), ("最强对照", tuned)):
            quoted = float(row["相对"+suffix+"提高百分比"])
            np.testing.assert_allclose(100.*(scheduled/ref-1.), quoted, atol=1.e-9)
    for row in records("四种漂移共同筛选.csv"):
        rows = [r for r in records("四种漂移共同筛选逐任务结果.csv")
                if r["算法"] == row["算法"] and r["漂移"] == row["漂移"]]
        assert all(row[r["任务"]] == r["调度"] for r in rows)
        for kind in ("调度AUC", "常规对照AUC", "任务内最强对照AUC"):
            np.testing.assert_allclose(np.mean([float(r[kind]) for r in rows]), float(row[kind]), rtol=1.e-12)


@pytest.mark.parametrize("folder,task_count", SUITES)
def test_leave_one_drift_out(folder, task_count):
    groups = json.loads(Path("studies.json").read_text(encoding="utf-8"))
    all_rows = records(folder+"轮流留出一种漂移.csv")
    assert len(all_rows) == 16*task_count
    for group, config in groups.items():
        if "mujoco" not in config and not (folder and config.get("additional")):
            continue
        meta = Path("runs")/config["anchor"]/"manifest.json"
        task = json.loads(meta.read_text(encoding="utf-8"))["config"]["task"]
        rows = records(group+"/ranking.csv")
        raw = {(r["method"], r["pattern"]): float(r["auc"]) for r in rows}
        for row in (r for r in all_rows if r["任务"] == task):
            withheld = row["未参与选参的漂移"]
            kept = {"linear", "abrupt", "mixed", "periodic"}-{withheld}
            assert len(kept) == 3
            for label, key in (("AES", "选参时AES平均AUC"), ("调优对照", "选参时对照平均AUC")):
                pool = {r["method"] for r in rows if r["method"].startswith(row["算法"]+"/") and
                        r["controller"] not in ("time_target", "time_decay", "time_switch") and
                        (r["controller"] in ("constant_target", "fixed")) == (label == "调优对照")}
                scores = {k: math.fsum(raw[k, q] for q in kept)/3. for k in pool}
                np.testing.assert_allclose(scores[row[label]], max(scores.values()), rtol=1.e-12)
                np.testing.assert_allclose(float(row[key]), scores[row[label]], rtol=1.e-12)
                assert raw[row[label], withheld] == float(row[label+"平均AUC"])
    for row in records(folder+"轮流留出一种漂移汇总.csv"):
        kept = [r for r in all_rows if r["算法"] == row["算法"] and
                row["环境"] in (r["未参与选参的漂移"], "drift_mean")]
        for label in ("AES平均AUC", "常规对照平均AUC", "调优对照平均AUC"):
            np.testing.assert_allclose(float(row[label]), np.mean([float(r[label]) for r in kept]), rtol=1.e-12)


@pytest.mark.parametrize("folder,task_count", SUITES)
def test_partial_integrals(folder, task_count):
    series = {}
    for r in records(folder+"主表评估曲线.csv"):
        key = (r["任务"], r["方法"], r["配置"], r["环境"])
        series.setdefault(key, []).append(r)
    assert len(series) == task_count*3*4*5
    for rows in series.values():
        x = np.array([int(r["交互步数"]) for r in rows])
        y = np.array([float(r["评估平均回报"]) for r in rows])
        np.testing.assert_array_equal(x, np.arange(0, 150001, 10000))
        areas = [np.trapezoid(y[:n], x=x[:n]) for n in range(1, len(x)+1)]
        np.testing.assert_allclose(areas, [float(r["累计AUC"]) for r in rows], rtol=1.e-11, atol=1.e-6)


@pytest.mark.parametrize("folder,task_count", SUITES)
def test_source_index(folder, task_count):
    manifests = {}
    by_id = {r["training_id"]: r for r in records("by_seed.csv")}
    items = records(folder+"主表原始记录索引.csv")
    assert len(items) == (2*task_count+1)*3*4*5
    for item in items:
        path = Path(item["目录"])
        if path not in manifests:
            manifests[path] = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        data = manifests[path]
        i = int(item["策略编号从零开始"])
        row = data["rows"][i]
        assert row["seed"] == int(item["种子"]) and row["pattern"] == item["环境"]
        assert data["config"]["task"] == item["任务"]
        assert data["config"]["algo"]+"/"+row["rule"]["name"] == item["配置"]
        score = by_id[item["训练配置摘要"]]
        assert path.name == score["run"] and i == int(score["row"])
        assert score["auc"] == item["AUC"]


@pytest.mark.parametrize("folder,task_count", SUITES)
def test_complete_auc_table(folder, task_count):
    studies = json.loads(Path("studies.json").read_text(encoding="utf-8"))
    retained = set()
    for cfg in studies.values():
        if "mujoco" in cfg or (folder and cfg.get("additional")):
            retained.update([cfg["anchor"], *cfg["runs"], *cfg["stationary"], *cfg.get("focused", [])])
    values = {}
    for r in records("by_seed.csv"):
        if r["run"] not in retained:
            continue
        key = (r["task"], r["algorithm"]+"/"+r["label"], r["pattern"])
        series = values.setdefault(key, {})
        assert r["seed"] not in series
        series[r["seed"]] = float(r["auc"])
    rows = records(folder+"主表逐任务.csv")
    tasks = {r["任务"] for r in rows}
    kinds = ["steady", "abrupt", "linear", "periodic", "mixed"]
    columns = ["稳态", "突变", "线性", "周期", "混合", "四种漂移平均"]
    baseline = np.mean([np.mean(list(values[t, "sac/auto", "steady"].values())) for t in tasks])
    normalized = {(r["算法"], r["方法"]): r for r in records(folder+"nAUC主表.csv")}
    assert len(tasks) == task_count and len(rows) == 4*task_count*6 and len(normalized) == 12
    for row in records(folder+"AUC主表.csv"):
        algo, role = row["算法"], row["方法"]
        per_task = []
        for task in sorted(tasks):
            part = [r for r in rows if r["任务"] == task and r["算法"] == algo]
            configs = {r[role] for r in part}
            assert len(configs) == 1
            name = configs.pop()
            samples = [values[task, name, p] for p in kinds]
            assert all(group.keys() == samples[0].keys() for group in samples)
            curve = [np.mean(list(group.values())) for group in samples]
            curve.append(np.mean(curve[1:]))
            np.testing.assert_allclose([float(r[role+"平均AUC"]) for r in part], curve, rtol=1.e-12)
            per_task.append(curve)
        expected = np.mean(per_task, axis=0)
        np.testing.assert_allclose([float(row[h]) for h in columns], expected, rtol=1.e-12)
        np.testing.assert_allclose([float(normalized[algo, role][h]) for h in columns],
                                   expected/baseline, rtol=1.e-12)


PATTERNS = ("steady", "abrupt", "linear", "periodic", "mixed")
HEADERS = ("稳态", "突变", "线性", "周期", "混合", "四种漂移平均")


@pytest.mark.parametrize("folder,task_count", SUITES)
def test_drift_matches_before_feedback(folder, task_count):
    checks = {(r["任务"], r["配置"]): r for r in records(folder+"主表漂移初始条件.csv")}
    assert len({key[0] for key in checks}) == task_count
    for row in records(folder+"主表逐任务.csv"):
        for role in ("常规对照", "调优对照", "AES"):
            evidence = checks[row["任务"], row[role]]
            assert float(evidence["初始回合最大差值"]) == 0.
            for name in ("反馈前回合最大差值", "反馈前熵系数最大差值"):
                assert float(evidence[name] or 0.) == 0.


def test_multigoal_auc():
    groups = json.loads(Path("studies.json").read_text(encoding="utf-8"))
    cfg = groups["multigoal_60k"]
    included = set([cfg["anchor"], *cfg["stationary"], *cfg["runs"]])
    values = {}
    for r in records("by_seed.csv"):
        if r["run"] in included:
            point = (r["algorithm"]+"/"+r["label"], r["pattern"], int(r["seed"]))
            assert point not in values
            values[point] = float(r["auc"])
    rows = records("multigoal_60k/AUC主表.csv")
    assert len(rows) == 16
    data = {}
    for row in rows:
        method = row["配置"]
        expected = [np.mean([values[method, p, i] for i in (1, 2)]) for p in PATTERNS]
        expected.append(np.mean(expected[1:]))
        np.testing.assert_allclose([float(row[h]) for h in HEADERS], expected, rtol=1.e-12)
        data[row["算法"], row["方法"]] = np.asarray(expected)
    for row in records("multigoal_60k/主表增幅和参数.csv"):
        j = (*PATTERNS, "drift_mean").index(row["环境"])
        for role in ("常规对照", "调优对照"):
            reference = data[row["算法"], role][j]
            assert reference < 0. and row["相对"+role+"提高百分比"] == ""
            diff = data[row["算法"], "AES"][j]-reference
            np.testing.assert_allclose(float(row["相对"+role+"增加AUC"]), diff, rtol=1.e-10)


def independent_samples():
    result = {}
    for sample in records("by_seed.csv"):
        if not sample["run"].startswith(("check_", "common_", "freq_", "paired_", "peak_", "dense_")):
            continue
        assert sample["seed"] == "42"
        point = (sample["run"], sample["algorithm"]+"/"+sample["label"], sample["pattern"])
        assert point not in result
        result[point] = float(sample["auc"])
    return result


def test_fixed_parameters_on_seed42():
    samples = independent_samples()
    rows = records("独立种子/逐任务AUC.csv")+records("独立种子/共用参数逐任务AUC.csv")
    assert len(rows) == 6*4*4+5*4*3
    for row in rows:
        name = Path(row["训练目录"]).name
        cfg = json.loads((Path("runs")/row["选参记录"]/"manifest.json").read_text(encoding="utf-8"))["config"]
        assert cfg["task"] == row["任务"] and cfg["algo"] == row["算法"]
        assert 42 not in cfg["seeds"]
        assert cfg["algo"]+"/"+row["配置"].split("/")[1] == row["配置"]
        assert row["配置"].split("/")[1] in cfg["labels"]
        expected = [samples[name, row["配置"], p] for p in PATTERNS]
        expected.append(np.mean(expected[1:]))
        np.testing.assert_allclose([float(row[h]) for h in HEADERS], expected, rtol=1.e-12)
    for common in (True, False):
        source = records("独立种子/"+("共用参数逐任务AUC.csv" if common else "逐任务AUC.csv"))
        summary = records("独立种子/"+("共用参数增幅.csv" if common else "主表增幅.csv"))
        for r in summary:
            toy = r.get("任务组") == "MultiGoal"
            j = (*PATTERNS, "drift_mean").index(r["环境"])
            for role in ("常规对照", "调优对照", "AES"):
                part = [s for s in source if s["方法"] == role and s["算法"] == r["算法"]
                        and ("MultiGoal" in s["任务"]) == toy]
                assert len(part) == (1 if toy else 5)
                if common:
                    assert {s["配置"] for s in part} == {r[role]}
                mean = np.mean([float(s[HEADERS[j]]) for s in part])
                np.testing.assert_allclose(mean, float(r[role+"平均AUC"]), rtol=1.e-12)


def test_double_frequency():
    samples = independent_samples()
    detail = records("加倍漂移频率/逐任务增幅和参数.csv")
    assert len(detail) == 2*4*5*5
    roles = ("常规对照", "调优对照", "AES", "关闭反馈")
    for row in detail:
        run = Path(row["训练目录"]).name
        assert run.startswith("freq_")
        for role in roles:
            cases = PATTERNS[1:] if row["环境"] == "drift_mean" else [row["环境"]]
            score = np.mean([samples[run, row[role], p] for p in cases])
            np.testing.assert_allclose(score, float(row[role+"平均AUC"]), rtol=1.e-12)
    for row in records("加倍漂移频率/主表增幅.csv"):
        selected = [r for r in detail if all(row[k] == r[k] for k in ("选参方式", "算法", "环境"))]
        assert len(selected) == 5
        for role in roles:
            h = role+"平均AUC"
            np.testing.assert_allclose(np.mean([float(r[h]) for r in selected]), float(row[h]), rtol=1.e-12)


def test_matched_feedback_across_frequencies():
    samples = independent_samples()
    detail = records("独立种子/两种频率逐任务.csv")
    summary = records("独立种子/两种频率AUC.csv")
    assert len(detail) == 4*2*5*3*5 and len(summary) == 4*2*2*3*5
    roles = ("常规对照", "调优对照", "AES", "关闭反馈")
    curves = {}
    for row in detail:
        for role in roles:
            name = Path(row[role+"目录"]).name
            assert name.startswith("freq_") == (row["分段数"] == "10")
            patterns = PATTERNS[1:] if row["环境"] == "drift_mean" else [row["环境"]]
            if row["分段数"] == "10" and row["评估间隔"] == "10000":
                if name not in curves:
                    path = Path("runs")/name
                    meta = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
                    lines = (path/"curve.jsonl").read_text(encoding="utf-8").splitlines()
                    data = np.array([json.loads(s)["returns"] for s in lines[::2]])
                    areas = np.trapezoid(data, dx=10000., axis=0).mean(1)
                    curves[name] = {(r["pattern"], r["rule"]["name"]): a
                                    for r, a in zip(meta["rows"], areas, strict=True)}
                expected = np.mean([curves[name][p, row[role].split("/")[1]] for p in patterns])
            else:
                expected = np.mean([samples[name, row[role], p] for p in patterns])
            np.testing.assert_allclose(float(row[role+"平均AUC"]), expected, rtol=1.e-12)
    for row in summary:
        candidates = [r for r in detail if all(row[k] == r[k] for k in ("选参方式", "算法", "环境"))]
        accepted = {"五段": ["5"], "十段": ["10"], "两种频率等权平均": ["5", "10"]}[row["漂移频率"]]
        fast_interval = "5000" if row["积分方式"] == "原始间隔" else "10000"
        retained = [r for r in candidates if r["分段数"] in accepted and
                    (r["分段数"] == "5" or r["评估间隔"] == fast_interval)]
        assert len(retained) == len(accepted)*5
        for role in roles:
            h = role+"平均AUC"
            np.testing.assert_allclose(float(row[h]), np.mean([float(r[h]) for r in retained]), rtol=1.e-12)


def test_best_auc_under_constraints():
    all_rows = records("五任务/满足全部领先条件的组合.csv")
    best = records("五任务/维持全部领先时的最高漂移平均AUC.csv")
    main = records("五任务/主表增幅和参数.csv")
    tasks = {r["任务"] for r in records("五任务/主表逐任务.csv")}
    assert len(best) == 4 and len(tasks) == 5
    for optimum in best:
        algo = optimum["算法"]
        candidates = [r for r in all_rows if r["算法"] == algo]
        row, = [r for r in main if r["算法"] == algo and r["环境"] == "drift_mean"]
        current, = [r for r in candidates if r["主表入选"] == "True"]
        assert all(current[t] == row[t] for t in tasks)
        assert len(candidates) == int(row["全部领先的组合数量"])
        assert len(candidates) == len({tuple(r[k] for k in sorted(tasks)) for r in candidates})
        assert float(optimum["AES平均AUC"]) == max(float(r["AES平均AUC"]) for r in candidates)
        assert all(float(r["最小增幅百分比"]) > 0. for r in candidates)
        for p, h in zip(PATTERNS, HEADERS[:5], strict=True):
            ref, = [r for r in main if r["算法"] == algo and r["环境"] == p]
            assert min(float(r[h]) for r in candidates) > max(float(ref[k+"平均AUC"]) for k in ("常规对照", "调优对照"))


def test_extra_selections():
    raw = independent_samples()
    rows = records("独立种子/补充选参逐任务.csv")
    table = records("独立种子/补充选参结果.csv")
    settings = json.loads(Path("results/entropy_rules.json").read_text(encoding="utf-8"))
    assert len(rows) == 3*5*4*2*5 and len(table) == 3*4*3*5
    for item in rows:
        for role in ("常规对照", "调优对照", "AES"):
            name = Path(item[role+"目录"]).name
            assert name.startswith(("dense_", "freq_")) == (item["分段数"] == "10")
            kept = PATTERNS[1:] if item["环境"] == "drift_mean" else [item["环境"]]
            area = np.mean([raw[name, item[role], p] for p in kept])
            np.testing.assert_allclose(area, float(item[role+"平均AUC"]), rtol=1.e-12)
        if item["选参方式"] == "历史误差比共用参数":
            rule = settings["history_shared"][item["算法"]]
            assert item["AES"] == rule["method"]
            assert rule["rule"]["long_weight"] == 1 and rule["rule"]["ratio_power"] > 0
    for item in table:
        segments = {"五段": ["5"], "十段": ["10"], "两种频率等权平均": ["5", "10"]}[item["漂移频率"]]
        chosen = [r for r in rows if r["分段数"] in segments
                  and all(r[k] == item[k] for k in ("选参方式", "算法", "环境"))]
        assert len(chosen) == 5*len(segments)
        for role in ("常规对照", "调优对照", "AES"):
            k = role+"平均AUC"
            np.testing.assert_allclose(np.mean([float(r[k]) for r in chosen]), float(item[k]), rtol=1.e-12)


def test_auc_overview():
    data = records("漂移平均AUC总表.csv")
    assert len(data) == len({tuple(r[k] for k in ("任务组", "数据", "选参", "算法")) for r in data})
    assert len(data) == 35*4
    for item in data:
        for role in ("常规对照", "调优对照"):
            ref = float(item[role+"平均AUC"])
            change = float(item["AES平均AUC"])-ref
            np.testing.assert_allclose(change, float(item["相对"+role+"增加AUC"]), atol=1.e-6)
            pct = item["相对"+role+"提高百分比"]
            if ref > 0.:
                np.testing.assert_allclose(100.*change/ref, float(pct), rtol=1.e-10)
            else:
                assert not pct


def test_expected_equal_budget():
    from driftlab.budget import expected_best

    values = {}
    for row in records("五任务/跨任务共用调度参数.csv"):
        if row["算法"] != "ppo" or row["环境"] == "drift_mean":
            continue
        for name in ("AES", "常规对照", "调优对照"):
            values.setdefault(row[name], []).append(float(row[name+"平均AUC"]))
    assert len(values) == 3
    for withheld in range(4):
        train = [j for j in range(4) if j != withheld]
        for size in (1, 2, 3):
            def choose(pool):
                return max(pool, key=lambda m: math.fsum(values[m][j] for j in train))

            scores = [values[choose(c)][withheld] for c in combinations(values, size)]
            np.testing.assert_allclose(expected_best(values, size, train, withheld), np.mean(scores), rtol=1.e-12)
    detail = records("五任务/相同候选数逐任务.csv")
    rows = records("五任务/相同候选数的预期AUC.csv")
    assert len(detail) == 5*4*4*2*2 and len(rows) == 4*5*2*2
    for r in detail:
        assert int(r["每方候选数"]) == min(int(r["调度候选总数"]), int(r["对照候选总数"]))
    for r in rows:
        group = [t for t in detail if all(r[k] == t[k] for k in ("算法", "选择方式", "对照范围"))
                 and r["环境"] in (t["环境"], "drift_mean")]
        assert len(group) == (20 if r["环境"] == "drift_mean" else 5)
        for k in ("常规对照平均AUC", "调优对照平均AUC", "AES平均AUC"):
            np.testing.assert_allclose(float(r[k]), np.mean([float(t[k]) for t in group]), rtol=1.e-12)


def test_joint_selection():
    ranks = records("事后联合筛选/全部组合.csv")
    detail = records("事后联合筛选/逐任务AUC.csv")
    summary = records("事后联合筛选/分条件AUC.csv")
    assert len(detail) == 3*5*4 and len(summary) == 3*5*4
    for row in summary:
        if row["环境"] != "drift_mean":
            continue
        by_task = [r for r in detail if r["算法"] == row["算法"] and r["数据"] == row["数据"]]
        winners = [r for r in ranks if r["算法"] == row["算法"]]
        assert len(winners) == int(row["组合数"])
        top, = [r for r in winners if r["排名"] == "1"]
        assert all(r["配置"] == top[r["任务"]] == row[r["任务"]] for r in by_task)
        assert float(top["最小提高百分比"]) == max(float(r["最小提高百分比"]) for r in winners)
        for key in ("AES平均AUC", "常规对照", "逐任务调优对照", "共用调优对照"):
            np.testing.assert_allclose(float(row[key]), np.mean([float(r[key]) for r in by_task]), rtol=1.e-12)
        np.testing.assert_allclose(float(row["AES平均AUC"]), float(top[row["数据"]]), rtol=1.e-12)
        ref = max(float(row[key]) for key in ("常规对照", "逐任务调优对照", "共用调优对照"))
        np.testing.assert_allclose(100.*(float(row["AES平均AUC"])/ref-1.), float(row["相对最高对照提高百分比"]))


def test_unseen_six_segments():
    raw = {}
    for sample in records("by_seed.csv"):
        if sample["run"].startswith("unseen_"):
            assert sample["seed"] == "17" and sample["segments"] == "6"
            key = sample["task"], sample["algorithm"]+"/"+sample["label"], sample["pattern"]
            assert key not in raw
            raw[key] = float(sample["auc"])
        else:
            assert sample["seed"] != "17"
    plans = {(r["任务"], r["算法"]): r for r in records("六段独立验证/参数和训练目录.csv")}
    detail = records("六段独立验证/逐任务AUC.csv")
    summary = records("六段独立验证/AUC主表.csv")
    selected = [r for r in records("事后联合筛选/全部组合.csv") if r["排名"] == "1"]
    shared = [r for r in records("五任务/跨任务共用调度参数.csv") if r["环境"] == "drift_mean"]
    assert len(plans) == 20 and len(detail) == 100 and len(summary) == 20
    roles = ("常规对照", "逐任务调优对照", "共用调优对照", "联合筛选AES", "共用AES", "联合筛选关闭反馈", "共用关闭反馈")
    for row in detail:
        task, algo = row["任务"], row["算法"]
        plan = plans[task, algo]
        assert plan["联合筛选AES"] == next(s[task] for s in selected if s["算法"] == algo)
        assert plan["共用AES"] == next(s["AES"] for s in shared if s["算法"] == algo)
        cases = PATTERNS[1:] if row["环境"] == "drift_mean" else [row["环境"]]
        for role in roles:
            v = np.mean([raw[task, plan[role], p] for p in cases])
            np.testing.assert_allclose(float(row[role]), v, rtol=1.e-12)
    for row in summary:
        part = [r for r in detail if r["环境"] == row["环境"] and r["算法"] == row["算法"]]
        assert len(part) == 5
        for role in roles:
            np.testing.assert_allclose(float(row[role]), np.mean([float(r[role]) for r in part]), rtol=1.e-12)
        for method, off in zip(roles[3:5], roles[5:], strict=True):
            for ref in (*roles[:3], off):
                pct = 100.*(float(row[method])/float(row[ref])-1.)
                np.testing.assert_allclose(pct, float(row[method+"相对"+ref+"提高百分比"]), atol=1.e-10)


def test_shared_validation_balance():
    profiles = records("共用参数留出种子等权AUC.csv")
    detail = records("独立种子/两种频率逐任务.csv")
    last = records("六段独立验证/逐任务AUC.csv")
    assert len(profiles) == 20
    for row in profiles:
        small = [r for r in detail if r["算法"] == row["算法"] and r["环境"] == row["环境"]
                 and r["选参方式"] == "跨任务共用参数" and (r["分段数"] == "5" or r["评估间隔"] == "5000")]
        other = [r for r in last if r["算法"] == row["算法"] and r["环境"] == row["环境"]]
        assert len(small) == 10 and len(other) == 5
        for a, b in zip(("AES", "常规对照", "调优对照", "关闭反馈"),
                        ("共用AES", "常规对照", "共用调优对照", "共用关闭反馈"), strict=True):
            h = a+"平均AUC"
            expected = math.fsum(float(r[h]) for r in small)/20+math.fsum(float(r[b]) for r in other)/10
            np.testing.assert_allclose(expected, float(row[h]), rtol=1.e-12)


def test_heldout_traces_and_sensitivity():
    traces = records("留出验证/评估曲线与来源.csv")
    details = records("留出验证/逐任务AUC.csv")
    summary = records("留出验证/积分间隔与任务敏感性.csv")
    assert len(traces) == 5*4*4*5*(16+31+31)
    assert len(details) == 5*4*5*2 and len(summary) == 6*4*5*2
    groups = {}
    for row in traces:
        key = tuple(row[k] for k in ("任务", "算法", "环境", "方法", "分段数"))
        groups.setdefault(key, []).append(row)
    assert len(groups) == 5*4*4*5*3
    values = {}
    for key, series in groups.items():
        item = series[0]
        assert len({(r["训练目录"], r["策略编号从零开始"]) for r in series}) == 1
        assert item["训练种子"] == ("17" if item["分段数"] == "6" else "42")
        for mode, field in (("原始间隔", "累计AUC"), ("统一间隔", "统一间隔累计AUC")):
            keep = [r for r in series if r[field]]
            x = [int(r["交互步数"]) for r in keep]
            y = [float(r["评估平均回报"]) for r in keep]
            step = 10000 if mode == "统一间隔" or key[-1] == "5" else 5000
            assert x == list(range(0, 150001, step))
            area = np.trapezoid(y, x=x)
            np.testing.assert_allclose(area, float(keep[-1][field]), rtol=1.e-12, atol=1.e-6)
            group = (*key[:-1], mode)
            values[group] = values.get(group, 0.)+area*(.5 if key[-1] == "6" else .25)
    roles = ("常规对照", "调优对照", "AES", "关闭反馈", "逐任务调优对照")
    for row in details:
        patterns = PATTERNS[1:] if row["环境"] == "drift_mean" else [row["环境"]]
        for role in roles:
            expected = np.mean([values[row["任务"], row["算法"], p, role, row["积分方式"]] for p in patterns])
            np.testing.assert_allclose(expected, float(row[role+"平均AUC"]), rtol=1.e-12)
    for row in summary:
        part = [r for r in details if r["任务"] != row["排除任务"]
                and all(r[k] == row[k] for k in ("算法", "环境", "积分方式"))]
        assert len(part) == int(row["任务数"]) == (5 if row["排除任务"] == "无" else 4)
        assert int(row["超过共用调优对照的任务数"]) == sum(float(r["AES平均AUC"]) > float(r["调优对照平均AUC"])
                                                      for r in part)
        for name in roles:
            field = name+"平均AUC"
            np.testing.assert_allclose(np.mean([float(r[field]) for r in part]), float(row[field]), rtol=1.e-12)
