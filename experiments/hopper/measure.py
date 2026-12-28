import argparse
import csv
import json
from pathlib import Path

import numpy as np


HORIZON = 1_000_000
CHANGES = [200_000, 400_000, 600_000, 800_000]
SEEDS = [1, 2, 3, 4, 5]
METHODS = ["ppo", "aes"]


def read_table(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(root, method, seed):
    folder = root / method / str(seed)
    cfg = json.loads((folder / "run.json").read_text())
    assert cfg["method"] == method and cfg["seed"] == seed and cfg["run_steps"] == HORIZON
    assert cfg["change_steps"] == CHANGES and cfg["env"] == "Hopper-v4"
    assert cfg["window"] == 100 and cfg["kappa"] == .1 and cfg["bounds"] == [.001, .1]
    assert cfg["q"] == .9 and cfg["baseline_entropy"] == 0
    train = read_table(folder / "rollouts.csv")
    ev = read_table(folder / "evaluations.csv")
    assert all(np.isfinite(v).all() for v in [*train.values(), *ev.values()])
    np.testing.assert_array_equal(train["step"], np.minimum(np.arange(1,490)*2048, HORIZON))
    np.testing.assert_array_equal(train["batch"], np.diff(np.r_[0, train["step"]]))
    assert np.all(train["q90"] >= 0)
    rolling = np.convolve(train["q90"], np.ones(100), "full")[:489] / np.minimum(np.arange(1,490),100)
    np.testing.assert_allclose(train["window_mean"], rolling, rtol=1e-12)
    np.testing.assert_allclose(train["unclipped"], .1 * np.sqrt(rolling), rtol=1e-12)
    coef = np.clip(.1 * np.sqrt(rolling), .001, .1) if method == "aes" else np.zeros(489)
    np.testing.assert_allclose(train["lambda"], coef, rtol=1e-12)
    expected = np.arange(0, HORIZON+1, 10_000)
    np.testing.assert_array_equal(ev["target_step"], expected)
    np.testing.assert_array_equal(ev["step"], np.minimum((expected + 2047)//2048*2048, HORIZON))
    episodes = np.stack([ev[f"episode_{i}"] for i in range(10)])
    np.testing.assert_allclose(episodes.mean(axis=0), ev["mean_return"], atol=1e-9)
    assert not np.any(cfg["base_friction"])
    for i, begin in enumerate([0] + CHANGES):
        rng = np.random.default_rng(i)
        a, b = (rng.uniform(.7,1.3), rng.uniform(.5,1.5)) if i else (1.,1.)
        mask = (ev["step"] >= begin) & (ev["step"] < (CHANGES + [HORIZON+1])[i])
        np.testing.assert_allclose(ev["mass_scale"][mask], a, rtol=1e-12)
        np.testing.assert_allclose(ev["friction_scale"][mask], b, rtol=1e-12)
    return train, ev


def replay(traces):
    # 固定同一组实测代理，分别改变平滑方式和系数尺度。
    q = np.stack([trace["q90"] for trace in traces])
    ema = q.copy()
    for j in range(1, q.shape[1]):
        ema[:, j] = .95 * ema[:, j-1] + .05 * q[:, j]
    prefix_mean = ema.cumsum(axis=1) / np.arange(1, q.shape[1] + 1)
    rolling = np.stack([trace["window_mean"] for trace in traces])
    rows = []
    for name, signal in [("ema_prefix", prefix_mean), ("window100", rolling)]:
        for kappa in [1., .1]:
            raw = kappa * np.sqrt(signal)
            rows.append(dict(smoother=name, kappa=kappa, n=raw.size, raw_min=raw.min(),
                             raw_max=raw.max(), at_upper=int((raw >= .1).sum()),
                             at_lower_001=int((raw <= .001).sum())))
    return rows


def events_for(ev, window, seed, method):
    x, y = ev["step"], ev["mean_return"]
    rows = []
    for cp, end in zip(CHANGES, CHANGES[1:] + [HORIZON]):
        before = y[x < cp][-window:]
        assert len(before) == window
        threshold = before.mean()
        mask = (x >= cp) & (x < end if end < HORIZON else x <= end)
        steps, values = x[mask], y[mask]
        assert len(steps) > 0
        # 只使用突变后的评估值，最多取最近 window 个值，时间记在窗口末端。
        smooth = np.array([values[max(i+1-window, 0):i+1].mean() for i in range(len(values))])
        idx = np.flatnonzero(smooth >= threshold)
        ok = bool(len(idx))
        first = int(steps[idx[0]]) if ok else None
        rows.append(dict(method=method, seed=seed, window=window, change=cp, stop=end,
                         threshold=threshold, first_post_step=int(steps[0]), first_post_return=values[0],
                         first_post_pass=int(bool(smooth[0] >= threshold)), recovered=int(ok),
                         recovery_step=first, delay=first-cp if ok else None,
                         capped_delay=(first if ok else end)-cp, max_post_smoothed=smooth.max()))
    return rows


def describe(train, ev, events):
    a = train["lambda"]
    returns = ev["mean_return"]
    x = ev["step"]
    w = events[0]["window"]
    return dict(method=events[0]["method"], seed=events[0]["seed"], window=w,
                recovery_pct=sum(e["capped_delay"] for e in events) / HORIZON * 100,
                successful_only_pct=sum(e["delay"] for e in events if e["recovered"]) / HORIZON * 100,
                recovered=sum(e["recovered"] for e in events),
                first_post_pass=sum(e["first_post_pass"] for e in events),
                mean_return=np.trapz(returns, x) / HORIZON,
                last10_return=returns[-10:].mean(), final_return=returns[-1],
                lambda_min=a.min(), lambda_max=a.max(), lambda_mean=a.mean(),
                lambda_first=a[0], lambda_last=a[-1], lambda_upper=int((a==.1).sum()),
                lambda_lower=int((a==.001).sum()), entropy_last=train["entropy"][-1])


def main(root, output):
    output.mkdir(parents=True, exist_ok=True)
    events, scores, responses, summary = [], [], [], []
    traces = []
    for seed in SEEDS:
        pair = {}
        for method in METHODS:
            train, ev = check(root, method, seed)
            pair[method] = [train["q90"][0]] + [ev[f"episode_{i}"][0] for i in range(10)]
            for w in [10, 1]:
                record = events_for(ev, w, seed, method)
                scores.append(describe(train, ev, record))
                events.extend(record)
            if method == "aes":
                traces.append(train)
                for cp in CHANGES:
                    t, coef, proxy = train["step"], train["lambda"], train["q90"]
                    pre = (t > cp - 20_000) & (t < cp)
                    post = (t >= cp) & (t < cp + 20_000)
                    responses.append(dict(seed=seed, change=cp, lambda_before=coef[pre].mean(),
                                          lambda_after=coef[post].mean(), q90_before=proxy[pre].mean(),
                                          q90_after=proxy[post].mean(),
                                          change_in_lambda=coef[post].mean()-coef[pre].mean()))
        np.testing.assert_allclose(pair["ppo"], pair["aes"], rtol=0, atol=0)
    for w in [10, 1]:
        for method in METHODS:
            rows = [r for r in scores if r["window"] == w and r["method"] == method]
            rec = np.array([r["recovery_pct"] for r in rows])
            mean = rec.mean()
            paper = 9.4 if method == "ppo" else 6.1
            s = dict(method=method, window=w, recovery_pct=mean,
                     sd_pct=rec.std(ddof=1), paper_pct=paper, difference_pp=mean-paper,
                     successful_only_pct=np.mean([r["successful_only_pct"] for r in rows]),
                     recovered=sum(r["recovered"] for r in rows),
                     first_post_pass=sum(r["first_post_pass"] for r in rows),
                     n_events=20, mean_return=np.mean([r["mean_return"] for r in rows]),
                     last10_return=np.mean([r["last10_return"] for r in rows]),
                     lambda_min=min(r["lambda_min"] for r in rows),
                     lambda_max=max(r["lambda_max"] for r in rows),
                     lambda_mean=np.mean([r["lambda_mean"] for r in rows]),
                     lambda_first=np.mean([r["lambda_first"] for r in rows]),
                     lambda_last=np.mean([r["lambda_last"] for r in rows]),
                     lambda_upper=sum(r["lambda_upper"] for r in rows),
                     lambda_lower=sum(r["lambda_lower"] for r in rows))
            summary.append(s)
            print(json.dumps(s))
    save(output / "events.csv", events)
    save(output / "seed_metrics.csv", scores)
    save(output / "summary.csv", summary)
    save(output / "responses.csv", responses)
    save(output / "replay.csv", replay(traces))
    print("Positive lambda changes in local means", sum(r["change_in_lambda"] > 0 for r in responses), "/ 20")


if __name__ == "__main__":
    command = argparse.ArgumentParser()
    command.add_argument("--root", type=Path, default=Path("hopper_runs"))
    command.add_argument("--output", type=Path, default=Path("metrics"))
    options = command.parse_args()
    main(options.root, options.output)
