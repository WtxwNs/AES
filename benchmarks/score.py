import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .protocol import (
    BATCHES, DATA, DEFAULTS, DRIFTS, EPISODES, HEADER, NAMES, PROFILES, STEPS, TASKS,
    check_config, labels, manifest, run_name,
)


@dataclass(frozen=True)
class Curve:
    steps: np.ndarray
    alpha: np.ndarray
    returns: np.ndarray
    auc: float


def read_curves(path, algo, profile):
    steps = np.arange(0, STEPS + 1, PROFILES[profile].every)
    expected = {(batch, method, drift) for batch in BATCHES[algo]
                for method in labels(algo, batch) for drift in DRIFTS}
    found = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != HEADER:
            raise ValueError(path)
        for key, rows in groupby(reader, lambda r: tuple(r[:3])):
            if key in found or key not in expected:
                raise ValueError((path, key))
            samples = np.asarray([r[3:] for r in rows], dtype=np.float64)
            if samples.shape != (len(steps), EPISODES + 2) or not np.isfinite(samples).all():
                raise ValueError((path, key, samples.shape))
            np.testing.assert_array_equal(samples[:, 0], steps)
            returns = samples[:, 2:].mean(axis=1)
            area = float(np.trapezoid(returns, steps)) / 1.e6
            found[key] = Curve(steps, samples[:, 1], returns, area)
    if found.keys() != expected:
        raise ValueError((path, expected - found.keys()))
    return found


def load(algo, root=DATA):
    info = manifest(algo, root)
    records = {}
    for profile in PROFILES:
        for task in TASKS:
            configs = {}
            for batch in BATCHES[algo]:
                name = run_name(algo, batch, task, profile)
                config = info["runs"][name]["config"]
                configs[batch] = check_config(config, algo, batch, task, profile)
            for batch, (recipe, _) in BATCHES[algo].items():
                if configs[recipe] != configs[batch]:
                    raise ValueError((algo, profile, task, recipe, batch))
            records[profile, task] = read_curves(root / algo / profile / f"{task}.csv", algo, profile)
    return records


@dataclass(frozen=True)
class Comparison:
    algo: str
    recipe: str
    batch: str
    method: str
    areas: np.ndarray

    @property
    def weighted(self):
        # 两个训练种子等权。种子 42 的两种分段设置各占四分之一。
        return sum(p.weight * a for p, a in zip(PROFILES.values(), self.areas, strict=True))

    @property
    def gain(self):
        base, aes = self.weighted.mean(axis=(0, 1))
        if base <= 0:
            raise ValueError((self.algo, self.recipe, base))
        return 100 * (aes / base - 1)

    def row(self, values):
        base, aes = values
        return {
            "algorithm": NAMES[self.algo], "recipe": self.recipe, "batch": self.batch,
            "schedule": self.method, "default": DEFAULTS[self.algo],
            "default_auc_M": f"{base:.9f}", "aes_auc_M": f"{aes:.9f}",
            "gain_pct": f"{100 * (aes / base - 1):.8f}" if base > 0 else "",
        }

    def overall(self):
        return self.row(self.weighted.mean(axis=(0, 1)))


def compare(algo, records):
    scores = []
    for batch, (recipe, methods) in BATCHES[algo].items():
        for method in methods.split():
            # 先在相同训练配置、种子、任务和漂移下配对，再汇总 AUC。
            areas = np.array([
                [[[records[p, t][recipe, DEFAULTS[algo], d].auc,
                   records[p, t][batch, method, d].auc] for d in DRIFTS] for t in TASKS]
                for p in PROFILES
            ])
            scores.append(Comparison(algo, recipe, batch, method, areas))
    return sorted(scores, key=lambda score: score.gain, reverse=True)


def trace(records, choice, task, profile, drift):
    curves = records[profile, task]
    return (curves[choice.recipe, DEFAULTS[choice.algo], drift],
            curves[choice.batch, choice.method, drift])


def tables(rankings):
    output = defaultdict(list)
    for ranking in rankings:
        best = ranking[0]
        output["auc"].append(best.overall())
        output["candidates"].extend(r.overall() for r in ranking)
        weighted = best.weighted
        for task, pair in zip(TASKS.values(), weighted.mean(axis=1), strict=True):
            output["tasks"].append({"task": task, **best.row(pair)})
        for drift, pair in zip(DRIFTS, weighted.mean(axis=0), strict=True):
            output["drifts"].append({"drift": drift, **best.row(pair)})
        for i, (profile, config) in enumerate(PROFILES.items()):
            for j, (code, task) in enumerate(TASKS.items()):
                for k, drift in enumerate(DRIFTS):
                    output["pairs"].append({
                        "task": task, "drift": drift, "profile": profile, "seed": config.seed,
                        "segments": config.segments, "drift_seed": config.drift_seed,
                        "weight": config.weight, **best.row(best.areas[i, j, k]),
                        "source": f"data/{best.algo}/{profile}/{code}.csv",
                    })
    return output


def write_tables(folder, output):
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows in output.items():
        with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
