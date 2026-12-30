import csv
from dataclasses import asdict

import numpy as np
import pytest

from benchmarks.protocol import BATCHES, DEFAULTS, DRIFTS, NAMES, PROFILES, ROOT, TASKS, labels, manifest
from benchmarks.score import compare, load, tables, trace
from benchmarks.train import MODELS, jobs, restore_rule
from driftlab.presets import SELECTED, selected_rule


def rows(name):
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("algo", NAMES)
def test_recorded_comparison(algo):
    records = load(algo)
    ranking = compare(algo, records)
    choice = ranking[0]
    assert (choice.batch, choice.method) == SELECTED[algo]
    assert choice.areas.shape == (3, 5, 4, 2)
    assert all(entry.areas.shape == choice.areas.shape for entry in ranking)
    for name, calculated in tables([ranking]).items():
        expected = [r for r in rows(name) if r["algorithm"] == NAMES[algo]]
        assert len(expected) == len(calculated)
        for actual, recorded in zip(calculated, expected, strict=True):
            assert {k: str(v) for k, v in actual.items()} == recorded
    # 分别平均同一种子下的场景，再平均两个种子。
    five, ten, six = choice.areas.mean(axis=(1, 2))
    np.testing.assert_allclose(choice.weighted.mean(axis=(0, 1)), ((five + ten) / 2 + six) / 2)
    assert len({(r["profile"], r["task"], r["drift"]) for r in tables([ranking])["pairs"]}) == 60


@pytest.mark.parametrize("algo", NAMES)
def test_training_manifest(algo):
    data = manifest(algo)
    assert set(MODELS[algo]) == set(data["rules"]) == set(BATCHES[algo])
    assert len(data["runs"]) == len(BATCHES[algo]) * len(PROFILES) * len(TASKS)
    for group in BATCHES[algo]:
        assert list(data["rules"][group]) == labels(algo, group)
        for name, spec in data["rules"][group].items():
            assert name == spec["name"]
            assert asdict(restore_rule(spec)) == spec
        cfg, (catalog, model) = next(jobs(algo, "hc", "six", batch=group))
        assert cfg.labels == list(catalog) == labels(algo, group)
        assert model == MODELS[algo][group]
    batch, rule = SELECTED[algo]
    assert asdict(selected_rule(algo)) == data["rules"][batch][rule]
    pair = list(jobs(algo, "hopper", "five"))
    assert [config.labels for config, _ in pair] == [[DEFAULTS[algo]], [rule]]
    assert all(config.patterns == list(DRIFTS) and config.steps == 150_000 for config, _ in pair)


def test_homepage_trace():
    records = load("ppo")
    best = compare("ppo", records)[0]
    default, aes = trace(records, best, "hc", "five", "abrupt")
    assert (round(default.auc, 2), round(aes.auc, 2)) == (235.69, 328.38)
    assert len(aes.steps) == len(default.steps) == 16
    assert (round(default.returns[9]), round(aes.returns[9])) == (-5, 2737)
    assert np.all(default.alpha == 0)
    assert np.all(aes.alpha > 0) and np.ptp(aes.alpha) > .01


def test_scope():
    assert len(rows("candidates")) == 86
    assert len(rows("pairs")) == 240
    assert all((ROOT / r["source"]).is_file() for r in rows("pairs"))
    assert sum(len(manifest(a)["runs"]) for a in NAMES) == 285
