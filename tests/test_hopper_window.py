import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "hopper_window100"
sys.path.insert(0, str(ROOT / "experiments" / "hopper"))
from measure import main, read_table


class HopperRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(dir=ROOT, prefix="runs_check_")
        cls.addClassCleanup(folder.cleanup)
        cls.data = Path(folder.name)
        with ZipFile(RESULTS / "logs.zip") as records:
            records.extractall(cls.data)

    def test_minibatch_schedule(self):
        folder = self.data / "default"
        cfg = json.loads((folder / "run.json").read_text())["args"]
        trace = read_table(folder / "aes_updates.csv")
        n = cfg["num_iterations"] * cfg["num_minibatches"] * cfg["update_epochs"]
        self.assertEqual(n, 10_000)
        np.testing.assert_array_equal(trace["update"], np.arange(1, n + 1))
        np.testing.assert_array_equal(trace["env_step"], np.repeat(np.arange(1, 101)*1000, 100))
        mean = np.cumsum(trace["ema"]) / trace["update"]
        raw = cfg["aes_kappa"] * np.sqrt(mean)
        np.testing.assert_allclose(trace["prefix_mean"], mean, rtol=1e-12)
        np.testing.assert_allclose(trace["unclipped"], raw, rtol=1e-12)
        np.testing.assert_allclose(trace["lambda"], np.clip(raw, cfg["aes_lambda_min"], cfg["aes_lambda_max"]))
        self.assertEqual(np.count_nonzero(raw >= .1), n)

    def test_recomputed_metrics(self):
        output = self.data / "metrics"
        main(self.data, output)
        for filename in ["events.csv", "seed_metrics.csv", "summary.csv", "responses.csv", "replay.csv"]:
            with (RESULTS / filename).open(newline="") as f:
                expected = list(csv.DictReader(f))
            with (output / filename).open(newline="") as f:
                actual = list(csv.DictReader(f))
            self.assertEqual(len(actual), len(expected))
            for row, ref in zip(actual, expected):
                self.assertEqual(row.keys(), ref.keys())
                for field, value in ref.items():
                    if field in {"method", "smoother"} or not value:
                        self.assertEqual(row[field], value)
                    else:
                        self.assertAlmostEqual(float(row[field]), float(value), places=8)
        with (output / "summary.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                missed = int(row["n_events"]) - int(row["recovered"])
                self.assertAlmostEqual(float(row["recovery_pct"]) - float(row["successful_only_pct"]), 4 * missed)
