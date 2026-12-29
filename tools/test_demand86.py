"""Offline consistency checks for the separate 310 W scorecard."""
import csv
from pathlib import Path
import unittest

from demand86_scores import TRIALS, WARM

ROOT = Path(__file__).resolve().parents[1]


class Demand86Test(unittest.TestCase):
    def test_aggregate(self):
        with (ROOT / "results/demand86.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(tuple(r["trial"] for r in rows), TRIALS)
        for r in rows:
            self.assertEqual((int(r["workers"]), int(r["context_each"])), (8, 131072))
            self.assertEqual(int(r["warm_tokens"]), 8 * 190)
            self.assertEqual((r["long_pass"], r["short_pass"]), ("40", "22"))
            duration = float(r["warm_s"])
            self.assertEqual(round(1520 / duration, 2), float(r["aggregate_tps"]))
            # Bound the inferred wall time given rounding of the four wave rates.
            def wall(delta):
                return sum(8 * n / (float(r[k + "_tps"]) + delta)
                           for k, n in zip(WARM, (24, 24, 71, 71)))
            self.assertLessEqual(wall(.005), duration)
            self.assertGreaterEqual(wall(-.005), duration)
        best = max(rows, key=lambda r: float(r["aggregate_tps"]))
        self.assertEqual(best["trial"], "WIDE-B")
        for name in ("README.md", "DEMAND86.md"):
            self.assertIn(best["aggregate_tps"], (ROOT / name).read_text())
