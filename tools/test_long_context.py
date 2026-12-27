"""CPU-only boundary and arithmetic checks for the two long-context layouts."""
import hashlib
from pathlib import Path
import unittest

from long_context import DIGEST, LONG, body, fixture, grade, verify
from long_results import summarize


def sample(n):
    groups = []
    for phase in LONG:
        rows = []
        for i in range(n):
            rows.append(dict(worker=i, answer=fixture(n, phase, i)[1], finish="stop",
                             prompt=1048576 // n - 512, cached=1048576 // n - 528,
                             tokens=24, start=1, first=1.1, last=1.9, end=2))
        groups.append(dict(phase=phase, seconds=1.5, rows=rows))
    return groups


class LongContext(unittest.TestCase):
    def test_fixtures(self):
        for n in DIGEST:
            self.assertEqual(verify(n), DIGEST[n])
            self.assertNotIn("seed", body(n, "code", 0))
            self.assertEqual(body(n, "cached", 1)["seed"], 8111)
            self.assertEqual(body(n, "repeat", 2), body(n, "edit", 2))
            self.assertEqual(body(n, "cold", 0), body(n, "cached", 0))
            for phase in LONG:
                for i in range(n):
                    own = fixture(n, phase, i)[1]
                    other = fixture(n, phase, (i + 1) % n)[1]
                    self.assertEqual(grade(n, phase, i, own, "stop"), (True, False))
                    self.assertEqual(grade(n, phase, i, other, "stop"), (False, True))
                    self.assertEqual(grade(n, phase, i, own, "length"), (False, False))

    def test_rate_denominators(self):
        for n in DIGEST:
            data = sample(n)
            data[0]["seconds"] = 300
            data[1]["seconds"] = 3.5
            result = summarize(n, data)
            self.assertEqual(result["warm_aggregate"], n * 12)
            self.assertEqual(result["equal_share"], 12)
            self.assertEqual(result["worker_rates"], [24] * n)

    def test_bad_wave(self):
        for field, replacement in (("cached", 1), ("prompt", 1024), ("worker", 1),
                                   ("first", 1.9), ("answer", ""), ("finish", "length")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = sample(4)
                data[1]["rows"][0][field] = replacement
                summarize(4, data)
        with self.assertRaises(ValueError):
            summarize(8, sample(8)[:-1])

    def test_patches(self):
        root = Path(__file__).resolve().parents[1] / "patches" / "long"
        for name, digest in [
            ("host-direct", "75fcd438ae74aa97d313e4db140b8def67580c71f8e630675f1c89d9ebfc9974"),
            ("draft-restore", "99952ed3a32343b6579e87c437c3fd6b7c5aff1bb687d67367b2307340a1c6d2"),
            ("matrix", "2deb13ed608c4cb0fa7e6297643052fbd0fe8640e66ce22bc485d14052bd5e33"),
        ]:
            self.assertEqual(hashlib.sha256((root / (name + ".patch")).read_bytes()).hexdigest(), digest)
