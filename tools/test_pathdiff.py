"""CPU-only tests for pathdiff on synthetic engine log lines."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import pathdiff
from test_roundlog import dist, rounds


def request(req, tokens, **change):
    empty = {k: [] for k in ("kind", "pos", "ctr", "rows", "offered", "acc", "emit", "term", "next",
                             "next_rank", "slen", "scnt", "us_pre", "us_width", "us_submit", "us_accept",
                             "us_host", "us_advance", "gpu_gap", "gpu_draft", "gpu_wait", "gpu_verify",
                             "gpu_accept", "u", "has_tree", "node_tok", "node_par", "node_dep",
                             "node_mass", "node_rank", "node_src", "path", "prob")}
    return ("HFROUNDS", rounds(req=req, n=0, bad=0, temperature=0, first=tokens[0], out=tokens[1:],
                               **empty) | change)


def row(req, at, token, logit, path="plain", ids=(7, 3, 9)):
    return ("HFDIST", dist(req=req, at=at, round=at - 1, token=token, temperature=0, path=path,
                           id=list(ids), logit=list(logit), prob=[1.0] + [0.0] * (len(ids) - 1),
                           node_tok=[], node_par=[], node_dep=[], cand=[], q=[]))


class PathDiff(unittest.TestCase):
    def write(self, *lines):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "engine.log"
        path.write_text("".join(f"{tag} {json.dumps(x)}\n" for tag, x in lines))
        return str(path)

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = pathdiff.main(list(argv))
        return code, out.getvalue()

    def logs(self):
        """Request 0 parts at position 3. Request 1 stays equal. Request ids differ between the logs."""
        plain = self.write(
            request(1, [5, 7, 7, 7, 7]), request(2, [5, 7]),
            row(1, 1, 7, (20, 18, 10)), row(1, 2, 7, (20, 18, 10)), row(1, 3, 7, (20, 19.75, 10)),
            row(1, 4, 7, (20, 18, 10)), row(2, 1, 7, (20, 18, 10)))
        tree = self.write(
            request(4, [5, 7, 7, 3, 9]), request(6, [5, 7]),
            row(4, 1, 7, (20, 18.5, 11), "tree", (7, 3, 8)), row(4, 3, 3, (20.25, 20, 10), "tree", (3, 7, 9)),
            row(4, 4, 9, (30, 18, 10), "tree"), row(6, 1, 7, (20, 18, 10), "tree"))
        return plain, tree

    def test_align(self):
        plain, tree = self.logs()
        (left, bad), (right, _) = pathdiff.requests(plain), pathdiff.requests(tree)
        self.assertEqual((len(left), len(right), bad), (2, 2, 0))
        r = pathdiff.align(left[0], right[0])
        # Position 2 has no tree record. Position 4 follows different tokens.
        self.assertEqual([x["at"] for x in r["rows"]], [1, 3])
        self.assertEqual((r["split"], r["tokens"], r["picked"], r["margins"]), (3, 3, (7, 3), (.25, .25)))
        first, last = r["rows"]
        # Only ids 7 and 3 are in both lists: differences 0 and 0.5.
        self.assertEqual((first["n"], first["max"], first["mean"], first["spread"]), (2, .5, .25, .25))
        self.assertAlmostEqual(first["rms"], math.sqrt(.125))
        self.assertEqual((last["n"], last["max"]), (3, .5))
        same = pathdiff.align(left[1], right[1])
        self.assertEqual((same["split"], same["tokens"], same["rows"][0]["max"]), (None, 2, 0))

    def test_edges(self):
        a = (request(1, [5, 7, 7])[1], {2: row(1, 2, 7, (3, 1), ids=(7, 3))[1]})
        b = (request(1, [5, 7, 9])[1], {})
        self.assertEqual(pathdiff.align(a, b)["margins"], (2, None))    # accepted inside a round
        self.assertEqual(pathdiff.align(a, (request(1, [6])[1], {}))["split"], 0)
        shorter = pathdiff.align(a, (request(1, [5, 7])[1], a[1]))
        self.assertEqual((shorter["split"], shorter["rows"], shorter["length"]), (None, [], (3, 2)))
        self.assertIsNone(pathdiff.compare(row(1, 1, 7, (1,), ids=(7,))[1], row(1, 1, 8, (1,), ids=(8,))[1]))
        self.assertEqual(pathdiff.margin(row(1, 1, 7, (1,), ids=(7,))[1]), math.inf)

    def test_growth(self):
        rows = [dict(at=p, max=2 * p**.5, rms=p**.5, spread=1.0) for p in range(1, 41)]
        self.assertAlmostEqual(pathdiff.slope(rows), .5)
        self.assertIsNone(pathdiff.slope(rows[:1]))
        self.assertIsNone(pathdiff.slope([rows[3], rows[3]]))
        buckets = pathdiff.growth(rows)
        self.assertEqual([b[:3] for b in buckets],
                         [(1, 1, 1), (2, 2, 1), (3, 4, 2), (5, 8, 4), (9, 16, 8), (17, 32, 16), (33, 40, 8)])
        self.assertAlmostEqual(buckets[2][4], math.sqrt(3.5))

    def test_report(self):
        plain, tree = self.logs()
        code, text = self.run_main(plain, tree, "--positions")
        self.assertEqual(code, 0)
        for part in ("parts at 3: 7 / 3, top-two margin 0.25000 / 0.25000", "same tokens",
                     "2 requests, 1 part, 5 equal tokens", "3 positions compared, 1 with identical"):
            self.assertIn(part, text)
        code, text = self.run_main(plain, tree, "--json")
        self.assertEqual([json.loads(x)["split"] for x in text.splitlines()], [3, None])

    def test_refuses_logs_that_do_not_match(self):
        plain, _ = self.logs()
        self.assertEqual(self.run_main(plain, self.write(request(1, [5])))[0], 2)
        other = self.write(request(1, [5], top_k=64), request(2, [5]))
        self.assertEqual(self.run_main(plain, other)[0], 2)
        # A seed matters only when something is drawn: a client that sends none gets a new one per run.
        drawn = [self.write(request(1, [5], temperature=.6, seed=s), request(2, [5])) for s in (3, 4)]
        self.assertEqual(self.run_main(*drawn)[0], 2)
        greedy = [self.write(request(1, [5], seed=s), request(2, [5])) for s in (3, 4)]
        self.assertNotEqual(self.run_main(*greedy)[0], 2)
        self.assertEqual(self.run_main(plain, self.write())[0], 2)
        self.assertEqual(self.run_main(plain, self.write(("HFROUNDS", rounds())))[0], 2)    # no "out"


if __name__ == "__main__":
    unittest.main()
