"""CPU-only tests for bench2. A scripted loopback server stands in for the engine. No GPU or model."""
import http.server
import json
import threading
import time
import unittest

import bench
import bench2


def event(text=None, finish=None, usage=None, key="content"):
    choice = dict(index=0, delta={key: text} if text else {}, finish_reason=finish)
    body = dict(choices=[choice])
    if usage:
        body["usage"] = usage
    return body


class Script(http.server.BaseHTTPRequestHandler):
    """Reply to every POST with the class-level script: (delay seconds, [events])."""
    script, seen = [], []
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        Script.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for delay, events in Script.script:
            time.sleep(delay)
            block = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            self.wfile.write(b"%x\r\n%s\r\n" % (len(block), block))
            self.wfile.flush()
        tail = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(tail), tail))
        self.wfile.flush()


def row(n, bursts, finish="stop", stage="timed", name="0", elapsed=None):
    data = dict(stage=stage, name=name, request_sha=name, n=n, finish=finish,
                bursts=[[a, c, "c"] for a, c in bursts], first_ms=1000 * bursts[0][0],
                elapsed=elapsed or bursts[-1][0] + 0.001)
    data["decode"] = (n - 1) / (bursts[-1][0] - bursts[0][0])
    return data


class Metrics(unittest.TestCase):
    def test_legacy_matches_bench(self):
        # Same formula as bench.report and compare_local.summarize.
        rows = [row(101, [(0.05, 4), (0.45, 396)]), row(51, [(0.05, 8), (0.30, 192)])]
        expect = (100 + 50) / (0.40 + 0.25)
        self.assertAlmostEqual(bench2.pooled_legacy(rows), expect)

    def test_strict_removes_first_burst_and_stop(self):
        # 100 content tokens plus one stop token. A quarter of the text is in the first burst.
        r = row(101, [(0.050, 100), (0.150, 100), (0.250, 100), (0.350, 100)])
        tokens, seconds = bench2.interval(r)
        self.assertAlmostEqual(tokens, 75.0)
        self.assertAlmostEqual(seconds, 0.300)
        self.assertAlmostEqual(bench2.pooled_strict([r]), 250.0)
        # The legacy figure credits all 100 tokens to the same interval.
        self.assertAlmostEqual(bench2.pooled_legacy([r]), 100 / 0.300)
        self.assertLess(bench2.pooled_strict([r]), bench2.pooled_legacy([r]))

    def test_length_finish_has_no_stop_token(self):
        r = row(100, [(0.05, 100), (0.15, 100)], finish="length")
        self.assertAlmostEqual(bench2.interval(r)[0], 50.0)

    def test_one_burst_is_unmeasurable(self):
        r = dict(stage="timed", n=8, finish="stop", bursts=[[0.05, 30, "c"]], decode=None)
        self.assertIsNone(bench2.interval(r))
        self.assertIsNone(bench2.pooled_strict([r]))

    def test_percentile_is_nearest_rank(self):
        values = list(range(1, 21))
        self.assertEqual(bench2.percentile(values, 95), 19)
        self.assertEqual(bench2.percentile(values, 50), 10)
        self.assertEqual(bench2.percentile(values, 100), 20)
        self.assertEqual(bench2.percentile([7], 95), 7)

    def test_bootstrap_is_seeded_and_brackets(self):
        rows = [row(101, [(0.05, 10), (0.05 + 0.3 + i / 100, 390)], name=str(i)) for i in range(20)]
        first = bench2.bootstrap(rows, bench2.pooled_strict, repeats=300)
        self.assertEqual(first, bench2.bootstrap(rows, bench2.pooled_strict, repeats=300))
        self.assertLessEqual(first[0], bench2.pooled_strict(rows))
        self.assertGreaterEqual(first[1], bench2.pooled_strict(rows))

    def test_paired_change(self):
        ref = [row(101, [(0.05, 10), (0.45, 390)], name=str(i)) for i in range(12)]
        new = [row(101, [(0.05, 10), (0.41, 390)], name=str(i)) for i in range(12)]
        out = bench2.paired(ref, new, repeats=200)
        self.assertEqual(out["prompts"], 12)
        self.assertAlmostEqual(out["percent"], 100 * (0.40 / 0.36 - 1))
        self.assertAlmostEqual(bench2.paired(ref, ref, repeats=50)["percent"], 0.0)
        # Different prompts never pair.
        other = [dict(r, request_sha="x" + r["name"]) for r in new]
        self.assertIsNone(bench2.paired(ref, other))

    def test_cadence(self):
        r = row(101, [(0.05, 100), (0.06, 100), (0.07, 100), (0.08, 100)])
        c = bench2.cadence([r])
        self.assertEqual(c["bursts"], 3)
        self.assertAlmostEqual(c["tokens_per_burst"], 25.0)
        self.assertAlmostEqual(c["ms_per_burst"], 10.0)

    def test_summary_counts(self):
        rows = [row(101, [(0.05, 10), (0.05 + 0.33, 390)], name="a"),
                row(101, [(0.05, 10), (0.05 + 0.30, 390)], name="b", finish="length"),
                row(101, [(0.05, 10), (0.05 + 0.50, 390)], name="c", stage="code")]
        s = bench2.summarize(rows)
        self.assertEqual((s["replies"], s["truncated"], s["tokens"]), (2, 1, 202))
        self.assertEqual(s["over"], 2)          # 303 and 333 by the legacy rule
        self.assertEqual(s["over_strict"], 1)   # 295 and 325 once the first burst is removed


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Script)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Script.seen.clear()

    def body(self):
        return bench.schedule("core")[2][2]

    def test_bursts_and_rates(self):
        usage = dict(prompt_tokens=70, completion_tokens=13, prompt_tokens_details=dict(cached_tokens=5))
        Script.script = [(0.06, [event("Hello"), event(" there")]),   # two events, one arrival
                         (0.05, [event(" friend")]),
                         (0.05, [event(" again")]),
                         (0.02, [event(finish="stop"), dict(choices=[], usage=usage)])]
        out = bench2.run(self.port, "timed", "0", self.body(), None)
        self.assertEqual(Script.seen[0], self.body())
        self.assertEqual(out["request_sha"], bench.digest(json.dumps(self.body()).encode()))
        self.assertEqual(out["answer"], "Hello there friend again")
        self.assertEqual((out["n"], out["prompt"], out["cached"], out["finish"]), (13, 70, 5, "stop"))
        self.assertEqual([b[1] for b in out["bursts"]], [11, 7, 6])
        gap = out["bursts"][-1][0] - out["bursts"][0][0]
        self.assertAlmostEqual(gap, 0.10, delta=0.03)
        self.assertAlmostEqual(out["decode"], 12 / gap, delta=0.01)  # bursts are stored to the microsecond
        self.assertGreater(out["first_ms"], 55)
        tokens, seconds = bench2.interval(out)
        self.assertAlmostEqual(tokens, 12 * 13 / 24)
        self.assertAlmostEqual(seconds, gap)
        self.assertGreater(out["elapsed"], out["bursts"][-1][0])

    def test_reasoning_is_not_answer(self):
        usage = dict(prompt_tokens=9, completion_tokens=6)
        Script.script = [(0.01, [event("plan", key="reasoning_content")]),
                         (0.01, [event("Yes")]),
                         (0.01, [event(finish="stop", usage=usage)])]
        out = bench2.run(self.port, "check", "0", self.body(), "Yes")
        self.assertEqual((out["answer"], out["reasoning"], out["check"]), ("Yes", 4, True))
        self.assertEqual([b[2] for b in out["bursts"]], ["r", "c"])

    def test_error_event_raises(self):
        Script.script = [(0.0, [dict(error=dict(message="busy"))])]
        with self.assertRaises(RuntimeError):
            bench2.run(self.port, "timed", "0", self.body(), None)

    def test_missing_usage_raises(self):
        Script.script = [(0.0, [event("partial")])]
        with self.assertRaises(RuntimeError):
            bench2.run(self.port, "timed", "0", self.body(), None)

    def test_start_barrier(self):
        usage = dict(prompt_tokens=9, completion_tokens=3)
        Script.script = [(0.0, [event("a")]), (0.01, [event("b", finish="stop", usage=usage)])]
        at = time.monotonic() + 0.15
        bench2.run(self.port, "timed", "0", self.body(), None, start_at=at)
        self.assertGreaterEqual(time.monotonic(), at)


if __name__ == "__main__":
    unittest.main()
