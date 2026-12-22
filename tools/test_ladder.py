"""CPU-only tests for ladder.py. A scripted server on a port the system picks; no engine, no network."""
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import ladder


class Fake(BaseHTTPRequestHandler):
    busy = 0          # answer this many requests with 503 first
    cut = 0           # close this many streams after the first chunk, without the final event
    seen = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Fake.lock:
            refuse = Fake.busy > 0
            Fake.busy -= refuse
            if not refuse:
                Fake.seen.append(body)
        if refuse:
            self.send_response(503)
            self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(b'{"error":"server busy: request queue is full"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with Fake.lock:
            cut = Fake.cut > 0
            Fake.cut -= cut
        for text in ("one ", "two ", "three"):
            event = dict(choices=[dict(delta=dict(content=text))])
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
            threading.Event().wait(0.002)
            if cut:
                self.wfile.write(b"data: {not json\n\n")
                return
        last = dict(choices=[dict(delta={}, finish_reason="stop")],
                    usage=dict(prompt_tokens=11, completion_tokens=4, prompt_tokens_details=dict(cached_tokens=3)))
        self.wfile.write(b"data: " + json.dumps(last).encode() + b"\n\ndata: [DONE]\n\n")


class Ladder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Fake.busy, Fake.cut, Fake.seen = 0, 0, []

    def test_same_requests_at_every_level(self):
        chats = ladder.tasks()
        self.assertEqual(len(chats), 60)
        self.assertEqual(len({json.dumps(t[2], sort_keys=True) for t in chats}), 60)
        two = ladder.tasks(2)
        self.assertEqual([t[2] for t in two[:60]], [t[2] for t in chats])
        self.assertEqual(len({json.dumps(t[2], sort_keys=True) for t in two}), 120)
        parts = ladder.share(chats, 8)
        self.assertEqual(sorted(len(p) for p in parts), [7] * 4 + [8] * 4)
        self.assertEqual(sorted(t[1] for p in parts for t in p), sorted(t[1] for t in chats))

    def test_levels_send_everything_once(self):
        for clients in (1, 4):
            Fake.seen = []
            rows = ladder.drive(self.port, clients, 1, io.StringIO())
            self.assertEqual(len(rows), 60)
            self.assertEqual({r["client"] for r in rows}, set(range(clients)))
            self.assertEqual(sorted(json.dumps(b, sort_keys=True) for b in Fake.seen),
                             sorted(json.dumps(t[2], sort_keys=True) for t in ladder.tasks()))
            result = ladder.summary(rows, clients)
            self.assertEqual((result["replies"], result["errors"], result["tokens"]), (60, 0, 240))
            self.assertEqual((result["prompt_tokens"], result["cached_tokens"]), (660, 180))
            self.assertAlmostEqual(result["aggregate"], 240 / result["window_s"])
            self.assertTrue(all(0 <= r["start"] <= r["end"] for r in rows))

    def test_full_queue_is_retried_and_counted(self):
        Fake.busy = 2
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "level.jsonl"
            code = ladder.main([str(path), "--port", str(self.port), "--clients", "2"])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(sum(r["retries"] for r in rows), 2)
        self.assertEqual(ladder.summary(rows, 2)["retries"], 2)
        self.assertGreaterEqual(max(r["end"] - r["start"] for r in rows), 1)    # the wait is inside the window

    def test_levels_get_their_own_files_and_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.jsonl"
            self.assertEqual(ladder.main([str(path), "--port", str(self.port), "--levels", "4,1"]), 0)
            files = sorted(p.name for p in Path(folder).iterdir())
            four = [json.loads(line) for line in (Path(folder) / "run-c4.jsonl").read_text().splitlines()]
            one = [json.loads(line) for line in (Path(folder) / "run-c1.jsonl").read_text().splitlines()]
        self.assertEqual(files, ["run-c1.jsonl", "run-c4.jsonl"])
        self.assertEqual(({r["client"] for r in four}, {r["client"] for r in one}), ({0, 1, 2, 3}, {0}))
        self.assertEqual(len({r["request_sha"] for r in four + one}), 120)      # no request sent twice
        self.assertEqual({r["name"].split(":")[0] for r in four}, {"0"})
        self.assertEqual({r["name"].split(":")[0] for r in one}, {"1"})

    def test_errors_are_rows_not_crashes(self):
        Fake.busy = 5
        rows = ladder.drive(self.port, 1, 1, io.StringIO(), retries=0)
        result = ladder.summary(rows, 1)
        self.assertEqual((result["errors"], result["replies"]), (5, 55))

    def test_broken_stream_is_an_error_row(self):
        Fake.cut = 3
        rows = ladder.drive(self.port, 2, 1, io.StringIO())
        result = ladder.summary(rows, 2)
        self.assertEqual(len(rows), 60)
        self.assertEqual((result["errors"], result["replies"]), (3, 57))

    def test_first_request_refused_keeps_the_common_start(self):
        Fake.busy = 1
        import time
        ahead = time.monotonic() + 1.5
        rows = ladder.drive(self.port, 1, 1, io.StringIO(), start_at=ahead)
        self.assertTrue(all(r["start"] >= 0 for r in rows))
        self.assertLess(ladder.summary(rows, 1)["window_s"], 2.5)      # one retry second, not the wait before the start

    def test_summary_of_nothing(self):
        self.assertEqual(ladder.summary([dict(error="x")], 3), dict(clients=3, replies=0, errors=1, retries=0))


if __name__ == "__main__":
    unittest.main()
