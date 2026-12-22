"""CPU-only tests for isolate. A scripted server on a port the system picks stands in for the engine."""
import contextlib
import http.server
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import isolate as iso

FACT = re.compile(r"the (\w+-\d\d [a-z ]+) is ([A-Z]+-\d{4})\.")


def facts(body):
    """{key: value} of the dossier in a request."""
    return dict(FACT.findall(body["messages"][1]["content"]))


def asked(body):
    return next((k for k in facts(body) if k in body["messages"][-1]["content"]), None)


def good(server, body):
    """Answers from the conversation it was sent, and calls the tool when there is one."""
    if body.get("tools"):
        return dict(calls=[("lookup", json.dumps(dict(key=asked(body))))])
    if asked(body) is None:
        return dict(text="\n".join(f"{k}: {v}" for k, v in facts(body).items()), slow=True)
    return dict(text=f"It is {facts(body)[asked(body)]}.")


class Fake(http.server.ThreadingHTTPServer):
    """`script(server, body)` returns a dict: text, calls [(name, arguments text)], slow, status, headers, cut, usage.

    Cached tokens are those of the longest run of leading messages that some earlier request had too.
    """
    daemon_threads = True
    request_queue_size = 64     # With the default of 5 a wave of 8 can wait a second for its connection.

    def __init__(self, script=good, together=1, keep=True):
        super().__init__(("127.0.0.1", 0), Handler)
        self.script, self.together, self.keep = script, together, keep
        self.lock = threading.Condition()
        self.bodies, self.known, self.active, self.peak, self.left, self.faults = [], set(), 0, 0, 0, []
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()

    def handle_error(self, *args):
        if not isinstance(sys.exception(), ConnectionError):
            self.faults.append(repr(sys.exception()))

    def usage(self, body):
        def tokens(messages):
            return sum(len(json.dumps(m)) for m in messages) // 4
        runs = [json.dumps([body.get("tools"), body["messages"][:n]]) for n in range(1, len(body["messages"]) + 1)]
        with self.lock:
            hit = max((n for n, run in enumerate(runs, 1) if run in self.known), default=0)
            self.known.update(runs if self.keep else [])
        return dict(prompt_tokens=tokens(body["messages"]), completion_tokens=9,
                    prompt_tokens_details=dict(cached_tokens=tokens(body["messages"][:hit])))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, block):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(block), block))
        self.wfile.flush()

    def event(self, **event):
        self.send(b"data: " + json.dumps(event).encode() + b"\n\n")

    def delta(self, finish=None, **part):
        self.event(choices=[dict(index=0, delta=part, finish_reason=finish)])

    def do_POST(self):
        server, size = self.server, int(self.headers["Content-Length"])
        data = self.rfile.read(size)
        if len(data) < size:        # The client stopped its run while it was sending.
            return
        body = json.loads(data)
        with server.lock:
            server.bodies.append(body)
            server.active += 1
            server.peak = max(server.peak, server.active)
            server.lock.notify_all()
            if server.together > 1:     # Holds the wave until all have arrived.
                server.lock.wait_for(lambda: server.peak >= server.together, 5)
        try:
            self.reply(server, body)
        except ConnectionError:         # Clients that leave are part of the tests.
            with server.lock:
                server.left += 1
                server.lock.notify_all()
        finally:
            with server.lock:
                server.active -= 1

    def reply(self, server, body):
        out = server.script(server, body)
        if out.get("status"):
            self.send_response(out["status"])
            for name, value in dict(out.get("headers", {}), **{"Content-Length": "4"}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(b"busy")
            return
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.delta(role="assistant", content="")
        self.send(b": keep-alive\n\n")
        usage = server.usage(body)
        text = out.get("text", "")
        if text:
            self.delta(content=text[:12])
        for _ in range(500 if out.get("slow") else 0):      # Goes on until the client leaves, 5 s at most.
            time.sleep(0.01)
            self.delta(content=" ")
        if text[12:]:
            self.delta(content=text[12:])
        for i, (name, arguments) in enumerate(out.get("calls", [])):
            self.delta(tool_calls=[dict(index=i, id=f"id-{i}", type="function", function=dict(name=name, arguments=arguments[:5]))])
            self.delta(tool_calls=[dict(index=i, function=dict(arguments=arguments[5:]))])
        if not out.get("cut"):
            self.delta(finish="tool_calls" if out.get("calls") else "stop")
            fresh = usage["prompt_tokens"] - usage["prompt_tokens_details"]["cached_tokens"]
            self.event(choices=[], usage=dict(usage, **out.get("usage", {})), timings=dict(prompt_ms=fresh / 1000, predicted_ms=1.0))
            self.send(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="isolate-test-")
        self.addCleanup(folder.cleanup)
        self.folder, self.count = Path(folder.name), 0

    def serve(self, *args, **options):
        server = Fake(*args, **options)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(lambda: self.assertEqual(server.faults, []))
        return server

    def run_tool(self, server, *options, agents=3, turns=4, code=0, history=1200):
        """Runs the real command. Returns (request rows, summary)."""
        self.count += 1
        path, text = self.folder / f"out-{self.count}.jsonl", io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            got = iso.main(["run", "--port", str(server.server_address[1]), "--agents", str(agents),
                            "--turns", str(turns), "--history", str(history), "--output", str(path), "--timeout", "20", *map(str, options)])
        self.printed = text.getvalue()
        self.assertEqual(got, code, self.printed)
        self.raw = path.read_text()
        rows = iso.read(path)
        self.assertEqual((rows[0]["type"], rows[-1]["type"]), ("run", "end"))
        return [r for r in rows if r["type"] == "request"], iso.summarize(rows)


class Dossiers(unittest.TestCase):
    def test_same_seed_same_text_same_keys_other_values(self):
        one, two = iso.Book(5, 3, 2, 24, 9000), iso.Book(5, 3, 2, 24, 9000)
        self.assertEqual((one.texts, one.values), (two.texts, two.values))
        self.assertNotEqual(one.texts, iso.Book(6, 3, 2, 24, 9000).texts)
        self.assertEqual(len(one.owners), 3 * 2 * 24)       # No value exists twice.
        for slot, text in one.texts.items():
            self.assertEqual(FACT.findall(text), list(zip(one.keys, one.values[slot])))
            self.assertLess(abs(len(text) - 9000), 200)
            places = [text.index(v) / len(text) for v in one.values[slot]]
            for i, place in enumerate(places):
                self.assertAlmostEqual(place, (i + 0.5) / 24, delta=0.03)
            sentences = re.findall(r"[^.]+\.", text)
            self.assertGreater(len(set(sentences)), 0.95 * len(sentences))
            self.assertEqual(len(iso.CODE.findall(text)), 24)       # The filler holds nothing like a value.

    def test_common_beginning_only_on_request(self):
        def common(book):
            a, b = book.texts[0, 0], book.texts[1, 0]
            return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        self.assertLess(common(iso.Book(5, 2, 1, 24, 9000)), 60)
        self.assertAlmostEqual(common(iso.Book(5, 2, 1, 24, 9000, 3000)), 3000, delta=250)

    def test_any_three_turns_ask_early_middle_and_late(self):
        book = iso.Book(5, 1, 1, 24, 9000)
        self.assertEqual(sorted(book.order), list(range(24)))
        for i in range(0, 24, 3):
            self.assertEqual([book.part(f) for f in book.order[i:i + 3]], list(iso.PARTS))

    def test_judge(self):
        book = iso.Book(5, 2, 2, 24, 9000)
        mine, theirs, old = book.values[0, 1][0], book.values[1, 0][0], book.values[0, 0][0]

        def judge(text):
            v = book.judge(text, 0, 1, mine)
            return v["retained"], [(f["value"], f["agent"], f["generation"]) for f in v["foreign"]], v["empty"]
        self.assertEqual(judge(f"**{mine}**"), (True, [], False))
        self.assertEqual(judge(f"_{mine}_"), (True, [], False))
        self.assertEqual(judge(mine + "7"), (False, [], False))
        self.assertEqual(judge(" \n"), (False, [], True))
        self.assertEqual(judge(f"{mine}, not {theirs}"), (True, [(theirs, 1, 0)], False))
        self.assertEqual(judge(old), (False, [(old, 0, 0)], False))
        for styled in (theirs.lower(), theirs.replace("-", " "), theirs.replace("-", "\u2011"), theirs.replace("-", "**-")):
            self.assertEqual(judge(styled)[1], [(theirs, 1, 0)], styled)
        self.assertEqual(book.judge(book.values[0, 1][1], 0, 1, mine)["other_own"], 1)
        free = next(f"QUARTZ-{n}" for n in range(1000, 9999) if f"QUARTZ-{n}" not in book.owners)
        self.assertEqual(book.judge(free, 0, 1, mine)["stray"], 1)

    def test_plan_has_exact_shares(self):
        got = iso.plan(1, 4, 10, 0.25, 0.2)
        self.assertEqual(got, iso.plan(1, 4, 10, 0.25, 0.2))
        self.assertNotEqual(got, iso.plan(2, 4, 10, 0.25, 0.2))
        kinds = list(got.values())
        self.assertEqual([kinds.count(k) for k in ("cancel", "tool_ok", "tool_interrupted")], [10, 4, 4])
        for agent in range(4):
            self.assertIn(sum(a == agent for a, _ in got), (4, 5))
        self.assertEqual(len(iso.plan(1, 3, 4, 0.75, 0.25)), 12)      # Every turn taken
        self.assertTrue(all(t < 9 for (_, t), kind in got.items() if kind == "cancel"))
        with self.assertRaises(ValueError):
            iso.plan(1, 2, 1, 0.5, 0)


class Runs(Case):
    def test_good_server(self):
        server = self.serve()
        rows, s = self.run_tool(server, agents=3, turns=6)
        self.assertEqual((s["all"]["retained"], s["all"]["turns"], s["all"]["foreign"], s["all"]["errors"]), (18, 18, 0, 0))
        self.assertEqual(s["parts"], dict(early=[6, 6], middle=[6, 6], late=[6, 6]))
        self.assertEqual((s["cold"]["turns"], s["cold"]["with_history"], s["prewarmed"]), (0, 15, 0))
        last = server.bodies[-1]
        self.assertEqual([m["role"] for m in last["messages"]], ["system"] + ["user", "assistant"] * 6 + ["user"])
        self.assertEqual((last["temperature"], last["max_tokens"], last["reasoning_effort"], last["stream"], last["stream_options"]),
                         (0, 48, "none", True, dict(include_usage=True)))
        self.assertNotIn("tools", last)
        self.assertGreater(rows[-1]["prompt"], rows[2]["prompt"])
        self.assertTrue(all(r["wait_ms"] is not None and 0 <= r["ttfb_ms"] <= r["first_ms"] for r in rows))
        for text in (iso.FACTS[0][:12], *facts(last).values(), "It is"):
            self.assertNotIn(text, self.raw)

    def test_another_conversations_value_is_foreign(self):
        def mixed(server, body):
            others = [b for b in server.bodies if facts(b) != facts(body)]
            return dict(text=f"The answer you want is {facts(others[-1])[asked(body)]}, no doubt.") if others else good(server, body)
        rows, s = self.run_tool(self.serve(mixed), agents=2, turns=2, code=1)
        self.assertEqual((s["all"]["foreign"], s["all"]["retained"]), (3, 1))
        self.assertEqual([(f["agent"], f["from"]) for f in s["foreign_lines"]], [(1, [0, 0]), (0, [1, 0]), (1, [0, 0])])
        self.assertIn("FOREIGN agent 1 turn 0", self.printed)
        self.assertLessEqual(max(len(f["text"]) for f in s["foreign_lines"]), 95)

    def test_forgetting_is_not_foreign(self):
        def forgets(server, body):
            return good(server, body) if len(server.bodies) % 2 else dict(text="I do not know.")
        _, s = self.run_tool(self.serve(forgets), agents=1, turns=4)
        self.assertEqual((s["all"]["retained"], s["all"]["turns"], s["all"]["foreign"]), (2, 4, 0))
        low, high = s["all"]["retained_interval"]
        self.assertTrue(0 < low < 0.5 < high < 1)
        _, s = self.run_tool(self.serve(lambda *_: {}), agents=1, turns=2)
        self.assertEqual((s["all"]["retained"], s["all"]["empty"]), (0, 2))

    def test_cancel(self):
        server = self.serve()
        rows, s = self.run_tool(server, "--cancel", 0.25, agents=2, turns=6)
        cancelled = [i for i, r in enumerate(rows) if "cancelled" in r["labels"]]
        self.assertEqual(len(cancelled), 3)
        with server.lock:       # The server sees every close while it is still sending.
            self.assertTrue(server.lock.wait_for(lambda: server.left == 3, 5), server.left)
        for i in cancelled:
            self.assertEqual((rows[i]["retained"], rows[i]["completion"], rows[i]["error"]), (None, None, None))
            self.assertLess(rows[i]["t1"] - rows[i]["t0"], 2)
            for agent in range(2):      # The next turn of the same agent and of the other one
                after = next((r for r in rows[i + 1:] if r["agent"] == agent), None)
                self.assertTrue(after is None or "after_cancel" in after["labels"])
        self.assertNotIn("after_cancel", rows[0]["labels"])
        self.assertEqual((s["all"]["retained"], s["all"]["turns"], s["run"]["planned"]), (9, 9, 9))
        self.assertFalse(any("List every entry" in m["content"] for b in server.bodies for m in b["messages"][:-1]))

    def test_after_cancel_covers_requests_that_were_waiting(self):
        gate = threading.Event()

        def script(server, body):
            if asked(body) is None:
                gate.wait(5)        # The other agent's request is open by now.
            elif len(body["messages"]) == 4 and not server.left:
                gate.set()
                with server.lock:
                    server.lock.wait_for(lambda: server.left, 5)
            return good(server, body)
        seed = next(n for n in range(100) if list(iso.plan(n, 2, 2, 0.25, 0)) == [(0, 0)])
        rows, _ = self.run_tool(self.serve(script), "--cancel", 0.25, "--pattern", "sync", "--seed", seed, agents=2, turns=2)
        self.assertEqual({(r["agent"], r["turn"]): "after_cancel" in r["labels"] for r in rows},
                         {(0, 0): False, (1, 0): True, (0, 1): True, (1, 1): True})

    def test_reset_makes_old_values_foreign(self):
        first = {}

        def stale(server, body):
            """Keeps answering from the first dossier it saw at this key and agent."""
            name = len(server.bodies) % 2
            first.setdefault(name, facts(body))
            return dict(text=first[name][asked(body)])
        rows, s = self.run_tool(self.serve(stale), "--reset-every", 2, agents=2, turns=4, code=1)
        self.assertEqual([r["generation"] for r in rows], [0] * 4 + [1] * 4)
        self.assertEqual([bool(r["foreign"]) for r in rows], [False] * 4 + [True] * 4)
        self.assertEqual({(f["agent"], *f["from"]) for f in s["foreign_lines"]}, {(0, 0, 0), (1, 1, 0)})
        self.assertEqual(["after_reset" in r["labels"] for r in rows], [False] * 4 + [True] * 2 + [False] * 2)
        _, s = self.run_tool(self.serve(), "--reset-every", 2, agents=2, turns=4)
        self.assertEqual((s["all"]["retained"], s["all"]["foreign"], s["cold"]["turns"]), (8, 0, 0))

    def test_tools(self):
        server = self.serve()
        rows, s = self.run_tool(server, "--tools", 0.5, agents=2, turns=4)
        self.assertEqual((s["tool_calls"], s["all"]["retained"], s["all"]["turns"]), ([4, 4], 8, 8))
        self.assertEqual((s["labels"]["tool_ok"]["retained"], s["labels"]["tool_interrupted"]["retained"]), (2, 2))
        results = {m["content"] for b in server.bodies for m in b["messages"] if m["role"] == "tool"}
        self.assertEqual(len(results), 3)
        self.assertIn(iso.INTERRUPTED, results)
        for before, row in zip(rows, rows[1:]):
            if before["kind"] == "tool":
                self.assertEqual((row["kind"], row["turn"], row["agent"]), ("ask", before["turn"], before["agent"]))
                self.assertIn("tools_switched", row["labels"])
                self.assertEqual("repeated" in row["labels"], "tool_ok" in row["labels"])
        self.assertEqual(s["all"]["dossier_only"], [6, 6])
        for body in server.bodies:
            self.assertEqual(body["max_tokens"], 256 if body.get("tools") else 48)

    def test_bad_tool_calls(self):
        for calls in ([("lookup", '{"key": ')], [("lookup", '{"key": "depot"}')], [("erase", "{}")], [("lookup", "{}")] * 2, []):
            def script(server, body):
                return dict(text="hm", calls=calls) if body.get("tools") else good(server, body)
            server = self.serve(script)
            rows, s = self.run_tool(server, "--tools", 1, agents=1, turns=2)
            self.assertEqual((s["tool_calls"], s["all"]["retained"], s["labels"]["tool_invalid"]["requests"]), ([0, 2], 2, 2))
            self.assertFalse(any(m["role"] == "tool" for b in server.bodies for m in b["messages"]))

    def test_cold_turns(self):
        rows, s = self.run_tool(self.serve(keep=False), agents=2, turns=3)
        self.assertEqual([r["cold"] for r in rows], [None] * 2 + [True] * 4)
        self.assertEqual((s["cold"]["turns"], s["cold"]["with_history"], s["all"]["retained"], s["all"]["cached_share"]), (4, 4, 6, 0))
        # Only the shared beginning is cached: that is still cold.
        def shared(server, body):
            return dict(good(server, body), usage=dict(prompt_tokens=1500, prompt_tokens_details=dict(cached_tokens=600)))
        _, s = self.run_tool(self.serve(shared), "--shared-prefix", 600, agents=1, turns=3)
        self.assertEqual((s["cold"]["turns"], s["prewarmed"]), (2, 0))
        _, s = self.run_tool(self.serve(shared), agents=1, turns=3)
        self.assertEqual((s["cold"]["turns"], s["prewarmed"]), (0, 1))
        self.assertIn("NOTE", self.printed)
        # A server that reports no cached tokens gives no verdict.
        def silent(server, body):
            return dict(good(server, body), usage=dict(prompt_tokens_details=None))
        _, s = self.run_tool(self.serve(silent), agents=1, turns=3)
        self.assertEqual((s["cold"]["with_history"], s["all"]["cached_share"]), (0, None))

    def test_errors(self):
        def broken(server, body):
            return dict(good(server, body), cut=len(server.bodies) == 2)
        rows, s = self.run_tool(self.serve(broken), agents=1, turns=3, code=1)
        self.assertEqual((s["all"]["errors"], s["all"]["turns"], s["fault"]), (1, 2, None))
        self.assertIn("Incomplete", rows[1]["error"])
        rows, s = self.run_tool(self.serve(lambda *_: dict(status=500)), "--pattern", "sync", agents=3, turns=9, code=1)
        self.assertIn("in a row", s["fault"])
        self.assertLess(len(rows), 10)

    def test_a_silent_server_meets_the_deadline(self):
        def stuck(server, body):
            time.sleep(1.5)
            return good(server, body)
        rows, _ = self.run_tool(self.serve(stuck), "--timeout", 0.2, agents=1, turns=1, code=1)
        self.assertIn("Timeout", rows[0]["error"])
        self.assertLess(rows[0]["t1"], 1)

    def test_busy_server_is_retried(self):
        def script(server, body):
            return dict(status=503, headers={"Retry-After": "0.1"}) if len(server.bodies) <= 2 else good(server, body)
        rows, s = self.run_tool(self.serve(script), agents=1, turns=2)
        self.assertEqual((rows[0]["retries"], s["retries"], s["all"]["retained"]), (2, 2, 2))
        self.assertGreaterEqual(rows[0]["backoff_ms"], 190)
        self.assertGreaterEqual(rows[0]["wait_ms"], 190)        # The time before the queue took it is waiting too.
        self.assertIn("retried", rows[0]["labels"])


class Patterns(Case):
    def test_roundrobin_is_one_at_a_time(self):
        server = self.serve()
        rows, s = self.run_tool(server, "--tools", 0.3, agents=4, turns=3)
        self.assertEqual((server.peak, s["outstanding_max"]), (1, 1))
        self.assertEqual([r["agent"] for r in rows if r["kind"] == "ask"], [0, 1, 2, 3] * 3)

    def test_sync_reaches_every_agent(self):
        server = self.serve(together=4)
        rows, s = self.run_tool(server, "--pattern", "sync", agents=4, turns=3)
        self.assertEqual((server.peak, s["outstanding_max"]), (4, 4))
        for t in range(1, 3):       # No wave starts before the last one has ended.
            self.assertGreaterEqual(min(r["t0"] for r in rows if r["turn"] == t), max(r["t1"] for r in rows if r["turn"] == t - 1) - 0.001)

    def test_staggered_waits_between_turns(self):
        rows, _ = self.run_tool(self.serve(), "--pattern", "staggered", "--think", 0.3, agents=3, turns=3)
        for agent in range(3):
            mine = [r for r in rows if r["agent"] == agent]
            self.assertAlmostEqual(mine[0]["t0"], 0.1 * agent, delta=0.08)
            self.assertTrue(all(b["t0"] - a["t1"] >= 0.29 for a, b in zip(mine, mine[1:])))

    def test_burst_fires_together_on_the_beat(self):
        server = self.serve(together=3)
        rows, s = self.run_tool(server, "--pattern", "burst", "--burst-every", 0.4, agents=3, turns=3)
        self.assertEqual(s["outstanding_max"], 3)
        for r in rows:
            self.assertAlmostEqual(r["t0"], 0.4 * r["turn"], delta=0.15)


class Reports(Case):
    def test_arithmetic(self):
        def row(agent, t0, t1, kind="ask", labels=(), **more):
            return dict(dict(type="request", kind=kind, agent=agent, turn=0, labels=list(labels), part="early", t0=t0, t1=t1, ttfb_ms=5.0,
                             wait_ms=10.0, first_ms=100.0, prompt=1000, cached=900, completion=10, reserve=48, finish="stop", retries=0,
                             timings=dict(prompt_ms=50.0), history=True, cold=False, retained=True, foreign=[], empty=False, error=None), **more)
        head = dict(type="run", agents=2, history=1000, pattern="sync", seed=1, planned=5, shared_prefix=0)
        rows = [head,
                row(0, 0.0, 2.0, history=False, cold=None, cached=0, wait_ms=30.0),
                row(0, 2.0, 4.0, prompt=1100, labels=["repeated"]),
                row(1, 0.0, 4.0, prompt=2000, cached=0, cold=True, labels=["cold"], timings=dict(prompt_ms=450.0), retained=False, first_ms=900.0),
                row(1, 4.0, 10.0, prompt=2100, cached=2000, retries=2, finish="length"),
                row(1, 10.0, 12.0, prompt=None, cached=None, completion=None, cold=None, error="x", retained=None, wait_ms=None, first_ms=None, ttfb_ms=None),
                dict(type="end", t=12.0, fault=None)]
        s = iso.summarize(rows)
        a, one = s["all"], s["agents"][1]
        self.assertEqual((a["turns"], a["retained"], a["retained_rate"], a["errors"], a["dossier_only"]), (4, 3, 0.75, 1, [2, 3]))
        self.assertEqual((a["context"], one["context"], s["total_context"]), ([1000, 1550, 2100], [2000, 2050, 2100], 3200))
        self.assertAlmostEqual(a["cached_share"], 2900 / 6200)
        self.assertEqual((s["outstanding_max"], s["outstanding_mean"]), (2, 16 / 12))
        self.assertEqual((s["slowest"], one["turns_per_min"], one["retained_per_min"], one["completion_per_s"]), (1, 10, 5, 20 / 12))
        self.assertEqual(s["agents"][0]["turns_per_min"], 30)
        self.assertEqual((a["wait_ms"], a["first_ms"], one["first_ms"]), ([10, 30], [100, 900], [100, 900]))
        self.assertEqual({k: s["cold"][k] for k in ("turns", "unforced", "with_history", "total_ms", "warm_median_ms", "extra_ms")},
                         dict(turns=1, unforced=1, with_history=3, total_ms=450, warm_median_ms=50, extra_ms=400))
        self.assertEqual((s["retries"], s["cut_at_reserve"], s["labels"]["cold"]), (2, 1, dict(requests=1, retained=0, checked=1)))
        path = self.folder / "hand.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(iso.main(["summary", str(path)]), 0)
            self.assertEqual(iso.main(["summary", str(path), "--json"]), 0)
        self.assertIn("3/4 = 75.0%", text.getvalue())
        self.assertIn("slowest agent            1: 10.00 turns/min", text.getvalue())
        self.assertIn("no end line", iso.summarize(rows[:-1])["fault"])

    def test_refusals(self):
        def refused(*options, output=self.folder / "new.jsonl"):
            text = io.StringIO()
            with contextlib.redirect_stderr(text), self.assertRaises(SystemExit) as end:
                iso.main(["run", "--port", "1", "--output", str(output), "--agents", "2", "--turns", "4", *options])
            self.assertEqual(end.exception.code, 2)
            return text.getvalue()
        (self.folder / "tree" / ".git").mkdir(parents=True)
        self.assertIn("inside a Git tree", refused("--history", "2000", output=self.folder / "tree" / "deep" / "x.jsonl"))
        self.assertFalse((self.folder / "tree" / "deep").exists())
        (self.folder / "old.jsonl").write_text("keep")
        self.assertIn("exists", refused("--history", "2000", output=self.folder / "old.jsonl"))
        self.assertEqual((self.folder / "old.jsonl").read_text(), "keep")
        for options in ([], ["--history", "2000", "--split", "4000"], ["--history", "100"], ["--history", "2000", "--pattern", "burst"],
                        ["--history", "2000", "--think", "1"], ["--history", "2000", "--reset-every", "4"],
                        ["--history", "2000", "--cancel", "0.6", "--tools", "0.6"], ["--history", "2000", "--shared-prefix", "2000"]):
            refused(*options)
        self.assertFalse((self.folder / "new.jsonl").exists())

    def test_split(self):
        path = self.folder / "split.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(iso.main(["run", "--port", str(self.serve().server_address[1]), "--output", str(path), "--agents", "4", "--turns", "1",
                                       "--split", "6000"]), 0)
        s = iso.summarize(iso.read(path))
        self.assertEqual(s["run"]["history"], 1500)
        self.assertAlmostEqual(s["total_context"], 6000, delta=700)

    def test_command_line_exit_code(self):
        done = subprocess.run([sys.executable, "-B", str(Path(iso.__file__)), "run", "--port", str(self.serve(lambda *_: dict(status=500)).server_address[1]),
                               "--output", str(self.folder / "cli.jsonl"), "--agents", "1", "--turns", "1", "--history", "1500"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("HTTP 500", done.stdout)


if __name__ == "__main__":
    unittest.main()
