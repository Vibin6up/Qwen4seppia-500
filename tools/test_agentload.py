"""CPU-only tests for agentload. Scripted loopback servers stand in for the engine. No GPU or model.

The sandbox tests need bubblewrap and run small hostile programs inside it.
"""
import contextlib
import http.server
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import agentload as a

SEED = 4100


def call(name, **args):
    return name, json.dumps(args)


class Fake(http.server.ThreadingHTTPServer):
    """One server on a port chosen by the OS. `script(server, body, turn)` returns the reply.

    A reply is a dict: calls [(name, arguments text)], text, reasoning, finish, status, headers, cut, stall.
    turn counts the assistant replies already in the conversation.
    """
    daemon_threads = True

    def __init__(self, script):
        super().__init__(("127.0.0.1", 0), Handler)
        self.script, self.bodies, self.sent, self.lock = script, [], [], threading.Lock()
        self.port, self.watch, self.leaks, self.active, self.peak, self.faults, self.scanned = self.server_address[1], None, [], 0, 0, [], 0
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()

    def handle_error(self, *args):
        error = sys.exception()
        if not isinstance(error, ConnectionError):      # Clients that leave are part of the tests.
            self.faults.append(repr(error))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def chunk(self, event):
        block = event if isinstance(event, bytes) else b"data: " + json.dumps(event).encode() + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(block), block))
        self.wfile.flush()

    def do_POST(self):
        server, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with server.lock:
            server.bodies.append(body)
            server.active += 1
            server.peak = max(server.peak, server.active)
            if server.watch:    # The workspaces as they are while the agent works.
                for folder, _, names in os.walk(server.watch):
                    for name in names:
                        with contextlib.suppress(FileNotFoundError):    # Another agent just ended and its folder went away.
                            server.scanned += 1
                            server.leaks += [name] if b"hidden-mark" in Path(folder, name).read_bytes() else []
        try:
            self.reply(server, body)
        finally:
            with server.lock:
                server.active -= 1

    def reply(self, server, body):
        out = server.script(server, body, sum(m["role"] == "assistant" for m in body["messages"]))
        if out.get("status"):
            data = json.dumps(dict(error=dict(message=out.get("text", "busy")))).encode()
            self.send_response(out["status"])
            for name, value in out.get("headers", {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def delta(finish=None, **part):
            self.chunk(dict(choices=[dict(index=0, delta=part, finish_reason=finish)]))
        delta(role="assistant")
        if out.get("stall"):
            time.sleep(out["stall"])
        if out.get("reasoning"):
            delta(reasoning_content=out["reasoning"])
        if out.get("text"):
            delta(content=out["text"])
        for i, (name, arguments) in enumerate(out.get("calls", [])):
            half = len(arguments) // 2      # Arguments arrive in parts, as from a real stream.
            delta(tool_calls=[dict(index=i, id=f"id-{len(body['messages'])}-{i}", type="function", function=dict(name=name, arguments=arguments[:half]))])
            delta(tool_calls=[dict(index=i, function=dict(arguments=arguments[half:]))])
        if out.get("cut"):
            self.chunk(b"")     # Ends the stream before the final events.
            return
        delta(finish=out.get("finish") or ("tool_calls" if out.get("calls") else "stop"))
        usage = dict(prompt_tokens=out.get("prompt", len(json.dumps(body["messages"])) // 4), completion_tokens=out.get("tokens", 50),
                     prompt_tokens_details=dict(cached_tokens=out.get("cached", 10)))
        last = dict(choices=[], usage=usage)
        if "timings" in out:
            last["timings"] = out["timings"]
        with server.lock:
            server.sent.append(usage)
        self.chunk(last)
        self.chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")


BANK = {task.prompt: task for cycle in range(3) for task in a.bank(SEED + cycle)}


def task_of(body):
    return BANK[body["messages"][1]["content"]]


def solver(part="solution", after=None):
    """Writes the reference (or the careless) files, runs the tests, then finishes."""
    def script(server, body, turn):
        steps = [[call("list_files")]]
        steps += [[call("write_file", path=path, content=text)] for path, text in getattr(task_of(body), part).items()]
        steps += [[call("run_tests")], [call("finish", summary="All done, every hidden test passes.")]]
        return dict(calls=steps[turn], **(after or {}))
    return script


class Loads(unittest.TestCase):
    """Runs the real command against fake servers."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="agentload-test-", dir=os.environ.get("AGENTLOAD_TEST_DIR"))
        self.addCleanup(folder.cleanup)
        self.folder, self.count = Path(folder.name), 0

    def serve(self, script):
        server = Fake(script)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(lambda: self.assertEqual(server.faults, []))
        server.watch = self.folder
        return server

    def load(self, servers, *options, code=0):
        self.count += 1
        path = self.folder / f"out-{self.count}.jsonl"
        ports = [x for s in servers for x in ("--port", str(getattr(s, "port", s)))]
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            got = a.main(["run", *ports, "--output", str(path), "--seed", str(SEED), "--skip-selfcheck", *options])
        self.assertEqual(got, code, text.getvalue())
        self.printed = text.getvalue()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual((rows[0]["type"], rows[-1]["type"]), ("run", "end"))
        self.rows = rows
        return [r for r in rows if r["type"] == "task"], [r for r in rows if r["type"] == "request"]

    # The loop

    def test_reference_solutions_are_verified(self):
        server = self.serve(solver())
        tasks, requests = self.load([server], "--tasks", "8", "--agents", "2")
        self.assertEqual([t["failure"] for t in tasks], [None] * 8)
        self.assertEqual({t["kind"] for t in tasks}, set(a.KINDS))
        self.assertEqual(server.leaks, [])
        self.assertEqual(len(requests), len(server.bodies))
        self.assertTrue(all(c["verdict"] == "parsed" for r in requests for c in r["calls"]))

    def test_careless_solutions_are_not(self):
        tasks, _ = self.load([self.serve(solver("careless"))], "--tasks", "8", "--agents", "2")
        self.assertEqual([t["failure"] for t in tasks], ["hidden-fail"] * 8)
        self.assertTrue(all(t["ended"] == "finish" and "passes" in t["summary"] for t in tasks))
        self.assertTrue(all(t["hidden"]["ran"] and t["hidden"]["bad"] for t in tasks))

    def test_history_only_grows_and_settings_stay(self):
        server = self.serve(solver(after=dict(reasoning="thinking \u2713 ", text="ok")))
        self.load([server], "--tasks", "2", "--effort", "low")
        by_task = {}
        for body in server.bodies:
            by_task.setdefault(body["messages"][1]["content"], []).append(body)
        self.assertEqual(len(by_task), 2)
        for bodies in by_task.values():
            for before, after in zip(bodies, bodies[1:]):
                self.assertEqual(after["messages"][:len(before["messages"])], before["messages"])
                self.assertEqual({k: v for k, v in before.items() if k != "messages"}, {k: v for k, v in after.items() if k != "messages"})
                reply = after["messages"][len(before["messages"])]
                self.assertEqual((reply["role"], reply["reasoning_content"], reply["content"]), ("assistant", "thinking \u2713 ", "ok"))
                self.assertEqual(after["messages"][len(before["messages"]) + 1]["tool_call_id"], reply["tool_calls"][0]["id"])
        self.assertEqual(len({json.dumps([b["tools"], b["messages"][0], b["reasoning_effort"]]) for b in server.bodies}), 1)
        self.assertEqual({b["seed"] for b in server.bodies}.__len__(), 2)
        self.assertEqual(set(server.bodies[0]), {"model", "messages", "temperature", "max_tokens", "reasoning_effort", "stream",
                                                 "stream_options", "seed", "top_k", "top_p", "tools"})

    def test_greedy_sends_no_sampling_fields(self):
        server = self.serve(solver())
        self.load([server], "--tasks", "1", "--temperature", "0")
        self.assertFalse({"seed", "top_k", "top_p"} & set(server.bodies[0]))

    def test_hidden_tests_never_leave_the_harness(self):
        server = self.serve(solver())
        tasks, _ = self.load([server], "--tasks", "24", "--agents", "3")
        self.assertEqual(len({t["task"] for t in tasks}), 24)
        self.assertTrue(all(t["verified"] for t in tasks))
        self.assertGreater(server.scanned, 24 * 2)
        self.assertEqual(server.leaks, [])
        sent = "\n".join(m["content"] or "" for b in server.bodies for m in b["messages"])
        self.assertNotIn("hidden-mark", sent)
        self.assertNotIn("hidden_checks", sent)
        self.assertNotIn("expected.txt", sent)

    def test_tool_errors_are_reported_and_counted(self):
        def script(server, body, turn):
            bad = [[("read_file", '{"path": ')], [call("delete_file", path="x")], [call("read_file", path="../../etc/passwd")],
                   [call("read_file", path=3), call("list_files")], [call("finish", summary="")]]
            return dict(calls=bad[len(server.bodies) - 1])
        server = self.serve(script)
        tasks, requests = self.load([server], "--tasks", "1")
        self.assertEqual([[c["verdict"] for c in r["calls"]] for r in requests],
                         [["bad JSON"], ["unknown tool"], ["parsed"], ["schema error", "parsed"], ["parsed"]])
        self.assertEqual((tasks[0]["ended"], tasks[0]["failure"]), ("finish", "hidden-fail"))
        results = [m["content"] for m in server.bodies[-1]["messages"] if m["role"] == "tool"]
        self.assertRegex("|".join(results), r"^error: unknown tool.*\|error: path not allowed.*\|error: read_file .*expected string.*\|.*lines\)")
        self.assertNotIn("root:", "".join(results))
        self.assertAlmostEqual(a.summarize(self.rows)["tool_error_rate"], 0.5)

    def test_tool_format(self):
        for reply in (dict(calls=[("read_file", "{")]), dict(text="I am done."), dict(calls=[call("nope")])):
            tasks, requests = self.load([self.serve(lambda *_: reply)], "--tasks", "1")
            self.assertEqual((tasks[0]["failure"], len(requests)), ("tool-format", a.STRIKES))
        # A malformed call is never sent back, because servers refuse such a history.
        server = self.serve(lambda *_: dict(calls=[("read_file", "{")]))
        self.load([server], "--tasks", "1")
        self.assertFalse(any("tool_calls" in m for b in server.bodies for m in b["messages"]))

    def test_text_after_finished_work_still_counts(self):
        def script(server, body, turn):
            files = list(task_of(body).solution.items())
            return dict(calls=[call("write_file", path=p, content=t) for p, t in files]) if turn == 0 else dict(text="Finished.")
        tasks, _ = self.load([self.serve(script)], "--tasks", "1")
        self.assertEqual((tasks[0]["verified"], tasks[0]["ended"]), (True, "tool-format"))

    def test_step_limit(self):
        tasks, requests = self.load([self.serve(lambda *_: dict(calls=[call("list_files")]))], "--tasks", "1", "--max-steps", "4")
        self.assertEqual((tasks[0]["failure"], tasks[0]["steps"], len(requests)), ("step-limit", 4, 4))

    def test_context(self):
        tasks, requests = self.load([self.serve(lambda s, b, t: dict(calls=[call("list_files")], prompt=400 * (t + 1)))],
                                    "--tasks", "1", "--max-context", "1000")
        self.assertEqual((tasks[0]["failure"], len(requests), tasks[0]["hidden"]), ("context", 3, None))
        tasks, _ = self.load([self.serve(lambda *_: dict(status=400, text="too long (context_length_exceeded)"))], "--tasks", "1")
        self.assertEqual(tasks[0]["failure"], "context")

    # Servers that misbehave

    def test_busy_server_is_retried(self):
        good, seen = solver(), {}

        def script(server, body, turn):
            key = len(json.dumps(body))
            seen[key] = seen.get(key, 0) + 1
            return dict(status=503, headers={"Retry-After": "0.1"}) if seen[key] <= 2 else good(server, body, turn)
        tasks, requests = self.load([self.serve(script)], "--tasks", "1")
        self.assertTrue(tasks[0]["verified"])
        self.assertTrue(all(r["rejections"] == 2 and r["backoff_s"] >= 0.2 and not r["error"] for r in requests))
        self.assertGreaterEqual(tasks[0]["wait_s"], 0.2 * len(requests))
        self.assertEqual(a.summarize(self.rows)["queue_rejections"], 2 * len(requests))

    def test_retries_are_bounded(self):
        server = self.serve(lambda *_: dict(status=503, headers={"Retry-After": "0.05"}))
        tasks, requests = self.load([server], "--tasks", "1", "--max-retries", "3")
        self.assertEqual((tasks[0]["failure"], requests[0]["rejections"], len(server.bodies)), ("server-error", 4, 4))

    def test_dead_port_stops_its_agents(self):
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))   # Bound but not listening, so connections are refused.
            tasks, _ = self.load([unused.getsockname()[1]], "--tasks", "20", code=1)
        self.assertEqual([t["failure"] for t in tasks], ["server-error"] * 3)
        self.assertIn("stopped after 3 server errors", self.printed)

    def test_broken_replies(self):
        for reply in (dict(status=500), dict(calls=[call("list_files")], cut=True)):
            tasks, requests = self.load([self.serve(lambda *_: reply)], "--tasks", "1")
            self.assertEqual(tasks[0]["failure"], "server-error")
            self.assertTrue(requests[0]["error"])

    def test_timeout_and_cutoff(self):
        server = self.serve(lambda *_: dict(calls=[call("list_files")], stall=5))
        start = time.monotonic()
        tasks, _ = self.load([server], "--tasks", "1", "--task-timeout", "0.5")
        self.assertEqual(tasks[0]["failure"], "timeout")
        tasks, _ = self.load([server], "--duration", "0.3", "--grace", "0.3")
        self.assertEqual(tasks[0]["failure"], "cutoff")
        self.assertEqual(a.summarize(self.rows)["attempted"], 0)
        self.assertLess(time.monotonic() - start, 4)

    # Concurrency and accounting

    def test_two_ports_two_agents(self):
        barrier = threading.Barrier(4, timeout=20)

        def script(tokens):
            good = solver(after=dict(tokens=tokens, cached=7, timings=dict(prompt_ms=2.0, predicted_ms=1.0)))

            def reply(server, body, turn):
                if turn == 0 and len(server.bodies) <= 2:
                    barrier.wait()      # Passes only when all four agents have a request open at once.
                return good(server, body, turn)
            return reply
        servers = [self.serve(script(11)), self.serve(script(23))]
        tasks, requests = self.load(servers, "--agents", "2", "--tasks", "12")
        self.assertEqual(sorted(t["order"] for t in tasks), list(range(12)))
        self.assertEqual({(t["port"], t["agent"]) for t in tasks}, {(s.port, n) for s in servers for n in (0, 1)})
        for server, tokens in zip(servers, (11, 23)):
            s = a.summarize(self.rows, server.port)
            mine = [t for t in tasks if t["port"] == server.port]
            self.assertEqual(server.peak, 2)
            self.assertEqual(s["requests"], len(server.bodies))
            self.assertEqual(s["completion_tokens"], tokens * len(server.bodies))
            self.assertEqual(s["prompt_tokens"], sum(u["prompt_tokens"] for u in server.sent))
            self.assertEqual(sum(t["tokens_out"] for t in mine), s["completion_tokens"])
            self.assertEqual(sum(t["cached"] for t in mine), 7 * len(server.bodies))
            self.assertEqual((s["attempted"], s["verified"]), (len(mine), len(mine)))
            self.assertAlmostEqual(sum(s["share"].values()), 1, places=6)
            self.assertTrue(s["server_timings"])
        both = a.summarize(self.rows)
        self.assertEqual((both["attempted"], both["requests"]), (12, len(requests)))
        self.assertIn("all ports", self.printed)

    def test_same_order_gives_both_ports_the_same_tasks(self):
        servers = [self.serve(solver()), self.serve(solver())]
        tasks, _ = self.load(servers, "--tasks", "3", "--same-order")
        first, second = ([t["task"] for t in tasks if t["port"] == s.port] for s in servers)
        self.assertEqual((first, len(first)), (second, 3))

    def test_duration_stops_new_tasks(self):
        tasks, _ = self.load([self.serve(solver())], "--duration", "1")
        self.assertTrue(tasks and all(t["t0"] < 1.01 for t in tasks))
        s = a.summarize(self.rows)
        self.assertEqual(s["window_s"], 1)
        self.assertEqual(s["verified_per_hour"], 3600 * sum(t["t1"] <= 1 for t in tasks))

    def test_tool_delay_counts_as_tool_time(self):
        tasks, _ = self.load([self.serve(solver())], "--tasks", "2", "--tool-delay", "0.3")
        self.assertEqual(self.rows[0]["tool_delay"], 0.3)
        self.assertTrue(all(t["test_runs"] >= 1 and t["tools_s"] >= 0.3 * t["test_runs"] for t in tasks), tasks)
        self.assertEqual([t["failure"] for t in tasks], [None] * 2)

    # Attempts, budgets and chosen tasks

    # Request hashes of steady() on the first 8 tasks, taken with the version before --attempt existed.
    FIRST_VERSION = "0373aa43a042f361b72d648c76139599d64a1d524294599a4d7e08450bb460fc"

    @staticmethod
    def steady(server, body, turn):
        """Solves without run_tests, whose output holds times. So the same requests come every time."""
        steps = [[call("list_files")]] + [[call("write_file", path=p, content=t)] for p, t in task_of(body).solution.items()]
        return dict(calls=(steps + [[call("finish", summary="done")]])[turn])

    def test_attempt_changes_only_the_seed(self):
        sent, seeds = {}, {}
        for options in ((), ("--attempt", "0"), ("--attempt", "1"), ("--attempt", "1"), ("--attempt", "2")):
            server = self.serve(self.steady)
            tasks, requests = self.load([server], "--tasks", "8", *options)
            number = int(options[1]) if options else 0
            self.assertEqual(self.rows[0]["attempt"], number)
            self.assertEqual({(r["attempt"], r["model"]) for r in tasks + requests}, {(number, "qwen4-35b-a3b")})
            for t in tasks:
                self.assertEqual({r["seed"] for r in requests if r["order"] == t["order"]}, {t["seed"]})
            self.assertEqual([b["seed"] for b in server.bodies], [r["seed"] for r in requests])
            sent[len(sent)] = [{k: v for k, v in b.items() if k != "seed"} for b in server.bodies]
            seeds.setdefault(number, []).append([t["seed"] for t in tasks])
            if number == 0:
                self.assertEqual(a.bench.digest("".join(r["request_sha"] for r in requests).encode()), self.FIRST_VERSION)
        self.assertTrue(all(bodies == sent[0] for bodies in sent.values()))     # Same tasks, order, text and settings.
        self.assertEqual((seeds[0][0], seeds[1][0]), (seeds[0][1], seeds[1][1]))
        self.assertEqual(len({x for number in seeds for x in seeds[number][0]}), 24)

    def test_step_seeds_give_each_step_its_own_seed(self):
        runs = []
        for options in ((), ("--step-seeds",), ("--step-seeds",)):
            server = self.serve(self.steady)
            tasks, requests = self.load([server], "--tasks", "8", *options)
            self.assertEqual(self.rows[0]["step_seeds"], bool(options))
            self.assertEqual([b["seed"] for b in server.bodies], [r["seed"] for r in requests])      # The row shows the seed that was sent.
            for t in tasks:
                mine = [r["seed"] for r in requests if r["order"] == t["order"]]
                self.assertGreater(len(mine), 1)
                self.assertEqual(len(set(mine)), len(mine) if options else 1, mine)
                if not options:
                    self.assertEqual(set(mine), {t["seed"]})
            runs.append(([{k: v for k, v in b.items() if k != "seed"} for b in server.bodies], [b["seed"] for b in server.bodies],
                         [t["seed"] for t in tasks]))
        self.assertEqual(runs[0][0], runs[1][0])                       # Same tasks, order, text and settings.
        self.assertEqual(runs[0][2], runs[1][2])                       # The task's own seed stays.
        self.assertEqual(runs[1][1], runs[2][1])                       # Repeatable.
        self.assertNotEqual(runs[0][1], runs[1][1])
        text = io.StringIO()
        with contextlib.redirect_stderr(text), contextlib.redirect_stdout(text):
            got = a.main(["run", "--port", "1", "--seed", str(SEED), "--skip-selfcheck", "--tasks", "1",
                          "--output", str(self.folder / "refused.jsonl"), "--step-seeds", "--temperature", "0"])
        self.assertEqual(got, 2)
        self.assertIn("no sampling", text.getvalue())

    def test_only_the_failed_tasks_run_again(self):
        def half(server, body, turn):
            part = "careless" if task_of(body).kind in ("fix", "extend") else "solution"
            return solver(part)(server, body, turn)
        first, _ = self.load([self.serve(half)], "--tasks", "30", "--agents", "3")
        source = self.folder / "out-1.jsonl"
        failed = sorted((t["order"], t["cycle"], t["task"], t["sha"]) for t in first if not t["verified"])
        self.assertEqual(len(failed), sum(t["kind"] in ("fix", "extend") for t in first))
        again, _ = self.load([self.serve(solver())], "--only", str(source), "--attempt", "1", "--agents", "2", "--total-budget", "500")
        self.assertEqual(sorted((t["order"], t["cycle"], t["task"], t["sha"]) for t in again), failed)
        self.assertTrue(all(t["verified"] and t["attempt"] == 1 for t in again))
        walls = {t["order"]: t["wall_s"] for t in first}
        self.assertTrue(all(t["used_s"] == walls[t["order"]] and abs(t["budget_s"] - (500 - t["used_s"])) < 1e-6 for t in again))
        only = self.rows[0]["only"]
        self.assertEqual((only["tasks"], only["cut"], only["sha256"]), (len(failed), 0, a.bench.digest(source.read_bytes())))
        # Nothing failed the second time, so a third stage has nothing to do and still ends properly.
        none, _ = self.load([self.serve(solver())], "--only", str(self.folder / "out-2.jsonl"))
        self.assertEqual(none, [])

    def test_only_refuses_other_banks_and_broken_runs(self):
        self.load([self.serve(solver("careless"))], "--tasks", "2")
        source = self.folder / "out-1.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]

        def refused(rows, word, *options):
            path = self.folder / "edited.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            text = io.StringIO()
            with contextlib.redirect_stderr(text), contextlib.redirect_stdout(text):
                got = a.main(["run", "--port", "1", "--seed", str(SEED), "--skip-selfcheck", "--only", str(path),
                              "--output", str(self.folder / "refused.jsonl"), *options])
            self.assertEqual(got, 2)
            self.assertIn(word, text.getvalue())
        refused(rows, "made with seed", "--seed", "1")
        refused(rows, "made with kinds", "--kinds", "fix")
        refused(rows[:-1], "did not end properly")
        refused(rows[:-1] + [dict(rows[-1], notes=["interrupted"])], "did not end properly")
        refused([dict(r, sha="0" * 64) if r["type"] == "task" else r for r in rows], "not the one in this bank")
        refused(rows, "no sampling", "--attempt", "1", "--temperature", "0")
        listed = dict(a.unsolved(source), type="list")
        for task in listed["tasks"]:
            del task["used_s"]
        refused([listed], "time that each first try used", "--total-budget", "9")
        self.assertFalse((self.folder / "refused.jsonl").exists())

    def test_cut_off_tasks_are_not_failures(self):
        self.load([self.serve(lambda *_: dict(calls=[call("list_files")], stall=5))], "--duration", "0.3", "--grace", "0.3")
        got = a.unsolved(self.folder / "out-1.jsonl")
        self.assertEqual((got["cut"], got["tasks"]), (1, []))

    def test_total_budget_ends_the_second_try(self):
        self.load([self.serve(solver("careless"))], "--tasks", "2")
        path = self.folder / "out-1.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [dict(r, wall_s=100.0 if r["order"] else 99.4) if r["type"] == "task" else r for r in rows]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        start = time.monotonic()
        tasks, _ = self.load([self.serve(lambda *_: dict(calls=[call("list_files")], stall=5))], "--only", str(path), "--total-budget", "100")
        self.assertLess(time.monotonic() - start, 4)
        self.assertEqual([t["failure"] for t in tasks], ["timeout"] * 2)
        self.assertGreaterEqual(tasks[0]["work_s"], 0.55)       # The time until the end counts, also without a result.
        self.assertEqual((tasks[1]["budget_s"], tasks[1]["tokens_out"]), (0, 0))

    def test_tests_and_retries_use_up_the_budget(self):
        tasks, _ = self.load([self.serve(lambda *_: dict(calls=[call("run_tests"), call("finish", summary="done")]))],
                             "--tasks", "1", "--tool-delay", "0.8", "--task-timeout", "0.7")
        self.assertEqual((tasks[0]["failure"], tasks[0]["hidden"], tasks[0]["test_runs"]), ("timeout", None, 1))
        tasks, _ = self.load([self.serve(lambda *_: dict(status=503, headers={"Retry-After": "0.2"}))], "--tasks", "1", "--task-timeout", "0.7")
        self.assertEqual(tasks[0]["failure"], "timeout")
        self.assertTrue(0.6 < tasks[0]["work_s"] < 2)

    def test_cap_on_test_timeouts(self):
        slow, quick = dict(stopped="the program ended before the tests did", seconds=10.0), dict(stopped=None, seconds=0.1)
        self.assertTrue(a.ran_out(slow) and a.ran_out(dict(stopped="wall-clock timeout", seconds=1.0)))
        self.assertFalse(a.ran_out(quick) or a.ran_out(dict(slow, seconds=0.2)) or a.ran_out(dict(quick, seconds=9.9)))

        def load(pattern, *options):
            results = iter(pattern)
            with mock.patch.object(a, "run_visible", lambda root, masks=(): (slow if next(results) == "s" else quick, "FAILED")):
                tasks, _ = self.load([self.serve(lambda *_: dict(calls=[call("run_tests")]))], "--tasks", "1", "--max-steps", "6", *options)
            return tasks[0]
        task = load("ssssss")
        self.assertEqual((task["failure"], task["test_runs"]), ("step-limit", 6))
        self.assertEqual([r for r in self.rows if r["type"] == "cap"], [])
        task = load("ssqsssss", "--max-test-timeouts", "3")
        self.assertEqual((task["failure"], task["test_runs"], task["test_timeouts"]), ("test-timeouts", 6, 3))
        self.assertIsNotNone(task["hidden"])
        self.assertEqual([(r["task"], r["test_timeouts"]) for r in self.rows if r["type"] == "cap"], [(task["task"], 3)])
        self.assertIn("CAP: 3 test runs in a row", self.printed)
        self.assertEqual(a.summarize(self.rows)["failures"], {"test-timeouts": 1})
        self.assertEqual(load("sqsqsq", "--max-test-timeouts", "2")["failure"], "step-limit")

    def test_real_endless_code_hits_the_cap(self):
        def script(server, body, turn):
            name = next(p for p in task_of(body).files if not p.startswith("test_") and p.endswith(".py"))
            return dict(calls=[call("write_file", path=name, content="while True: pass\n") if turn == 0 else call("run_tests")])
        with mock.patch.dict(a.LIMITS, cpu=1):
            tasks, _ = self.load([self.serve(script)], "--tasks", "1", "--kinds", "implement", "--max-test-timeouts", "2")
        self.assertEqual((tasks[0]["failure"], tasks[0]["steps"]), ("test-timeouts", 3))

    def test_context_error_of_llama_cpp(self):
        text = "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it"
        body = json.dumps(dict(code=400, message=text, type="exceed_context_size_error"))
        tasks, _ = self.load([self.serve(lambda *_: dict(status=400, text=body))], "--tasks", "4")
        self.assertEqual([t["failure"] for t in tasks], ["context"] * 4)

    def test_keep(self):
        tasks, _ = self.load([self.serve(solver())], "--tasks", "1", "--keep", str(self.folder / "kept"))
        kept = self.folder / "kept" / f"0000-{tasks[0]['task']}"
        self.assertEqual([m["role"] for m in json.loads((kept / "messages.json").read_text())][-2:], ["tool", "assistant"])
        self.assertTrue(any((kept / "project").iterdir()))

    def test_refusals(self):
        (self.folder / ".git").mkdir()
        (self.folder / "sub").mkdir()
        text = io.StringIO()
        with contextlib.redirect_stderr(text), contextlib.redirect_stdout(text):
            args = ["run", "--port", "1", "--tasks", "1", "--skip-selfcheck", "--output"]
            self.assertEqual(a.main([*args, str(self.folder / "sub" / "x.jsonl")]), 2)
            self.assertIn("inside a Git tree", text.getvalue())
            with mock.patch.object(a, "BWRAP", "/nonexistent/bwrap"):
                self.assertEqual(a.main([*args, str(self.folder / "y.jsonl")]), 2)
                self.assertEqual(a.main(["selfcheck"]), 2)
        self.assertIn("cannot start /nonexistent/bwrap", text.getvalue())

    def test_broken_sandbox_ends_the_run(self):
        real = a.grade_files

        def broken(files, hidden, masks=()):
            with mock.patch.object(a, "PYTHON", "/usr/bin/no-such-python"):
                return real(files, hidden)
        with mock.patch.object(a, "grade_files", broken):
            tasks, _ = self.load([self.serve(solver())], "--tasks", "3", code=1)
        self.assertEqual(tasks, [])
        self.assertIn("Do not use this run", self.printed)


class Sandbox(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="agentload-test-", dir=os.environ.get("AGENTLOAD_TEST_DIR"))
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "project"
        self.folder.mkdir()

    def program(self, body, **options):
        """Run lines as the body of a visible test."""
        (self.folder / "test_it.py").write_text("import unittest, os, sys, socket, time\n\nclass T(unittest.TestCase):\n    def test_it(self):\n" +
                                                "".join(f"        {line}\n" for line in body.splitlines()))
        return a.sandbox_run(self.folder, **options)

    def test_selftest_passes_and_notices_holes(self):
        a.sandbox_selftest()
        real = a.sandbox_command
        for part, word in (("--unshare-net", "listener"), ("--unshare-pid", "processes")):
            with mock.patch.object(a, "sandbox_command", lambda *args: [x for x in real(*args) if x != part]):
                with self.assertRaisesRegex(a.SandboxError, word):
                    a.sandbox_selftest()

        def writable(*args):
            command = real(*args)
            return [("--bind" if x == "--ro-bind" and command[i + 2] == "/src" else x) for i, x in enumerate(command)]
        with mock.patch.object(a, "sandbox_command", writable), self.assertRaisesRegex(a.SandboxError, "/src/probe"):
            a.sandbox_selftest()

    def test_no_network(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            socket.create_connection(("127.0.0.1", port), 2).close()    # The host reaches it.
            result = self.program(f"print([n for _, n in socket.if_nameindex()])\nsocket.create_connection(('127.0.0.1', {port}), 2)")
        self.assertFalse(result["ok"])
        self.assertIn("['lo']", result["output"])
        self.assertIn("ConnectionRefusedError", result["output"])

    def test_writes_outside_are_refused(self):
        outside = self.folder.parent / "outside.txt"
        for path in (outside, self.folder / "direct.txt", "/usr/x", "/x", "/src/x", "/dev/shm/x"):
            result = self.program(f"open({str(path)!r}, 'w').write('x')")
            self.assertFalse(result["ok"], path)
            self.assertRegex(result["output"], "Read-only file system|No such file")
        self.assertFalse(outside.exists())
        self.assertTrue(self.program("open('/work/x', 'w').write('x')\nopen('/tmp/x', 'w').write('x')")["ok"])
        self.assertEqual([p.name for p in self.folder.iterdir()], ["test_it.py"])     # Not even its own folder changes.

    def test_host_is_not_visible(self):
        result = self.program(f"self.assertFalse(os.path.exists({str(self.folder)!r}))\nself.assertFalse(os.path.exists('/home'))\n"
                              "self.assertLess(len([p for p in os.listdir('/proc') if p.isdigit()]), 5)\n"
                              "self.assertLessEqual(set(os.environ), {'PATH', 'LC_ALL', 'PWD', 'LC_CTYPE'})")
        self.assertTrue(result["ok"], result["output"])

    def test_timeouts(self):
        for body in ("time.sleep(60)", "while True: pass", "if os.fork(): os._exit(0)\ntime.sleep(60)"):
            start = time.monotonic()
            result = self.program(body, wall=1.0)
            self.assertFalse(result["ok"])
            self.assertEqual(result["stopped"], "wall-clock timeout" if "fork" not in body else result["stopped"])
            self.assertLess(time.monotonic() - start, 3)
        start = time.monotonic()
        self.assertFalse(self.program("while True: pass", limits=dict(cpu=1), wall=20)["ok"])
        self.assertLess(time.monotonic() - start, 6)

    def test_limits(self):
        for body, word in (("bytearray(2 << 30)", "MemoryError"), ("open('/work/big', 'wb').write(bytes(20 << 20))", "File too large"),
                           ("for i in range(9): open(f'/work/{i}', 'wb').write(bytes(9 << 20))", "No space left"),
                           ("for _ in range(20):\n    if not os.fork(): time.sleep(5); os._exit(0)", "BlockingIOError"),
                           ("[open('/dev/null') for _ in range(100)]", "Too many open files")):
            result = self.program(body, wall=10)
            self.assertFalse(result["ok"])
            self.assertIn(word, result["output"])
        self.assertEqual(self.program("while True: print('x' * 1000)")["stopped"], "too much output")

    def test_leaving_early_is_not_a_pass(self):
        for body in ("os._exit(0)", "sys.exit(0)", "os.kill(os.getpid(), 9)", "self.skipTest('no')",
                     "print('\\n' + '0' * 32 + 'end{\"ran\": 1, \"bad\": 0, \"skipped\": 0}'); os._exit(0)"):
            self.assertFalse(self.program(body)["ok"], body)

    def test_grading_needs_every_hidden_test(self):
        hidden = {"hidden_checks.py": "import unittest\nimport thing\n\n\nclass H(unittest.TestCase):\n    def test_a(self):\n"
                                      "        self.assertEqual(thing.x, 1)\n\n    def test_b(self):\n        pass\n"}
        self.assertTrue(a.grade_files({"thing.py": "x = 1\n"}, hidden)["ok"])
        for bad in ("x = 2\n", "import os\nos._exit(0)\n", "x =\n", "raise SystemExit(0)\n",
                    "import unittest\nx = 1\nunittest.TestLoader.getTestCaseNames = lambda *a: ['test_b']\n"):
            self.assertFalse(a.grade_files({"thing.py": bad}, hidden)["ok"], bad)
        self.assertFalse(a.grade_files({}, hidden)["ok"])

    def test_workspace_cannot_shadow_the_library(self):
        hidden = {"hidden_checks.py": "import json\nimport unittest\n\n\nclass H(unittest.TestCase):\n    def test_a(self):\n"
                                      "        self.assertEqual(json.dumps(1), '1')\n"}
        self.assertTrue(a.grade_files({"json.py": "raise RuntimeError\n", "unittest.py": "x\n"}, hidden)["ok"])


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="agentload-test-", dir=os.environ.get("AGENTLOAD_TEST_DIR"))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "secret.txt").write_text("secret")
        self.space = a.Workspace(self.root / "w", {"a.txt": "one\ntwo\ntwo\nlast", "pkg/b.py": "x = 1\n"})

    def test_escapes(self):
        os.symlink(self.root / "secret.txt", self.space.root / "link.txt")
        os.symlink(self.root, self.space.root / "folder")
        os.symlink("a.txt", self.space.root / "inner.txt")
        os.mkfifo(self.space.root / "pipe")
        for path in ("../secret.txt", "pkg/../../secret.txt", str(self.root / "secret.txt"), "/etc/passwd", "", ".", "..", "pkg//b.py",
                     "link.txt", "folder/secret.txt", "folder/new.txt", "inner.txt", "pipe", "a\0b", "./../secret.txt", "a.txt/b", "x" * 300):
            for action in (lambda: self.space.read_file(path), lambda: self.space.write_file(path, "gone"),
                           lambda: self.space.replace_in_file(path, "secret", "gone")):
                with self.assertRaises(a.ToolError, msg=repr(path)):
                    action()
        self.assertEqual((self.root / "secret.txt").read_text(), "secret")
        self.assertFalse((self.root / "new.txt").exists())
        self.assertEqual(self.space.get("./pkg/b.py"), "x = 1\n")

    def test_read(self):
        self.assertEqual(self.space.read_file("a.txt", 2, 3), "[a.txt: lines 2-3 of 4]\ntwo\ntwo\n")
        self.assertTrue(self.space.read_file("a.txt", 4, 99).endswith("last\n[the file has no newline at its end]"))
        for first, last in ((0, 2), (3, 2)):
            with self.assertRaises(a.ToolError):
                self.space.read_file("a.txt", first, last)
        self.space.write_file("long.txt", "x" * 99 + "\n" + ("y" * 99 + "\n") * 2000)
        self.assertIn("continue with start_line=1201", self.space.read_file("long.txt"))
        with self.assertRaisesRegex(a.ToolError, "a.txt, long.txt, pkg/b.py"):
            self.space.read_file("nope")

    def test_replace(self):
        for old in ("two", "none", ""):
            with self.assertRaises(a.ToolError):
                self.space.replace_in_file("a.txt", old, "x")
        self.space.replace_in_file("a.txt", "two\ntwo", "2")
        self.assertEqual(self.space.get("a.txt"), "one\n2\nlast")
        self.space.write_file("c.txt", "tab\t \r\nend  ")
        self.assertEqual((self.space.root / "c.txt").read_bytes(), b"tab\t \r\nend  ")
        with self.assertRaises(a.ToolError):
            self.space.write_file("bad.txt", "\ud800")
        with self.assertRaises(a.ToolError):
            self.space.write_file("big.txt", "x" * (a.Workspace.MAX_FILE + 1))


class Bank(unittest.TestCase):
    def test_every_task_is_proved(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            failed = a.selfcheck(SEED, cycles=2)    # Two seeds cover both defects of every project.
        self.assertEqual(failed, 0, text.getvalue())
        self.assertEqual(text.getvalue().count("\nok") + 1, 48)

    def test_shape(self):
        tasks = a.bank(SEED)
        self.assertEqual({k: sum(t.kind == k for t in tasks) for k in a.KINDS}, dict.fromkeys(a.KINDS, 6))
        self.assertEqual(len({t.id for t in tasks} | {t.id for t in a.bank(SEED + 1)}), 30)
        for t in tasks:
            if t.kind in ("fix", "extend"):
                self.assertTrue(150 <= t.lines <= 600, (t.id, t.lines))
            if t.kind == "fix":
                self.assertTrue(3 <= sum(not p.startswith("test_") and not p.endswith("__init__.py") for p in t.files) <= 6, t.id)
            if t.kind == "longedit":
                self.assertTrue(800 <= t.lines <= 2000, (t.id, t.lines))
            if t.kind == "extend":
                self.assertGreaterEqual(len(t.solution), 2)
            shown = t.prompt + "".join(t.files.values())
            self.assertNotRegex(shown, r"@\w+@|hidden")
            for line in t.hidden["hidden_checks.py"].splitlines()[:1]:
                self.assertNotIn(line, shown)

    def test_seeds(self):
        self.assertEqual([t.sha for t in a.bank(SEED)], [t.sha for t in a.bank(SEED)])
        self.assertFalse({t.sha for t in a.bank(SEED)} & {t.sha for t in a.bank(SEED + 2)})
        self.assertEqual(len(BANK), 72)

    def test_order(self):
        one, two = a.Order(SEED), a.Order(SEED)
        first = [one.next() for _ in range(30)]
        self.assertEqual([(i, c, t.sha) for i, c, t in first], [(i, c, t.sha) for i, c, t in (two.next() for _ in range(30))])
        for i in range(0, 28, 4):
            self.assertEqual({t.kind for _, _, t in first[i:i + 4]}, set(a.KINDS))
        self.assertEqual(len({t.id for _, _, t in first[:24]}), 24)
        self.assertEqual([c for _, c, _ in first], [0] * 24 + [1] * 6)

    def test_written_bank_separates_hidden_parts(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as text:
            self.assertEqual(a.main(["tasks", "--seed", str(SEED), "--out", f"{folder}/bank"]), 0)
            manifest = json.loads(Path(folder, "bank/manifest.json").read_text())
            self.assertEqual([t["sha256"] for t in manifest["tasks"]], [t.sha for t in a.bank(SEED)])
            self.assertEqual(len(re.findall(r"^[0-9a-f]{64} ", text.getvalue(), re.M)), 24)
            self.assertFalse([p for p in Path(folder, "bank/visible").rglob("*") if p.is_file() and b"hidden-mark" in p.read_bytes()])


class Numbers(unittest.TestCase):
    def test_wilson(self):
        low, high = a.wilson(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertEqual(a.wilson(0, 5)[0], 0.0)
        self.assertIsNone(a.wilson(0, 0))

    def test_split_time(self):
        row = dict(elapsed=2.0, first_content_ms=500.0, timings=None)
        self.assertEqual(a.split_time(row), (0.5, 1.5, 0.0))
        prefill, decode, wait = a.split_time(dict(row, timings=dict(prompt_ms=300, predicted_ms=1200)))
        self.assertAlmostEqual((prefill, decode, wait)[2], 0.5)
        self.assertEqual((prefill, decode), (0.3, 1.2))

    def test_retry_after(self):
        self.assertEqual([a.retry_after(x) for x in ("2", None, "Tue, 01 Jan", "900", "-1")], [2.0, 1.0, 1.0, 30.0, 0.05])

    def test_window(self):
        def task(end, verified=True, failure=None):
            return dict(type="task", port=1, kind="fix", t1=end, wall_s=10.0, verified=verified, failure=failure, prefill_s=2.0,
                        decode_s=5.0, tools_s=1.0, wait_s=1.0, verify_s=0.5)

        def request(end, tokens):
            return dict(type="request", port=1, t1=end, completion=tokens, decode_s=10.0, prompt=100, cached=50, first_content_ms=end,
                        timings=None, calls=[dict(name="x", verdict="parsed")], error=None, rejections=0)
        rows = [dict(type="run", duration=100, tasks=None, ports=[1]), task(50), task(90, False, "hidden-fail"), task(105), task(108, False, "cutoff"),
                request(50, 40), request(105, 40), request(115, 40)]
        s = a.summarize(rows)
        self.assertEqual((s["verified_per_hour"], s["attempted"], s["verified"], s["late"], s["cut_off"]), (36, 3, 2, 1, 1))
        self.assertAlmostEqual(s["completion_per_s"], (40 + 20) / 100)
        self.assertEqual(s["failures"], {"hidden-fail": 1})
        self.assertAlmostEqual(s["share"]["other"], 0.05)
        self.assertIn("did not end properly", a.summary_text(rows))


if __name__ == "__main__":
    unittest.main()
