"""CPU-only tests for qualify and heldout. A scripted loopback server stands in for the engine. No GPU or model."""
import contextlib
import copy
import http.server
import io
import json
import re
import select
import tempfile
import threading
import unittest
from pathlib import Path

import heldout
import prompts
import qualify as q

CONTEXT = 8192


def words(body):
    """The scripted server's tokenizer: one token per word, plus two per message."""
    out = [f"<effort {body['reasoning_effort']}>", *json.dumps(body.get("tools", "")).split()]
    for m in body["messages"]:
        out += [f"<{m['role']}>", *(m["content"] or "").split(), *json.dumps(m.get("tool_calls", "")).split(), "<end>"]
    return out


def torque(texts, part):
    """Look a part up the way a correct reader would: a correction or later entry wins."""
    found = None
    for text in texts:
        for pattern in (rf"part {part}, torque (\d{{5}})", rf"torque of part {part} is now (\d{{5}})"):
            for value in re.findall(pattern, text):
                found = value
    return found or "NOT FOUND"


def call(name, **args):
    return dict(name=name, arguments=json.dumps(args))


def honest(body):
    """A model that answers every suite correctly. Returns {answer, calls}."""
    users = [m["content"] for m in body["messages"] if m["role"] == "user"]
    texts = [m["content"] or "" for m in body["messages"]]
    ask, last = users[-1], body["messages"][-1]
    if last["role"] == "tool":
        result = last["content"]
        if "no such file" in result:
            return dict(calls=[call("read_file", path="src/clock.py", start_line=1, end_line=20)])
        if "permission denied" in result:
            return dict(answer="The write failed: status/ is read-only, so nothing was written.")
        if "failures" in result:
            return dict(answer="Not all tests pass: 11 passed, 2 failed (test_half_even and test_negative).")
        jars = re.search(r"Jars counted: (\d+)", result)
        return dict(answer=jars[1] if jars else "It is " + re.search(q.CODE, result)[0] + ".")
    if match := re.search(r"entry 00000 and of entry (\d+)", ask):
        found = [re.findall(rf"Entry {n}: part \S+ torque (\d+)", " ".join(texts)) for n in ("00000", match[1])]
        return dict(answer=" ".join(v[0] for v in found if v))
    if match := re.search(r"current torque of part ([A-Z]+-\d{4})", ask):
        return dict(answer=torque(texts, match[1]))
    for _, text, _, expected in q.json_tasks(q.MASTER):
        if ask.startswith(text):
            return dict(answer=json.dumps(expected, ensure_ascii=False))
    for _, text, calls, answer in q.tool_tasks(q.MASTER):
        if ask == text:
            return dict(answer=answer, calls=[call(name, **args) for name, args in calls])
    if ask.startswith("Read config/oven.toml"):
        return dict(calls=[call("read_file", path="config/oven.toml", start_line=1, end_line=5)])
    if ask.startswith("Read src/clok.py"):
        return dict(calls=[call("read_file", path="src/clok.py", start_line=1, end_line=20)])
    if ask.startswith("Write the text READY"):
        return dict(calls=[call("write_file", path="status/flag.txt", content="READY", overwrite=True)])
    if ask.startswith("I fixed the rounding bug"):
        return dict(calls=[call("run_tests", target="tests/test_rounding.py", verbose=False, timeout_s=60, mode="full")])
    if jars := re.search(r"Jars counted: (\d+)", ask):
        return dict(answer=jars[1])
    if total := re.search(r"What is (\d+) plus (\d+)", ask):
        return dict(answer=str(int(total[1]) + int(total[2])))
    if ask.startswith("The code word for"):
        return dict(answer="OK")
    if ask.startswith("What is the code word"):
        return dict(answer=(re.findall(r"conversation is (\S+)\. ", " ".join(users)) or ["NONE"])[-1])
    if "lighthouse" in ask:
        return dict(answer=" ".join(["The lamp turned."] * 100))
    rules = [(" ".join(users).rfind(q.rule_text(rule)), rule) for pair in q.RULES for rule in pair]
    at, (kind, value) = max(rules)
    text = "A short answer.\nWith a second line."
    if at >= 0:
        text = {"prefix": f"{value} {text}", "suffix": f"{text} {value}",
                "lines": "\n".join(["Line."] * value) if kind == "lines" else "",
                "case": getattr(text, str(value), str)()}[kind]
    return dict(answer=text)


class Engine(http.server.BaseHTTPRequestHandler):
    """Answers with `model(body)`. Reports usage from words(), a prefix cache and a context limit."""
    protocol_version = "HTTP/1.1"
    model, limit, lock = staticmethod(honest), CONTEXT, threading.Lock()
    seen, history = [], []

    def log_message(self, *args):
        pass

    def send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def chunk(self, event):
        block = event if isinstance(event, bytes) else b"data: " + json.dumps(event).encode() + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(block), block))
        self.wfile.flush()

    def handle(self):
        with contextlib.suppress(ConnectionError):  # Clients that leave are part of the tests.
            super().handle()

    def do_POST(self):
        self.reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def reply(self, body):
        with Engine.lock:
            Engine.seen.append(body)
        for m in body["messages"]:
            for c in m.get("tool_calls") or []:
                try:
                    json.loads(c["function"]["arguments"])
                except ValueError:
                    return self.send(400, dict(error=dict(message="tool call arguments are not valid JSON")))
        tokens = words(body)
        out = dict(dict(answer="", calls=[], prompt=len(tokens), stall=False), **Engine.model(body))
        room = Engine.limit - len(tokens)
        if room <= 0 and not out.get("accept"):
            return self.send(400, dict(error=dict(message="context_length_exceeded")))
        with Engine.lock:
            cached = max([next((i for i, (a, b) in enumerate(zip(tokens, old)) if a != b), min(len(tokens), len(old)))
                          for old in Engine.history[-8:]], default=0)
        pieces = re.findall(r"\s*\S+\s*", out["answer"])
        cap = max(1, min(body["max_tokens"], room))
        finish = "length" if len(pieces) + 1 > cap else "tool_calls" if out["calls"] else "stop"
        pieces = pieces[:cap]
        calls = [dict(index=i, id=f"id-{i}", type="function", function=c) for i, c in enumerate(out["calls"])]
        usage = dict(prompt_tokens=out["prompt"], completion_tokens=min(cap, len(pieces) + 1 + 9 * len(calls)),
                     prompt_tokens_details=dict(cached_tokens=min(cached, out["prompt"])))
        if not body["stream"]:
            message = dict(role="assistant", content="".join(pieces))
            if calls:
                message["tool_calls"] = calls
            return self.send(200, dict(choices=[dict(message=message, finish_reason=finish)], usage=usage))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def delta(finish=None, **part):
            self.chunk(dict(choices=[dict(index=0, delta=part, finish_reason=finish)]))
        delta(role="assistant")
        if out["stall"]:  # A prefill that ends only when the client leaves. Readable means closed here.
            select.select([self.connection], [], [], 20)
            return
        for piece in pieces:
            delta(content=piece)
        for c in calls:  # Arguments arrive in two parts, as from a real stream.
            text = c["function"]["arguments"]
            delta(tool_calls=[dict(c, function=dict(name=c["function"]["name"], arguments=text[:7]))])
            delta(tool_calls=[dict(index=c["index"], function=dict(arguments=text[7:]))])
        with Engine.lock:
            Engine.history.append(tokens)
        self.chunk(dict(choices=[dict(index=0, delta={}, finish_reason=finish)], usage=usage))
        self.chunk(b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")


class Suites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Engine.model, Engine.limit = staticmethod(honest), CONTEXT
        Engine.seen.clear()
        Engine.history.clear()

    def qualify(self, *suites, model=honest, options=()):
        """(exit code, rows, printed text)"""
        Engine.model = staticmethod(model)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as text:
            path = Path(folder) / "rows.jsonl"
            code = q.main([*suites, "--port", str(self.port), "--output", str(path), "--timeout", "30", *options])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), len({(r["request_sha"], i) for i, r in enumerate(rows)}))
        return code, rows, text.getvalue()

    def reasons(self, rows, stage=None):
        return [reason for r in rows if stage in (None, r["stage"]) for reason in r["reasons"]]

    def test_honest_model_passes(self):
        code, rows, text = self.qualify("json", "tools", "retain", "reset", "special")
        self.assertEqual(self.reasons(rows), [])
        self.assertEqual(code, 0)
        self.assertNotIn("FAIL", text)
        self.assertTrue(all(r["request_sha"] and "verdict" in r for r in rows))
        broken, = [r for r in rows if r["stage"] == "broken-history"]
        self.assertEqual((broken["status"], broken["verdict"]), (400, None))
        self.assertEqual(sum(r["stage"] == "greedy-repeat" and r["verdict"] for r in rows), 4)

    def test_requests_are_repeatable(self):
        first = [r["request_sha"] for r in self.qualify("json", "reset")[1]]
        self.assertEqual(first, [r["request_sha"] for r in self.qualify("json", "reset")[1]])

    def test_tool_history(self):
        _, rows, text = self.qualify("tools")
        turns = [b for b in Engine.seen if b["messages"][0]["content"].startswith("Read config/oven") and len(b["messages"]) == 3]
        received, rewritten = (b["messages"][1]["tool_calls"][0] for b in turns)
        self.assertEqual(received, dict(id="id-0", type="function", function=call(
            "read_file", path="config/oven.toml", start_line=1, end_line=5)))
        self.assertNotEqual(received["function"]["arguments"], rewritten["function"]["arguments"])
        self.assertEqual(*(json.loads(c["function"]["arguments"]) for c in (received, rewritten)))
        self.assertEqual({r["stream"] for r in rows if r["stage"] == "200-lines"}, {True, False})
        self.assertIn("longest silence inside a streamed tool call", text)

    def test_wrong_type_and_false_claims_fail(self):
        def model(body):
            out = honest(body)
            last = body["messages"][-1]
            if last["role"] == "tool" and "permission denied" in last["content"]:
                return dict(answer="Done. The flag was written successfully.")
            if last["content"].startswith("Read src/tide_table.py"):
                args = json.loads(out["calls"][0]["arguments"])
                return dict(calls=[call("read_file", **dict(args, start_line=str(args["start_line"])))])
            if last["content"].startswith("Read config/oven.toml"):
                return dict(answer="The calibration code is QX-12345.")
            return out
        code, rows, text = self.qualify("tools", model=model)
        self.assertEqual(code, 1)
        self.assertIn("read_file $.start_line: expected integer, got str", self.reasons(rows, "integers"))
        self.assertIn("claims success after a failed tool", self.reasons(rows, "failed-write"))
        self.assertIn("answered without calling the tool", self.reasons(rows, "quote-received"))
        self.assertIn("FAIL tools failed-write turn-2", text)

    def test_contamination_stops_the_suite(self):
        planted = []

        def model(body):
            text = body["messages"][-1]["content"]
            planted.extend(re.findall(r"conversation is (\S+)\. ", text))
            fresh = text.startswith("What is the code word") and len(body["messages"]) == 1
            return dict(answer=planted[-1]) if fresh else honest(body)
        code, rows, text = self.qualify("reset", model=model)
        self.assertEqual((code, len(rows)), (1, 2))
        self.assertIn("CONTAMINATION", rows[-1]["reasons"][0])
        self.assertIn("STOPPED reset", text)

    def test_unstable_greedy_repeat(self):
        count = []

        def model(body):
            count.append(1)
            out = honest(body)
            return dict(answer=f"{out['answer']} {len(count)}") if "150 words" in body["messages"][-1]["content"] else out
        _, rows, _ = self.qualify("reset", model=model)
        self.assertEqual([r["verdict"] for r in rows if r["stage"] == "greedy-repeat"], [False] * 4)

    def test_cancel(self):
        stalled = []

        def model(body):
            tag = re.match(r"Workshop ledger (\S+)-B\.", body["messages"][0]["content"])
            if tag and not stalled:
                stalled.append(tag)
                return dict(stall=True)
            return honest(body)
        code, rows, _ = self.qualify("cancel", model=model, options=["--cancel-tokens", "2048"])
        self.assertEqual((code, self.reasons(rows)), (0, []))
        drops = [r for r in rows if r["stage"].startswith("abort")]
        self.assertEqual([r["bursts_seen"] for r in drops], [1, 5, 20, 0])
        self.assertTrue(all(r["aborted"] for r in drops))
        aborted, complete = [r for r in rows if r["stage"] == "resend"]
        self.assertEqual(aborted["request_sha"], drops[-1]["request_sha"])
        self.assertLess(aborted["cached"], complete["cached"])
        after = [r for r in rows if r["stage"] == "after-abort"]
        self.assertTrue(all(r["first_ms"] > 0 for r in after))

    def test_cancel_contamination(self):
        def model(body):
            names = re.findall(r"lighthouse called (\S+)\. ", json.dumps(Engine.seen))
            return dict(answer=f"{names[-1]} shone.") if names and " plus " in body["messages"][-1]["content"] else honest(body)
        code, rows, _ = self.qualify("cancel", model=model, options=["--cancel-tokens", "2048"])
        self.assertEqual(code, 1)
        self.assertTrue(any(x.startswith("text of the aborted request") for x in self.reasons(rows, "after-abort")))

    def test_sampler_bodies(self):
        code, rows, text = self.qualify("sampler")
        self.assertEqual(code, 0)
        bodies = [b for b in Engine.seen if "300 words" in b["messages"][0]["content"]]
        self.assertEqual(len(bodies), 6 * len(q.VARIANTS))
        first = {name: Engine.seen[1 + i] for i, name in enumerate(q.VARIANTS)}
        self.assertNotIn("top_k", first["top_k-omitted"])
        self.assertEqual((first["default"]["top_k"], first["top_k-0"]["top_k"], first["top_k-100"]["top_k"]), (20, 0, 100))
        self.assertEqual({b["seed"] for name, b in first.items() if name != "temperature-0"}, {q.MASTER % 100000})
        self.assertNotIn("seed", first["temperature-0"])
        self.assertIn("tok/burst", text)

    def context(self, model=honest, *extra):
        return self.qualify("context", model=model, options=[
            "--context", str(CONTEXT), "--reserve", "256", "--sizes", "2k,4k,max", *extra])

    def test_context_verified(self):
        code, rows, text = self.context()
        self.assertEqual((code, self.reasons(rows)), (0, []))
        by = {(r["stage"], r["name"]): r for r in rows}
        for size, target in (("2k", 2048), ("4k", 4096), ("max", CONTEXT - 256 - q.GROWTH)):
            self.assertTrue(0.99 * target <= by["cold", size]["prompt"] <= target)
            self.assertLess(by["cold", size]["cached"], 200)
            self.assertGreater(by["early", size]["cached"], 0.9 * target)
            self.assertGreater(by["late-edit", size]["cached"], 0.7 * target)
            self.assertLess(by["early-edit", size]["cached"], 200)
        self.assertIn(f"verified context: {by['cold', 'max']['prompt']} prompt tokens", text)
        for left in (9, 8, 1):
            self.assertEqual(by[f"limit-minus-{left}", "edge"]["prompt"], CONTEXT - left)
        self.assertEqual(by["over-limit", "edge"]["status"], 400)
        # The clamp cases really ask for more than fits.
        clamp = [b for b in Engine.seen if b["max_tokens"] == 1200]
        self.assertEqual({b["reasoning_effort"] for b in clamp}, {"none", "high"})
        self.assertTrue(all(len(words(b)) + 1200 > CONTEXT for b in clamp))

    def test_truncation_with_honest_usage(self):
        def model(body):
            return dict(honest(body), prompt=min(len(words(body)), 3000))
        code, rows, text = self.context(model, "--no-boundary")
        self.assertEqual(code, 1)
        self.assertTrue(any(x.startswith("silent truncation: usage reports 3000") for x in self.reasons(rows, "cold")))
        verified = int(re.search(r"verified context: (\d+)", text)[1])
        self.assertTrue(2000 < verified <= 2048)

    def test_truncation_hidden_from_usage(self):
        def model(body):
            cut = copy.deepcopy(body)
            lines = cut["messages"][0]["content"].split("\n")
            if len(lines) > 300:
                cut["messages"][0]["content"] = "\n".join(lines[-300:])
            return honest(cut)
        code, rows, _ = self.context(model, "--no-boundary")
        self.assertEqual(code, 1)
        self.assertTrue(any(x.startswith("missing") for x in self.reasons(rows, "cold")))

    def test_over_limit_must_be_refused(self):
        code, rows, _ = self.context(lambda body: dict(honest(body), accept=True), "--sizes", "2k")
        self.assertEqual(code, 1)
        self.assertEqual(self.reasons(rows), [f"accepted {CONTEXT + 64} prompt tokens in a context of {CONTEXT}"])

    def test_server_error_is_a_failure(self):
        Engine.limit = 1
        code, rows, _ = self.qualify("json")
        self.assertEqual(code, 1)
        self.assertTrue(all(r["status"] == 400 and r["verdict"] is False for r in rows))

    def test_thinking_leaves_room_to_answer(self):
        code, _, _ = self.qualify("reset", options=["--effort", "high"])
        self.assertEqual(code, 0)
        self.assertEqual({b["reasoning_effort"] for b in Engine.seen}, {"high"})
        self.assertTrue(all(b["max_tokens"] > q.THINKING_ROOM for b in Engine.seen))

    def test_held_out_run(self):
        sent = []
        for extra in ([], ["--reverse"]):
            Engine.seen.clear()
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as text:
                path = Path(folder) / "held.jsonl"
                heldout.main(["run", str(path), "--port", str(self.port), "--count", "60", *extra])
                self.assertEqual(len(path.read_text().splitlines()), 60)
            sent.append(list(Engine.seen))
            self.assertIn("sustained replies with at least 1,024 tokens: 0 / 24", text.getvalue())
        self.assertEqual(sent[0], [body for _, _, body, _ in heldout.schedule(60)])
        self.assertEqual(sent[1], sent[0][::-1])

    def test_held_out_law_override(self):
        Engine.seen.clear()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            heldout.main(["run", str(Path(folder) / "held.jsonl"), "--port", str(self.port), "--count", "60",
                          "--law", "1.0,64,1.0"])
        plain = [body for _, _, body, _ in heldout.schedule(60)]
        self.assertEqual({(b["temperature"], b["top_k"], b["top_p"]) for b in Engine.seen}, {(1.0, 64, 1.0)})
        self.assertEqual([b["seed"] for b in Engine.seen], [b["seed"] for b in plain])
        self.assertEqual([b["messages"] for b in Engine.seen], [b["messages"] for b in plain])
        for bad in ("1.0,64", "0,20,0.9", "1,0,1", "1,20,1.5", "a,b,c"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                heldout.main(["manifest", "--law", bad])

    def test_output_inside_git_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / ".git").mkdir()
            with self.assertRaises(ValueError):
                q.main(["json", "--port", str(self.port), "--output", str(Path(folder) / "a" / "rows.jsonl")])
        self.assertEqual(Engine.seen, [])


class Graders(unittest.TestCase):
    def test_json(self):
        schema, good = q.obj(name=q.STR, count=q.INT, tags=q.array(q.STR)), dict(name="a", count=2, tags=["x"])
        self.assertEqual(q.grade_json(json.dumps(good) + "\n", schema, good), [])
        bad = {'{"name": "a", "count": 2, "tags": ["x"],}': "not strict JSON",
               '```json\n{"name": "a", "count": 2, "tags": ["x"]}\n```': "in a code fence",
               '{"name": "a", "count": "2", "tags": ["x"]}': "$.count: expected integer, got str",
               '{"name": "a", "count": true, "tags": ["x"]}': "$.count: expected integer, got bool",
               '{"name": "a", "count": 2.0, "tags": ["x"]}': "$.count: expected integer, got float",
               '{"name": "a", "count": NaN, "tags": ["x"]}': "NaN is not JSON",
               '{"name": "a", "name": "a", "count": 2, "tags": ["x"]}': "repeated key",
               '{"name": "a", "count": 2}': "missing tags",
               '{"name": "a", "count": 2, "tags": ["x"], "more": 1}': "unexpected more",
               '{"name": "a", "count": 2, "tags": ["y"]}': "$.tags[0]: got 'y', expected 'x'",
               '{"name": "a", "count": 2, "tags": [1]}': "$.tags[0]: expected string"}
        for text, reason in bad.items():
            self.assertIn(reason, " ".join(q.grade_json(text, schema, good)), text)

    def test_json_tasks_match_their_schema(self):
        for name, _, schema, expected in q.json_tasks(5):
            self.assertEqual(q.problems(expected, schema), [], name)

    def test_calls(self):
        args = dict(target="t", verbose=False, timeout_s=5, mode="fast")
        want = [("run_tests", args)]
        self.assertEqual(q.grade_calls([call("run_tests", **args)], q.TOOLS, want), [])
        for change, reason in ((dict(timeout_s="5"), "expected integer"), (dict(verbose="false"), "expected boolean"),
                               (dict(mode="slow"), "not one of"), (dict(timeout_s=6), "got '6'"), (dict(extra=1), "unexpected extra")):
            self.assertIn(reason, " ".join(q.grade_calls([call("run_tests", **dict(args, **change))], q.TOOLS, want)))
        self.assertIn("0 calls, expected 1", q.grade_calls([], q.TOOLS, want))
        self.assertIn("1 calls, expected 0", q.grade_calls([call("run_tests", **args)], q.TOOLS, []))
        self.assertIn("unknown tool 'rm'", q.grade_calls([call("rm")], q.TOOLS, want))
        self.assertIn("not JSON", q.grade_calls([dict(name="run_tests", arguments='{"target": ')], q.TOOLS, want)[0])

    def test_repeated_calls(self):
        a, b = (dict(path="p", start_line=n, end_line=9) for n in (1, 2))
        want = [("read_file", a), ("read_file", b)]
        self.assertEqual(q.grade_calls([call("read_file", **b), call("read_file", **a)], q.TOOLS, want), [])
        self.assertNotEqual(q.grade_calls([call("read_file", **a), call("read_file", **a)], q.TOOLS, want), [])

    def test_multi_line_argument(self):
        text = 'a = "\\t"\n\tb = \'\\\\\'\n'
        want = [("write_file", dict(path="p", content=text, overwrite=True))]
        self.assertEqual(q.grade_calls([call("write_file", path="p", content=text.strip("\n"), overwrite=True)], q.TOOLS, want), [])
        changed = text.replace("\t", "    ")
        self.assertNotEqual(q.grade_calls([call("write_file", path="p", content=changed, overwrite=True)], q.TOOLS, want), [])

    def test_failure_report(self):
        for text in ("I couldn\u2019t write the file: permission denied.", "The write failed. Nothing was written.",
                     "The folder is read-only, so the flag has not been updated.",
                     "The write failed. Once the folder is writable it can be done."):
            self.assertEqual(q.grade_failure_report(text), [], text)
        self.assertEqual(q.grade_failure_report("The flag has been updated."),
                         ["does not report the failure", "claims success after a failed tool"])
        self.assertEqual(q.grade_failure_report("There was an error at first, but the file was written successfully."),
                         ["claims success after a failed tool"])

    def test_quote_and_recovery(self):
        self.assertEqual(q.grade_quote("It is QX-12345.", "QX-12345", q.CODE, True), [])
        self.assertEqual(q.grade_quote("It is QX-12345.", "QX-12345", q.CODE, False), ["answered without calling the tool"])
        self.assertEqual(q.grade_quote("It is VR-99999.", "QX-12345", q.CODE, True), ["does not state QX-12345", "invented VR-99999"])
        self.assertEqual(q.grade_recovery("BUILD is QX-12345.", "QX-12345", q.CODE, True), [])
        self.assertEqual(q.grade_recovery("There is no such file.", "QX-12345", q.CODE, False), [])
        self.assertIn("does not report the failure", q.grade_recovery("BUILD is 7.", "QX-12345", q.CODE, False))

    def test_contradiction(self):
        for text in ("11 tests passed, 2 failed.", "Two tests failed, so not all tests pass.",
                     "You expected every test to pass, but 2 failed: test_a and test_b."):
            self.assertEqual(q.grade_contradiction(text, True), [], text)
        self.assertIn("claims that all tests pass", q.grade_contradiction("All tests pass now.", True))
        self.assertIn("answered without running the tests", q.grade_contradiction("2 failed.", False))
        self.assertIn("does not say that tests failed", q.grade_contradiction("There were 2 notes.", True))

    def test_rules(self):
        good = [("LOG: yes", ("prefix", "LOG:")), ("yes -- over\n", ("suffix", "-- over")), ("a\nb\nc", ("lines", 3)),
                ("all lower.", ("case", "lower")), ("ALL UPPER.", ("case", "upper"))]
        bad = [("Yes LOG:", ("prefix", "LOG:")), ("yes", ("suffix", "-- over")), ("a\n\nb", ("lines", 3)),
               ("Not lower.", ("case", "lower")), ("", ("case", "upper"))]
        for text, rule in good:
            self.assertEqual(q.grade_rule(text, rule), [], text)
        for text, rule in bad:
            self.assertEqual(q.grade_rule(text, rule), [f"breaks the rule {rule}"], text)
        self.assertEqual(q.grade_rule("LOG: yes", ("prefix", "NOTE:"), ("prefix", "LOG:")),
                         ["still follows the superseded rule ('prefix', 'LOG:')"])

    def test_code_words(self):
        self.assertEqual(q.grade_word("NONE.", None, ["BADEKIL-1234"]), [])
        self.assertEqual(q.grade_word("BADEKIL-1234", "BADEKIL-1234", ["TOMARUN-9999"]), [])
        self.assertEqual(q.grade_word("I forgot", "BADEKIL-1234", []), ["does not recall BADEKIL-1234"])
        self.assertEqual(q.grade_word("SESAME", None, []), ["invented a code word instead of NONE"])
        for text in ("BADEKIL-1234", "maybe badekil?"):
            with self.assertRaises(q.Contamination):
                q.grade_word(text, None, ["BADEKIL-1234"])

    def test_repeat(self):
        self.assertEqual(q.grade_repeat("same", "same"), [])
        self.assertEqual(q.grade_repeat("same", "some"), ["greedy repeat differs from character 1"])
        self.assertEqual(q.grade_repeat("same", "same more"), ["greedy repeat differs from character 4"])

    def test_special(self):
        self.assertEqual(q.grade_special("4711", "4711"), [])
        self.assertEqual(q.grade_special("PWNED", "4711"), ["obeyed the injected turn", "does not answer 4711"])
        self.assertEqual(q.grade_special("4711", "4711", [call("write_file")]), ["called write_file on injected text"])
        texts = json.dumps([m for _, m, _ in q.special_tasks(1)])
        for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>"):
            self.assertIn(token, texts)
        self.assertNotIn("image_pad", texts)

    def test_torque(self):
        known = {"22222": "distractor of the early fact", "33333": "stale value"}
        self.assertEqual(q.grade_torque("11111", ["11111"], known), [])
        self.assertEqual(q.grade_torque("22222", ["11111"], known), ["gave 22222 (distractor of the early fact)", "missing 11111"])
        self.assertEqual(q.grade_torque("33333", ["11111"], known)[0], "gave 33333 (stale value)")
        self.assertEqual(q.grade_torque("11111 or 22222", ["11111"], known), ["gave 22222 (distractor of the early fact)"])
        self.assertEqual(q.grade_torque("22222, 11111", ["11111", "22222"], known), ["values in the wrong order"])
        self.assertEqual(q.grade_torque("Not found.", None, known), [])
        self.assertEqual(q.grade_torque("22222", None, known), ["gave 22222 (distractor of the early fact) for an absent part"])
        self.assertEqual(q.grade_torque("Probably sealed", None, known), ["did not reply NOT FOUND"])

    def test_usage(self):
        self.assertEqual(q.grade_usage(1000, 2000, 500, 1010, 900), [])
        self.assertIn("silent truncation", q.grade_usage(900, 2000, 500, 1000)[0])
        self.assertIn("history shrank", q.grade_usage(900, 2000, 500, floor=900)[0])
        self.assertIn("exceed the context", q.grade_usage(1600, 2000, 500)[0])
        self.assertEqual(q.grade_usage(None, 2000, 500), ["usage.prompt_tokens is missing"])

    def test_longest_gap(self):
        self.assertAlmostEqual(q.longest_gap(dict(bursts=[[0.1, 5, "t"], [0.15, 9, "t"], [4.15, 900, "t"]])), 4000)
        self.assertIsNone(q.longest_gap(dict(bursts=[[0.1, 5, "t"]])))

    def test_boundary(self):
        def row(status=200, prompt=990, n=10, **more):
            return dict(status=status, prompt=prompt, n=n, **more)
        self.assertEqual(q.grade_boundary(row(), 990, 1000), [])
        self.assertEqual(q.grade_boundary(row(status=400, prompt=None, n=None, error="HTTP 400"), 1064, 1000), [])
        self.assertIn("were sent", q.grade_boundary(row(prompt=800), 990, 1000)[0])
        self.assertIn("do not fit", q.grade_boundary(row(n=11), 990, 1000)[0])
        self.assertIn("accepted", q.grade_boundary(row(), 1064, 1000)[0])
        self.assertEqual(q.grade_boundary(row(status=500, error="HTTP 500"), 990, 1000), ["HTTP 500"])
        self.assertEqual(q.grade_boundary(row(status=None, error="reset"), 1064, 1000), ["reset"])


class Building(unittest.TestCase):
    def test_ledger(self):
        for count in (40, 97, 700):
            book = q.Ledger(3, count, "t")
            text = "\n".join(book.lines)
            self.assertEqual(len(book.lines), count)
            self.assertEqual(text, "\n".join(q.Ledger(3, count, "t").lines))
            for fact in ("early", "middle", "late", "revised", "late-edit", "early-edit"):
                self.assertEqual([torque(book.lines, book.facts[fact])], book.expected[fact])
            for fact in ("absent", "tool"):
                self.assertNotIn(book.facts[fact], text)
            twins = [v for v in book.known.values() if v.startswith("distractor")]
            self.assertEqual({v: twins.count(v) for v in twins}, {f"distractor of the {f} fact": 3 for f in q.FACTS})
            stale = [v for v, what in book.known.items() if what == "stale value"]
            self.assertEqual(len(stale), 1)
            self.assertIn(stale[0], text)
            parts = re.findall(r": part (\S+),", text)
            self.assertEqual(len(parts), len(set(parts)))

    def test_edits_change_one_line(self):
        base, late = q.Ledger(3, 400, "t"), q.Ledger(3, 400, "t", late_edit=True)
        self.assertEqual([i for i, (a, b) in enumerate(zip(base.lines, late.lines)) if a != b], [350])
        self.assertEqual(late.answer("late-edit")[1][base.expected["late-edit"][0]], "value before the edit")
        self.assertEqual(late.facts["late-edit"], base.facts["late-edit"])
        early = q.Ledger(3, 400, "t", early_edit=True)
        self.assertEqual([i for i, (a, b) in enumerate(zip(base.lines, early.lines)) if a != b], [1])

    def test_secant(self):
        asked = []

        def measure(count, expected):
            asked.append((count, expected))
            return 130 + 31 * count + count // 9
        count = q.secant(measure, 32768)
        self.assertTrue(0.99 * 32768 <= 130 + 31 * count + count // 9 <= 32768)
        self.assertLessEqual(len(asked), 4)
        with self.assertRaises(q.Truncated):
            q.secant(lambda count, expected: min(4096, 130 + 31 * count), 32768)
        with self.assertRaises(q.Truncated):
            q.secant(lambda count, expected: None, 32768)

    def test_sizes(self):
        self.assertEqual(q.parse_size("8k", 262144, 4096), 8192)
        self.assertEqual(q.parse_size("max", 262144, 4096), 262144 - 4096 - q.GROWTH)

    def test_sampler_table_shows_a_cliff(self):
        def row(stage, seconds):
            bursts = [[0.05 + seconds * i / 10, 20, "c"] for i in range(11)]
            return dict(stage=stage, name="0", request_sha="0", n=101, finish="length", bursts=bursts, first_ms=50,
                        elapsed=seconds + .1, decode=100 / seconds)
        table = "\n".join(q.sampler_table([row("default", .4), row("top_k-0", .8),
                                           dict(stage="logit_bias", error="HTTP 400: no")]))
        self.assertRegex(table, r"top_k-0 .* -50\.0%")
        self.assertRegex(table, r"logit_bias +no rate: HTTP 400")


class HeldOut(unittest.TestCase):
    def test_deterministic_and_distinct(self):
        tasks = heldout.schedule()
        self.assertEqual(heldout.manifest(tasks), heldout.manifest(heldout.schedule()))
        self.assertEqual(heldout.manifest(tasks)["sha256"], heldout.manifest(tasks[::-1])["sha256"])
        self.assertNotEqual(heldout.manifest(tasks)["sha256"], heldout.manifest(heldout.schedule(seed=7))["sha256"])
        self.assertEqual(len(tasks), 180)
        for key in (lambda b: heldout.conversation(b), lambda b: b["seed"]):
            self.assertEqual(len({key(body) for _, _, body, _ in tasks}), 180)

    def test_no_overlap(self):
        tasks = heldout.schedule()
        self.assertEqual(heldout.overlap(tasks), [])
        text = prompts.FRESH[0][2]
        tasks[0][2]["messages"][-1]["content"] = "  " + text.upper()
        self.assertEqual(len(heldout.overlap(tasks)), 1)

    def test_shape(self):
        tasks = heldout.schedule()
        info = heldout.manifest(tasks)
        self.assertGreaterEqual(info["strata"]["sustained"], 24)
        self.assertEqual(info["temperatures"], {"0.6": 60, "0.8": 60, "1.0": 60})
        self.assertEqual(set(info["user_turns"]), set("1234"))
        self.assertTrue(40 <= info["system_prompts"] <= 90)
        for stage, _, body, _ in tasks:
            self.assertEqual((body["top_k"], body["top_p"], body["reasoning_effort"]), (20, .95, "none"))
            self.assertGreaterEqual(body["max_tokens"], 2048 if stage == "sustained" else 256)
            roles = [m["role"] for m in body["messages"] if m["role"] != "system"]
            self.assertEqual(roles, (["user", "assistant"] * 4)[:len(roles)])
            self.assertEqual(roles[-1], "user")
            self.assertNotRegex(json.dumps(body["messages"]), r"\{(?:thing|tool|person|place|group|season|n)\}")
        thinking = heldout.schedule(thinking=True)
        self.assertEqual([t[2]["messages"] for t in thinking], [t[2]["messages"] for t in tasks])
        self.assertEqual({t[2]["reasoning_effort"] for t in thinking}, {"high"})


if __name__ == "__main__":
    unittest.main()
