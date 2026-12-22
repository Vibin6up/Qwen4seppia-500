"""CPU-only tests for copycheck. No server, GPU or model."""
import argparse
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import copycheck


class Copy(unittest.TestCase):
    def test_cases_are_fixed(self):
        a, b = copycheck.cases(), copycheck.cases()
        self.assertEqual(json.dumps([x[1:] for x in a]), json.dumps([x[1:] for x in b]))
        self.assertEqual([x[0] for x in a], ["150-1", "150-2", "400-1", "400-2", "1000-1", "1000-2"])
        for name, body, want in a:
            text = body["messages"][0]["content"]
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(all(line in text for line in want[:-1]), name)
            self.assertTrue(want[-1].startswith("TOTAL="))
            self.assertEqual(int(want[-1][6:]), sum(int(w.split("count ")[1][:3]) for w in want[:3]))
            self.assertGreaterEqual(body["max_tokens"], len(want) * 30)

    def test_grade(self):
        _, _, want = copycheck.cases()[0]
        good = "\n".join(want)
        self.assertEqual(copycheck.grade(good + "\n", want), dict(lines=41, wrong=0, absent=0, first_wrong=None,
                                                                   extra=0, total_ok=True, ok=True))
        swapped = want[:5] + [want[5].replace("count", "counts")] + want[6:]
        g = copycheck.grade("\n".join(swapped), want)
        self.assertEqual((g["wrong"], g["first_wrong"], g["ok"], g["total_ok"]), (1, 5, False, True))
        short = copycheck.grade("\n".join(want[:10]), want)
        self.assertEqual((short["wrong"], short["first_wrong"], short["total_ok"], short["ok"]), (31, 10, False, False))
        chatty = copycheck.grade("Here you go:\n" + good, want)
        self.assertFalse(chatty["ok"])
        self.assertEqual(chatty["extra"], 1)
        self.assertFalse(copycheck.grade("", want)["ok"])

    def test_chain(self):
        self.assertEqual(json.dumps(copycheck.chain(120, 1)), json.dumps(copycheck.chain(120, 1)))
        for size in copycheck.CHAINS:
            (ask1, want1), (ask2, want2), (ask3, want3) = copycheck.chain(size, 2)
            original = ask1.split("\n\n")[0].splitlines()[1:]
            self.assertEqual((len(original), len(want1), len(want2), len(want3)), (size, size, size, 40))
            first = [i for i in range(size) if original[i] != want1[i]]
            second = [i for i in range(size) if want1[i] != want2[i]]
            self.assertEqual((len(first), len(second)), (5, 5))
            for i in first:      # every change is named in the request and really changes the line
                self.assertIn(f"- setting_{i:04} becomes {want1[i].split(' = ')[1]}", ask1)
            for i in second:
                self.assertIn(f"- setting_{i:04} becomes {want2[i].split(' = ')[1]}", ask2)
            self.assertNotIn("Settings file.", ask2)
            start = int(want3[0][8:12])
            self.assertEqual(want3, want2[start:start + 40])
            # The third turn covers lines changed in both earlier turns, so a stale copy is detectable.
            self.assertEqual(sum(start <= i < start + 40 for i in first), 2)
            self.assertEqual(sum(start <= i < start + 40 for i in second), 2)
            stale = copycheck.grade("\n".join(original[start:start + 40]), want3)
            self.assertFalse(stale["ok"])
            self.assertGreaterEqual(stale["wrong"], 2)

    def test_continued(self):
        tasks = copycheck.continued()
        self.assertEqual(len({json.dumps(body) for _, body, _ in tasks}), 4)
        for name, body, want in tasks:
            self.assertEqual((body["temperature"], body["top_k"], len(want)), (1.0, 20, 40))
            self.assertIn("write a story", body["messages"][0]["content"])
            self.assertTrue(all(line.startswith("Item ") for line in want))
            self.assertGreater(body["max_tokens"], 40 * 34 + 600)
        # Plain copy cases are unchanged by adding the sampled ones.
        self.assertEqual(copycheck.cases()[0][1]["temperature"], 0)

    def test_divergence(self):
        self.assertIsNone(copycheck.divergence("abc", "abc"))
        self.assertEqual(copycheck.divergence("abcd", "abXd"), 2)
        self.assertEqual(copycheck.divergence("abc", "abcd"), 3)

    def test_absent_ignores_position(self):
        _, _, want = copycheck.cases()[0]
        doubled = copycheck.grade("\n".join(want[:3] + want[2:]), want)
        self.assertEqual((doubled["wrong"], doubled["absent"], doubled["extra"], doubled["ok"]), (38, 0, 1, False))
        lost = copycheck.grade("\n".join(want[:3] + want[5:]), want)
        self.assertEqual((lost["absent"], lost["first_wrong"]), (2, 3))


def quiet(function, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        value = function(*args, **kw)
    return value, out.getvalue()


def sent(lap, stages):
    """What a lap would send, with every reply correct."""
    log = []

    def send(stage, name, body, want, lap, grader=copycheck.grade):
        log.append((stage, name, body, want, lap))
        return dict(answer="\n".join(want))
    copycheck.run_lap(lap, stages, send)
    return log


def row(stage, name, answer="", n=100, lap=0, **kw):
    base = dict(stage=stage, name=name, lap=lap, n=n, prompt=900, finish="stop", decode=None, request_sha=name,
                cached=0, answer=answer, grade=copycheck.grade(answer, answer.splitlines()))
    return dict(base, **kw)


class Laps(unittest.TestCase):
    def test_first_lap_is_unchanged(self):
        # Request digests recorded by the runs made before the optional stages existed.
        digests = {(stage, name): hashlib.sha256(json.dumps(body).encode()).hexdigest()
                   for stage, name, body, _, _ in sent(0, ["cases", "cont", "edit"]) if not name.endswith(("t2", "t3"))}
        self.assertEqual(digests, RECORDED)

    def test_later_laps_share_no_register(self):
        first, second = (sent(lap, list(copycheck.STAGES)) for lap in (0, 1))
        self.assertEqual([x[0] for x in first], [x[0] for x in second])
        self.assertFalse({x[1] for x in first} & {x[1] for x in second})
        for a, b in zip(first, second):
            self.assertFalse(set(a[3]) & set(b[3]))

    def test_stage_argument(self):
        self.assertEqual(copycheck.stage_list(copycheck.DEFAULT_STAGES), ["cases", "cont", "edit"])
        for text in ("cases,nope", "", "tool,tool"):
            with self.assertRaises(argparse.ArgumentTypeError):
                copycheck.stage_list(text)


class Short(unittest.TestCase):
    def test_changes(self):
        tasks = copycheck.short()
        self.assertEqual([x[0] for x in tasks], ["52-1", "52-2"])
        for _, body, want in tasks:
            text = body["messages"][0]["content"]
            self.assertEqual(sum(line not in text for line in want), copycheck.SHORT_CHANGES)
            self.assertEqual((len(want), body["temperature"]), (52, 0))

    def test_context_limit(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.jsonl"
            for n, code in ((1000, 0), (1001, 1)):
                path.write_text(json.dumps(row("short", "52-1", "x", n=n)))
                self.assertEqual(quiet(copycheck.main, ["grade", str(path)])[0], code)


class Ends(unittest.TestCase):
    def test_requests(self):
        tasks = copycheck.ends()
        self.assertEqual([body["max_tokens"] for _, body, _ in tasks], [40 * 34 + 64, *range(300, 316)])
        openings = {body["messages"][0]["content"].splitlines()[0] for _, body, _ in tasks}
        self.assertEqual(len(openings), 17)     # nothing can be resumed from an earlier request
        self.assertEqual(tasks[0][2], copycheck.cases()[0][2])

    def test_prefix(self):
        full = row("ends", "150-1-full", "one\ntwo\nthree")
        good = row("ends", "150-1-cap300", "one\ntw", n=300, finish="length")
        self.assertEqual(quiet(copycheck.check_ends, [full, good])[0], [])
        bad, text = quiet(copycheck.check_ends, [full, dict(good, answer="one\ntoo")])
        self.assertEqual(len(bad), 1)
        self.assertIn("n=300 of 100, differs at character 5 of 7", text)
        for change in (dict(answer="one\ntwo\nthree more"), dict(answer=""), dict(n=299), dict(finish="stop"),
                       dict(cached=4000), dict(lap=1)):
            self.assertEqual(len(quiet(copycheck.check_ends, [full, dict(good, **change)])[0]), 1, change)

    def test_grade_ignores_the_cut_line(self):
        want = ["one", "two", "three"]
        self.assertTrue(copycheck.capped_grade("one\ntwo\nth", want)["ok"])
        self.assertEqual(copycheck.capped_grade("one\none\nth", want)["wrong"], 1)


class Tool(unittest.TestCase):
    def test_requests(self):
        tasks = copycheck.tool_cases()
        self.assertEqual([x[0] for x in tasks], ["150-1", "150-1-stream", "400-1", "400-1-stream", "1000-1", "1000-1-stream"])
        for name, body, want in tasks:
            text = body["messages"][0]["content"]
            self.assertTrue(all(line in text for line in want))
            self.assertNotIn("TOTAL", text)
            self.assertEqual(body["tool_choice"], dict(type="function", function=dict(name="save")))
            self.assertEqual((body["stream"], "stream_options" in body), (name.endswith("stream"),) * 2)
        self.assertEqual(tasks[0][2], copycheck.cases()[0][2][:-1])

    def test_edit_requests(self):
        tasks = copycheck.tool_edit_cases()
        self.assertEqual([x[0] for x in tasks], ["edit60-1", "edit60-1-stream", "edit150-1", "edit150-1-stream"])
        self.assertEqual(copycheck.tool_edit_cases(), tasks)
        self.assertNotEqual(copycheck.tool_edit_cases(101)[0][1], tasks[0][1])
        for name, body, want in tasks:
            text = body["messages"][0]["content"]
            original = text.split("\n\n")[0].splitlines()[1:]
            self.assertEqual(len(want), len(original))
            changed = [j for j, (a, b) in enumerate(zip(original, want)) if a != b]
            self.assertEqual(changed, list(range(2, len(want), 4)))
            for j in changed:
                self.assertEqual(original[j].split(" = ")[0], want[j].split(" = ")[0])
                self.assertIn(f"- {want[j].replace(' = ', ' becomes ')}", text)
            self.assertEqual(body["tool_choice"], dict(type="function", function=dict(name="save")))
            self.assertEqual((body["stream"], "stream_options" in body), (name.endswith("stream"),) * 2)
            self.assertEqual(body["temperature"], 0)

    def test_edit_stage_sends_tool_rows(self):
        sent = []
        copycheck.run_lap(0, ("tooledit",), lambda stage, name, body, want, lap: sent.append((stage, name)))
        self.assertEqual(sent, [("tool", n) for n in ("edit60-1", "edit60-1-stream", "edit150-1", "edit150-1-stream")])
        self.assertEqual(list(copycheck.stage_list("tool,tooledit")), ["tool", "tooledit"])

    def replies(self, *arguments, name="save"):
        """The same calls as a plain payload and as a stream cut into small pieces."""
        usage = dict(prompt_tokens=50, completion_tokens=9, prompt_tokens_details=dict(cached_tokens=0))
        payload = dict(usage=usage, timings=dict(spec_rounds=4), choices=[dict(finish_reason="tool_calls", message=dict(
            content=None, tool_calls=[dict(function=dict(name=name, arguments=a)) for a in arguments]))])
        events = []
        for i, a in enumerate(arguments):
            events.append(dict(choices=[dict(delta=dict(tool_calls=[dict(index=i, function=dict(name=name, arguments=""))]))]))
            events += [dict(choices=[dict(delta=dict(tool_calls=[dict(index=i, function=dict(arguments=a[j:j + 3]))]))])
                       for j in range(0, len(a), 3)]
        events += [dict(choices=[dict(delta={}, finish_reason="tool_calls")]),
                   dict(choices=[], usage=usage, timings=dict(spec_rounds=4))]
        return (copycheck.tool_row(dict(payload=payload), []),
                copycheck.tool_row({}, [(0.1 * i, e) for i, e in enumerate(events)]))

    def test_plain_and_streamed_agree(self):
        arguments = json.dumps(dict(text="Item 1\nItem 2"))
        for r in self.replies(arguments):
            self.assertEqual((r["answer"], r["arguments"], r["tool_error"]), ("Item 1\nItem 2", arguments, None))
            self.assertEqual((r["prompt"], r["n"], r["cached"], r["finish"], r["timings"]),
                             (50, 9, 0, "tool_calls", dict(spec_rounds=4)))

    def test_bad_calls(self):
        good = json.dumps(dict(text="x"))
        for arguments, name in (([good[:-3]], "save"), (["{}"], "save"), (['{"text": 3}'], "save"), (["[]"], "save"),
                                ([good, good], "save"), ([], "save"), ([good], "other")):
            for r in self.replies(*arguments, name=name):
                self.assertEqual(r["answer"], "")
                self.assertTrue(r["tool_error"])

    def test_compare_names_the_line(self):
        a = row("tool", "150-1", "one\ntwo", tool_error=None)
        _, text = quiet(copycheck.compare, [a], [dict(a, answer="one\ntoo")])
        self.assertIn("line 1: 'two' | 'too'", text)
        _, text = quiet(copycheck.compare, [a], [dict(a, answer="", tool_error="0 calls")])
        self.assertIn("not comparable", text)
        self.assertEqual(copycheck.first_line_difference("a", "a\nb"), (1, None, "b"))

    def test_three_files_are_compared_in_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [str(Path(d) / x) for x in "abc"]
            for p in paths:
                Path(p).write_text(json.dumps(row("tool", "150-1", "one", tool_error=None)))
            code, text = quiet(copycheck.main, ["grade", *paths])
        self.assertEqual((code, text.count("identical"), text.count(" | ")), (0, 3, 3))


class EngineLog(unittest.TestCase):
    ROWS = [row("copy", "150-1", n=1242, timings=dict(spec_rounds=20)), row("short", "52-1", n=790),
            row("tool", "150-1", n=1300)]
    LOG = ("W19 1242 21 1000 0 0\nA24 0 0\nW19 1242 20 1222 2 6\nCNT19 1 2\nW19 790 40 750 5 15\n"
           "W19 1300 200 1100 0 0\nW19 33 9 20 9 0\n")

    def test_rows_find_their_lines(self):
        lines, message = copycheck.match_log(self.ROWS, self.LOG)
        self.assertEqual([x[0] for x in lines], [1242, 790, 1300])
        self.assertEqual(lines[0][1], 20)       # rounds rule out the first line
        self.assertIn("lines 2 to 4", message)

    def test_mismatch_is_skipped(self):
        for log in ("", self.LOG.replace("W19 790", "W19 791"), self.LOG + self.LOG):
            lines, message = copycheck.match_log(self.ROWS, log)
            self.assertIsNone(lines)
            self.assertIn("Skipped", message)
            self.assertEqual(len(quiet(copycheck.check_rounds, self.ROWS, log)[0]), 1)

    def test_required_rounds(self):
        bad, text = quiet(copycheck.check_rounds, self.ROWS, self.LOG, 12)
        self.assertEqual(bad, [])
        self.assertIn("copy total: tokens=1242 rounds=20 wide=12", text)
        self.assertIn("short total: tokens=790 rounds=40 wide=20", text)
        self.assertIn("tool total: tokens=1300 rounds=200 linear or single=200", text)
        self.assertEqual(quiet(copycheck.check_rounds, self.ROWS, self.LOG, 13)[0], ["copy: 12 wide rounds, fewer than 13"])
        self.assertEqual(len(quiet(copycheck.check_rounds, self.ROWS[2:], self.LOG, 1)[0]), 1)

    def test_tool_needs_linear_rounds(self):
        for line in ("W19 1300 200 1100 150 50", "W19 1300 1300 0 0 0"):
            self.assertEqual(len(quiet(copycheck.check_rounds, self.ROWS[2:], line)[0]), 1)

    def test_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            rows, log = Path(d) / "a.jsonl", Path(d) / "engine.log"
            rows.write_text("\n".join(json.dumps(dict(r, tool_error=None)) for r in self.ROWS))
            log.write_text(self.LOG)
            for need, code in (("12", 0), ("13", 1)):
                args = ["grade", str(rows), "--engine-log", str(log), "--require-wide", need]
                self.assertEqual(quiet(copycheck.main, args)[0], code)


RECORDED = {
    ("copy", "150-1"): "6107d6e2f9ff16f5e6e2ac3dcf5bec32b324cd7fcb5d6164c88501a33727661d",
    ("copy", "150-2"): "77a7d617c06bb0f18dec45cc29f027d37c47b863a37a4506c4ba875d544598ff",
    ("copy", "400-1"): "ee139dc6681adfe652ce13a67fa38c5ea6596a90a2334bacf0c589f7bec86c51",
    ("copy", "400-2"): "d42dcd7081cdf7f5235e929c11f55b4ad1ddb9b358a520b61c5c252da1e5051a",
    ("copy", "1000-1"): "b1120dfff0469fe94163361b9370241b7d4b54f8d5aa9f9e2dee9c66dd98d992",
    ("copy", "1000-2"): "d0d6f96f96a93c967844ae18a72a8a9efbee3a3e5ea9f0a48fc593cbea385360",
    ("edit", "120-1-t1"): "50e4168e8a80d3ec25daa1f81593c3e28f5a508d42f558b7e0fc98c8f745803e",
    ("edit", "120-2-t1"): "db9dae0c0d3f5fa51ac4b75f27497f0b2a08f297e95de86ac17d66bd2d2ec17c",
    ("edit", "300-1-t1"): "a3c5f4730c7549aa4778ff06f87ae42c28e7f5f4cf1fc8a4685b81e24c1a4085",
    ("edit", "300-2-t1"): "644e6a4feb070c72a2c71b0d401b98b9bb0378fa391473c09e794b5fc22dd707",
    ("cont", "400-11"): "09d93497b02b7fc5f0781a5723195fd04cd2783df968feb3a3bf1cf7939a0f10",
    ("cont", "400-12"): "c76c471a42ea89465dd30ef13eb1c5663a84202c03796d76f6f5eb54697e4fa3",
    ("cont", "400-13"): "a8719040af7b67f8c00fbad22c9ca1724a5bd996dc4d0fcdc9ff757a628d97ce",
    ("cont", "400-14"): "656951ae33a0931ec468226ea3dd5a954997af9e07bb5d2ff0e8c003f9de0148",
}


if __name__ == "__main__":
    unittest.main()
