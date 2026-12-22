"""CPU-only tests for second_opinion. Made-up result files, and one chain of real agentload runs against scripted servers."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import agentload as a
import second_opinion as s
import test_agentload as t

KIND = {"i": "implement", "f": "fix", "e": "extend", "l": "longedit"}
HEAD = dict(type="run", ports=[1], agents=1, duration=None, tasks=None, grace=None, seed=10, bank_sha="b10", kinds=list(a.KINDS), same_order=True,
            model="qwen", effort="none", temperature=0.6, max_steps=24, max_tokens=8192, max_context=120000, task_timeout=300, max_retries=120,
            tool_delay=0.0, prefix_sha="p", attempt=0, total_budget=None, max_test_timeouts=3, sandboxes=4, limits=dict(a.LIMITS, wall=a.WALL))
RETRY, OTHER = dict(attempt=1, total_budget=300), dict(model="muse", effort="high", total_budget=300)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="second-opinion-test-")
        self.addCleanup(folder.cleanup)
        self.folder, self.count = Path(folder.name), 0

    def write(self, results, head=None, end=None, used=None):
        """results: {task: (outcome, wall)}. Outcomes: + verified, x false claim, t timeout, s step limit, c cut off, e server error."""
        self.count += 1
        path, seed = self.folder / f"{self.count}.jsonl", (head or {}).get("seed", 10)
        rows = [dict(HEAD, **{"bank_sha": f"b{seed}", **(head or {})})]
        for order, (task, (outcome, wall)) in enumerate(results.items()):
            failure = {"+": None, "x": "hidden-fail", "t": "timeout", "s": "step-limit", "c": "cutoff", "e": "server-error"}[outcome]
            rows.append(dict(type="task", task=task, kind=KIND[task[0]], order=order, cycle=0, sha=f"{seed}-{task}", wall_s=wall,
                             verified=outcome == "+", failure=failure, ended="finish" if outcome in "+x" else failure,
                             used_s=used and used[task][1]))
        rows.append(dict(type="end", t=1.0, **(end or dict(notes=[], fault=None))))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    # Six tasks. The retry rescues i-b, the other model rescues i-b, f-a and l-a, and nobody e-a.
    FIRST = {"i-a": ("+", 10.0), "i-b": ("x", 20.0), "f-a": ("s", 30.0), "f-b": ("+", 5.0), "e-a": ("x", 40.0), "l-a": ("t", 300.0)}
    AGAIN = {"i-b": ("+", 10.0), "f-a": ("x", 10.0), "e-a": ("x", 10.0), "l-a": ("t", 0.0)}
    MUSE = {"i-b": ("+", 100.0), "f-a": ("+", 50.0), "e-a": ("t", 260.0), "l-a": ("+", 1.0)}

    def report(self, first=None, again=None, muse=None, full=None, heads=({}, {}, {}, {})):
        used = first or self.FIRST
        paths = [[self.write(used, heads[0])], [self.write(again or self.AGAIN, dict(RETRY, **heads[1]), used=used)],
                 [self.write(muse or self.MUSE, dict(OTHER, **heads[2]), used=used)]]
        if full:
            paths.append([self.write(full, dict(OTHER, total_budget=None, **heads[3]))])
        return s.analyse(s.load(*paths))

    def test_numbers(self):
        got = self.report()
        whole = got["overall"]
        self.assertEqual((whole["first"]["passed"], whole["first"]["tasks"], whole["first"]["false_claims"]), (2, 6, 2))
        self.assertEqual((whole["retry"]["passed"], whole["other"]["passed"], whole["retry"]["tasks"]), (1, 3, 4))
        self.assertEqual({k: whole["rescue"][k] for k in ("both", "only_a", "only_b", "neither")}, dict(both=1, only_a=0, only_b=2, neither=1))
        self.assertEqual(whole["rescue"]["p"], 0.5)
        self.assertEqual((whole["retry"]["false_claims"], whole["other"]["false_claims"]), (2, 0))
        one, two = whole["policy_retry"], whole["policy_other"]
        # All first tries take 405 s. Failed and timed-out tries count in full.
        self.assertEqual((one["solved"], one["total_s"], one["median_solved_s"]), (3, 405 + 30, 10))
        self.assertEqual((two["solved"], two["total_s"], two["median_solved_s"]), (5, 405 + 411, 80))
        self.assertEqual((one["median_all_s"], two["median_all_s"]), (None, 100))
        self.assertAlmostEqual(one["solved_per_hour"], 3600 * 3 / 435)
        self.assertEqual((one["false_claims"], two["false_claims"]), (2, 0))
        self.assertAlmostEqual(whole["other"]["s_per_rescue"], 411 / 3)
        self.assertEqual([(n["task"], n["first"], n["retry"], n["other"]) for n in got["neither"]], [("e-a", "hidden-fail", "hidden-fail", "timeout")])
        self.assertEqual({k: v["first"]["tasks"] for k, v in got["categories"].items()}, dict(implement=2, fix=2, extend=1, longedit=1))
        self.assertEqual(got["categories"]["implement"]["rescue"]["both"], 1)
        self.assertNotIn("table", whole)
        self.assertIn("not available", s.text(got))

    def test_table_of_whole_banks(self):
        full = {"i-a": ("+", 1.0), "i-b": ("+", 1.0), "f-a": ("+", 1.0), "f-b": ("x", 1.0), "e-a": ("t", 1.0), "l-a": ("+", 1.0)}
        got = self.report(full=full)
        table = got["overall"]["table"]
        self.assertEqual([table[k] for k in ("both", "only_a", "only_b", "neither")], [1, 1, 3, 1])
        self.assertEqual(got["overall"]["full"]["false_claims"], 1)
        self.assertEqual([got["categories"]["fix"]["table"][k] for k in ("both", "only_a", "only_b", "neither")], [0, 1, 1, 0])
        self.assertIn("both 1, only first 1, only other 3, neither 1", s.text(got))

    def test_refuses_different_settings_and_names_them(self):
        changes = dict(kinds=["fix"], bank_sha="z", prefix_sha="q", temperature=0.7, max_steps=25, max_tokens=4096, max_context=None, tool_delay=10.0,
                       max_test_timeouts=None, sandboxes=2, limits=dict(HEAD["limits"], cpu=20), max_retries=1, agents=2)
        self.assertEqual(set(changes), set(s.SAME))
        for field, value in changes.items():
            for place in (1, 2):
                if (field, place) == ("temperature", 2):     # the other MODEL may sample at its own temperature
                    continue
                heads = [{}, {}, {}, {}]
                heads[place] = {field: value}
                with self.assertRaisesRegex(s.Mismatch, f"^{field} differs"):
                    self.report(heads=heads)
        for field, value in (("total_budget", 600), ("task_timeout", 200)):
            with self.assertRaisesRegex(s.Mismatch, f"^{field} differs"):
                self.report(heads=({}, {}, {field: value}, {}))
        with self.assertRaisesRegex(s.Mismatch, "^model or effort differs"):
            self.report(heads=({}, dict(model="muse"), {}, {}))
        with self.assertRaisesRegex(s.Mismatch, "^attempt is 0 in both"):
            self.report(heads=({}, dict(attempt=0), {}, {}))
        with self.assertRaisesRegex(s.Mismatch, "^seed differs"):
            self.report(heads=({}, {}, dict(seed=11), {}))
        with self.assertRaisesRegex(s.Mismatch, "^task_timeout differs"):
            self.report(full=self.FIRST, heads=({}, {}, {}, dict(task_timeout=900)))

    def test_same_model_with_another_effort_is_a_second_try(self):
        got = self.report(heads=({}, {}, dict(model="qwen", effort="high"), {}))
        self.assertEqual(got["arms"]["other"], "qwen, effort high, attempt 0, temperature 0.6")

    def test_another_model_may_use_its_own_temperature_and_the_same_model_may_not(self):
        got = self.report(heads=({}, {}, dict(temperature=0), {}))
        self.assertEqual(got["arms"]["other"], "muse, effort high, attempt 0, temperature 0")
        self.assertEqual(got["arms"]["retry"], "qwen, effort none, attempt 1, temperature 0.6")
        with self.assertRaisesRegex(s.Mismatch, "^temperature differs"):       # the first model as "other", sampling differently
            self.report(heads=({}, {}, dict(model="qwen", effort="high", temperature=0), {}))

    def test_refuses_other_task_sets(self):
        with self.assertRaisesRegex(s.Mismatch, r"tasks differ: .* missing \[\(10, 'l-a'\)\]"):
            self.report(muse={k: v for k, v in self.MUSE.items() if k != "l-a"})
        with self.assertRaisesRegex(s.Mismatch, r"not among them \[\(10, 'f-b'\)\]"):
            self.report(again=dict(self.AGAIN, **{"f-b": ("+", 1.0)}))
        first = self.write(self.FIRST)
        other_first = {k: (o, w + 1) for k, (o, w) in self.FIRST.items()}
        with self.assertRaisesRegex(s.Mismatch, "was not made from"):
            s.load([first], [self.write(self.AGAIN, RETRY, used=self.FIRST)], [self.write(self.MUSE, OTHER, used=other_first)])

    def test_changed_task_text_is_noticed(self):
        first, again, muse = self.write(self.FIRST), self.write(self.AGAIN, RETRY), self.write(self.MUSE, OTHER)
        muse.write_text(muse.read_text().replace("10-f-a", "11-f-a"))
        with self.assertRaisesRegex(s.Mismatch, "^sha of task f-a"):
            s.load([first], [again], [muse])

    def test_broken_runs_are_refused(self):
        for end in (dict(notes=["agent stopped"], fault=None), dict(notes=[], fault="x")):
            with self.assertRaisesRegex(s.Mismatch, "did not end properly"):
                s.Run(self.write(self.FIRST, end=end))

    def test_cut_off_tasks_leave_every_arm(self):
        got = self.report(muse=dict(self.MUSE, **{"f-a": ("c", 1.0)}))
        whole = got["overall"]
        self.assertEqual((whole["retry"]["tasks"], whole["other"]["tasks"], whole["policy_retry"]["tasks"], got["cut"]), (3, 3, 5, 1))
        self.assertIn("1 tasks were cut off", s.text(got))

    def test_server_errors_are_called_out(self):
        got = self.report(muse=dict(self.MUSE, **{"f-a": ("e", 1.0)}))
        self.assertEqual(got["server_errors"], dict(other=1))
        self.assertIn("WARNING", s.text(got))

    def test_two_banks(self):
        def files(head, results, used=None):
            return [self.write(results, dict(head, seed=seed), used=used) for seed in (10, 20)]
        first, again, muse = files({}, self.FIRST), files(RETRY, self.AGAIN, self.FIRST), files(OTHER, self.MUSE, self.FIRST)
        got = s.analyse(s.load(first, again[::-1], muse))
        self.assertEqual((got["overall"]["rescue"]["only_b"], got["overall"]["first"]["tasks"], list(got["banks"])), (4, 12, ["10", "20"]))
        # Both banks hold the same templates, so the count of templates does not grow.
        self.assertEqual((got["overall"]["rescue"]["templates"], got["overall"]["rescue"]["templates_b"]), (4, 2))
        with self.assertRaisesRegex(s.Mismatch, "^seed differs"):
            s.load(first, again[:1], muse)
        with self.assertRaisesRegex(s.Mismatch, "appears twice"):
            s.load([first[0]] * 2, again, muse)
        odd = self.write(self.MUSE, dict(OTHER, seed=20, effort="low"), used=self.FIRST)
        with self.assertRaisesRegex(s.Mismatch, "^effort differs between banks"):
            s.load(first, again, [muse[0], odd])

    def test_repeated_tries_inside_the_same_time(self):
        first, again, muse = self.write(self.FIRST), self.write(self.AGAIN, RETRY, used=self.FIRST), self.write(self.MUSE, OTHER, used=self.FIRST)
        # i-b passed on attempt 1. f-a passes on 3, e-a passes on 2 but too late (40 + 10 + 251 > 300), l-a has no time left.
        two = self.write({"i-b": ("x", 9.0), "f-a": ("x", 20.0), "e-a": ("+", 251.0), "l-a": ("t", 0.0)}, dict(RETRY, attempt=2), used=self.FIRST)
        three = self.write({"i-b": ("x", 9.0), "f-a": ("+", 30.0), "e-a": ("+", 1.0), "l-a": ("t", 0.0)}, dict(RETRY, attempt=3), used=self.FIRST)
        got = s.analyse(s.load([first], [again], [muse], more=[three, two]))
        whole = got["overall"]
        self.assertEqual(got["attempts"], [1, 2, 3])
        self.assertEqual((whole["repeat"]["passed"], whole["repeat"]["tasks"], whole["repeat"]["total_s"]), (2, 4, 10 + 60 + 260 + 0))
        self.assertEqual({k: whole["repeat_pairs"][k] for k in ("both", "only_a", "only_b", "neither")}, dict(both=2, only_a=0, only_b=1, neither=1))
        self.assertEqual((whole["policy_repeat"]["solved"], whole["policy_repeat"]["total_s"]), (4, 405 + 330))
        self.assertEqual(whole["repeat"]["false_claims"], 0)        # e-a ended by time, not by a claim
        self.assertIn("attempts [1, 2, 3]", s.text(got))
        with self.assertRaisesRegex(s.Mismatch, "^attempt numbers must differ"):
            s.load([first], [again], [muse], more=[two, two])
        with self.assertRaisesRegex(s.Mismatch, "^model or effort differs"):
            s.load([first], [again], [muse], more=[self.write(self.AGAIN, dict(RETRY, attempt=2, effort="high"), used=self.FIRST)])

    def test_no_failures_at_all(self):
        first = {"i-a": ("+", 1.0)}
        banks = s.load([self.write(first)], [self.write({}, RETRY)], [self.write({}, OTHER)])
        got = s.analyse(banks)
        self.assertEqual((got["overall"]["retry"]["rate"], got["overall"]["rescue"]["p"]), (None, 1.0))
        self.assertIn("0/0", s.text(got))

    def test_commands(self):
        first = self.write(self.FIRST)
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            self.assertEqual(s.main(["failures", str(first), "--out", str(self.folder / "list.json")]), 0)
            self.assertEqual(s.main(["failures", str(first), "--out", str(self.folder / "list.json")]), 2)      # Never overwrites.
            again, muse = self.write(self.AGAIN, RETRY, used=self.FIRST), self.write(self.MUSE, dict(OTHER, max_steps=9), used=self.FIRST)
            self.assertEqual(s.main(["report", "--first", str(first), "--retry", str(again), "--other", str(muse)]), 2)
        self.assertIn("error: max_steps differs: 24 in", text.getvalue())
        listed = a.unsolved(self.folder / "list.json")
        self.assertEqual([(x["task"], x["used_s"]) for x in listed["tasks"]], [("i-b", 20.0), ("f-a", 30.0), ("e-a", 40.0), ("l-a", 300.0)])


class Statistics(unittest.TestCase):
    def test_exact_interval(self):
        # Reference values: R binom.test(8, 10) and binom.test(5, 20); 0 of n has the closed form 1 - 0.025^(1/n).
        for k, n, low, high in ((8, 10, 0.4439045, 0.9747893), (5, 20, 0.0865715, 0.4910459), (0, 10, 0, 1 - 0.025 ** 0.1), (10, 10, 0.025 ** 0.1, 1)):
            got = s.exact_interval(k, n)
            self.assertAlmostEqual(got[0], low, places=6)
            self.assertAlmostEqual(got[1], high, places=6)
        self.assertIsNone(s.exact_interval(0, 0))

    def test_exact_interval_covers(self):
        for n in (7, 20):
            for p in (0.1, 0.35, 0.8):
                inside = math.fsum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)
                                   if s.exact_interval(k, n)[0] <= p <= s.exact_interval(k, n)[1])
                self.assertGreaterEqual(inside, 0.95)

    def test_mcnemar(self):
        self.assertEqual([s.mcnemar(0, 0), s.mcnemar(3, 3), s.mcnemar(0, 5), s.mcnemar(5, 0)], [1.0, 1.0, 0.0625, 0.0625])
        self.assertAlmostEqual(s.mcnemar(2, 10), 2 * (1 + 12 + 66) / 4096)


class Chain(t.Loads):
    """Stage 1, both second tries and a whole run of the other model, by the real load generator."""

    def runTest(self):
        def model(bad):
            def script(server, body, turn):
                return t.solver("careless" if t.task_of(body).kind in bad else "solution")(server, body, turn)
            return script
        common = ["--task-timeout", "60", "--max-test-timeouts", "3"]
        first, _ = self.load([self.serve(model(("fix", "extend", "longedit")))], "--tasks", "8", *common)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(s.main(["failures", str(self.folder / "out-1.jsonl"), "--out", str(self.folder / "list.json")]), 0)
        self.load([self.serve(model(("fix", "extend")))], "--only", str(self.folder / "list.json"), "--attempt", "1", "--total-budget", "60", *common)
        self.load([self.serve(model(("longedit",)))], "--only", str(self.folder / "out-1.jsonl"), "--model", "muse", "--total-budget", "60", *common)
        self.load([self.serve(model(("implement", "longedit")))], "--tasks", "8", "--model", "muse", *common)
        self.load([self.serve(model(("extend",)))], "--only", str(self.folder / "out-1.jsonl"), "--attempt", "2", "--total-budget", "60", *common)
        out = io.StringIO()
        names = [str(self.folder / f"out-{n}.jsonl") for n in (1, 2, 3, 4)]
        with contextlib.redirect_stdout(out):
            code = s.main(["report", "--first", names[0], "--retry", names[1], "--other", names[2], "--full", names[3], "--more",
                           str(self.folder / "out-5.jsonl"), "--json"])
        self.assertEqual(code, 0)
        got = json.loads(out.getvalue())
        whole = got["overall"]
        self.assertEqual([whole["rescue"][k] for k in ("both", "only_a", "only_b", "neither")], [0, 2, 4, 0])
        self.assertEqual([whole["table"][k] for k in ("both", "only_a", "only_b", "neither")], [0, 2, 4, 2])
        self.assertEqual((whole["policy_retry"]["solved"], whole["policy_other"]["solved"], whole["policy_retry"]["false_claims"]), (4, 6, 4))
        self.assertEqual((whole["repeat"]["passed"], whole["repeat_pairs"]["only_b"]), (4, 2))
        self.assertGreater(whole["policy_other"]["total_s"], sum(r["wall_s"] for r in first))


# Chain borrows the helpers of Loads. Its own tests run in test_agentload.py, not here.
for name in dir(t.Loads):
    if name.startswith("test_"):
        setattr(Chain, name, None)


if __name__ == "__main__":
    unittest.main()
