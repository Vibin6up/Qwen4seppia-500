"""Is another model a better second try than the same model again? Reads result files of agentload.py. Runs nothing.

Stage 1 is one model on a bank (attempt 0). Stage 2 gives its failed tasks to two arms with equal remaining time:
the same model with new sampling seeds (`--retry`) and another model or setting (`--other`). Runs of the other model
on whole banks (`--full`) add the table of both, only one, or neither.

  python3 second_opinion.py failures STAGE1.jsonl --out LIST.json
  python3 second_opinion.py report --first A.jsonl B.jsonl --retry A1.jsonl B1.jsonl --other A2.jsonl B2.jsonl
                                   [--more A4.jsonl B4.jsonl ...] [--full A3.jsonl B3.jsonl] [--json]

Files belong together by bank seed, so their order does not matter. The report refuses runs whose banks, budgets or
tool settings differ, and names the field. Models, reasoning efforts and attempts may differ and are printed. The other
model may also sample at its own temperature (an engine that drafts only at temperature 0, say); a retry by the first model may not.

A fast model can try several times while a slow one tries once. `--more` takes further attempts of the first model on
the same failures and adds that comparison: attempts one after another until one passes or the time per task is spent.

A policy here means: try once, let an independent test decide, and on a failure try once more. Its time is the time of
both tries, with timeouts and failures at their full length. Tasks cut off by the harness are left out everywhere.
"""
import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

import agentload

# Fields of the first line that must agree, with the value that files from before the field existed stand for.
SAME = dict(kinds=None, bank_sha=None, prefix_sha=None, temperature=None, max_steps=None, max_tokens=None, max_context=None,
            tool_delay=0.0, max_test_timeouts=None, sandboxes=None, max_retries=None, agents=None,
            limits=dict(agentload.LIMITS, wall=agentload.WALL))
MISSING = object()


class Mismatch(ValueError):
    """The runs cannot be compared."""


# ---- Statistics. Exact, standard library only. ----

def tail(k, n, p):
    """P(X >= k) for a binomial X."""
    return math.fsum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def exact_interval(k, n, level=0.95):
    """Clopper-Pearson interval of a share. None without data."""
    if not n:
        return None
    alpha = (1 - level) / 2

    def solve(f):       # f rises from below 0 to above 0 on [0, 1]
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if f(middle) < 0 else (low, middle)
        return (low + high) / 2
    return (0.0 if k == 0 else solve(lambda p: tail(k, n, p) - alpha),
            1.0 if k == n else solve(lambda p: alpha - (1 - tail(k + 1, n, p))))


def mcnemar(only_a, only_b):
    """Two-sided exact McNemar test on the pairs that differ."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0


# ---- Reading ----

class Run:
    """One result file. `tasks` maps (bank seed, task id) to its row, without the tasks that the harness cut off."""

    def __init__(self, path):
        self.path = str(path)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        if not rows or rows[0].get("type") != "run":
            raise Mismatch(f"{path}: not a result file of agentload.py")
        self.head, end = rows[0], rows[-1]
        if end["type"] != "end" or end["fault"] or end["notes"]:
            raise Mismatch(f"{path}: the run did not end properly")
        self.seed, self.attempt = self.head["seed"], self.head.get("attempt", 0)
        self.model, self.effort = self.head["model"], self.head["effort"]
        self.tasks, self.cut = {}, set()
        for row in rows:
            if row["type"] != "task":
                continue
            key = self.seed + row["cycle"], row["task"]
            if key in self.tasks or key in self.cut:
                raise Mismatch(f"{path}: task {row['task']} of cycle {row['cycle']} has more than one result")
            if row["failure"] in agentload.UNCOUNTED:
                self.cut.add(key)
            else:
                self.tasks[key] = row

    @property
    def name(self):
        return f"{self.model}, effort {self.effort}, attempt {self.attempt}, temperature {self.value('temperature')}"

    def value(self, field):
        value = self.head.get(field, MISSING)
        return SAME[field] if value is MISSING else value

    def budget(self):
        """Seconds that a task may use in this try alone, and over both tries (None in stage 1)."""
        return self.head["task_timeout"], self.head.get("total_budget")


def compare_settings(first, other, free=()):
    """Refuse `other` when a setting that must agree with `first` does not. Fields in `free` may differ."""
    for field in SAME:
        mine, theirs = first.value(field), other.value(field)
        if mine != theirs and field not in free:
            raise Mismatch(f"{field} differs: {mine!r} in {first.path}, {theirs!r} in {other.path}")
    for key in first.tasks.keys() & other.tasks.keys():
        if first.tasks[key]["sha"] != other.tasks[key]["sha"]:
            raise Mismatch(f"sha of task {key[1]} (bank {key[0]}) differs: {first.path}, {other.path}")


class Bank:
    """The runs of one bank seed: stage 1, both arms of stage 2 and perhaps the other model on the whole bank."""

    def __init__(self, first, retry, other, full=None, more=()):
        self.first, self.retry, self.other, self.full = first, retry, other, full
        self.more = sorted(more, key=lambda run: run.attempt)
        for run in (retry, other, full, *self.more):
            if run:      # Only another model may sample differently: its temperature is its own setting, like its template.
                compare_settings(first, run, ("temperature",) if run.model != first.model else ())
        if first.budget()[1] is not None:
            raise Mismatch(f"total_budget is set in stage 1: {first.path}")
        for run in (other, *self.more):
            for field, mine, theirs in zip(("task_timeout", "total_budget"), retry.budget(), run.budget()):
                if mine != theirs:
                    raise Mismatch(f"{field} differs: {mine!r} in {retry.path}, {theirs!r} in {run.path}")
        if full and full.budget() != first.budget():
            raise Mismatch(f"task_timeout differs: {first.budget()} in {first.path}, {full.budget()} in {full.path}")
        for run in (retry, *self.more):
            if (run.model, run.effort) != (first.model, first.effort):
                raise Mismatch(f"model or effort differs: {first.name} in {first.path}, {run.name} in its retry {run.path}")
        numbers = [run.attempt for run in (retry, *self.more)]
        if self.more and (len(set(numbers)) != len(numbers) or retry.budget()[1] is None):
            raise Mismatch(f"attempt numbers must differ and total_budget must be set to add retries up: attempts {numbers}, {retry.path}")
        for run in (retry, other, *self.more):
            if (run.model, run.effort, run.attempt) == (first.model, first.effort, first.attempt):
                raise Mismatch(f"attempt is {run.attempt} in both {first.path} and {run.path}: the same sample again, not a second try")
        self.failed = {key for key, row in first.tasks.items() if not row["verified"]}
        for run in (retry, other, *self.more):
            got = run.tasks.keys() | run.cut
            if got != self.failed:
                extra, missing = sorted(got - self.failed), sorted(self.failed - got)
                raise Mismatch(f"tasks differ: {run.path} should hold the {len(self.failed)} failures of {first.path}; "
                               f"missing {missing[:3]}, not among them {extra[:3]}")
            for key, row in run.tasks.items():
                used = row.get("used_s")
                if used is not None and used != first.tasks[key]["wall_s"]:
                    raise Mismatch(f"used_s of task {key[1]} differs: {run.path} was not made from {first.path}")
        if full and (full.tasks.keys() | full.cut) != (first.tasks.keys() | first.cut):
            raise Mismatch(f"tasks differ: {first.path} and {full.path} did not run the same part of the bank")
        # A task that the harness cut off in one arm counts in neither.
        self.dropped = retry.cut.union(other.cut, *(run.cut for run in self.more))
        self.pairs = sorted(self.failed - self.dropped)
        self.whole = sorted(first.tasks.keys() - self.dropped)


def load(first, retry, other, full=(), more=()):
    """Match the files by bank seed and check them. Returns the banks in the order of `first`."""
    def index(paths, what):
        out = {}
        for path in paths:
            run = Run(path)
            if run.seed in out:
                raise Mismatch(f"seed {run.seed} appears twice among the {what} files")
            out[run.seed] = run
        return out
    parts = {what: index(paths, what) for what, paths in (("first", first), ("retry", retry), ("other", other), ("full", full or ()))}
    seeds = list(parts["first"])
    for what in ("retry", "other", *(["full"] if full else [])):
        if set(parts[what]) != set(seeds):
            raise Mismatch(f"seed differs: the first files have {sorted(seeds)}, the {what} files {sorted(parts[what])}")
    extra = [Run(path) for path in more or ()]
    if stray := {run.seed for run in extra} - set(seeds):
        raise Mismatch(f"seed differs: the first files have {sorted(seeds)}, --more also has {sorted(stray)}")
    banks = [Bank(*(parts[what].get(seed) for what in ("first", "retry", "other", "full")), [run for run in extra if run.seed == seed])
             for seed in seeds]
    base = banks[0]
    for bank in banks[1:]:
        # Pooled banks may differ in the seed only.
        for field in SAME:
            if field != "bank_sha" and base.first.value(field) != bank.first.value(field):
                raise Mismatch(f"{field} differs: {base.first.value(field)!r} in {base.first.path}, {bank.first.value(field)!r} in {bank.first.path}")
        for what in ("first", "retry", "other", "full"):
            mine, theirs = getattr(base, what), getattr(bank, what)
            if not mine:
                continue
            for field, x, y in (("model", mine.model, theirs.model), ("effort", mine.effort, theirs.effort), ("attempt", mine.attempt, theirs.attempt),
                                ("temperature", mine.value("temperature"), theirs.value("temperature")),
                                ("task_timeout and total_budget", mine.budget(), theirs.budget())):
                if x != y:
                    raise Mismatch(f"{field} differs between banks of the {what} runs: {x!r} in {mine.path}, {y!r} in {theirs.path}")
        if [run.attempt for run in base.more] != [run.attempt for run in bank.more]:
            raise Mismatch(f"attempt numbers of --more differ between the banks {base.first.seed} and {bank.first.seed}")
    seen = set()
    for bank in banks:
        keys = bank.first.tasks.keys() | bank.first.cut
        if seen & keys:
            raise Mismatch(f"seed: the banks overlap, {bank.first.path} repeats tasks of another file")
        seen |= keys
    return banks


# ---- Numbers ----

def template(row):
    """The hand-written part behind a task. Banks differ in names, numbers and planted defects only."""
    return "-".join(row["task"].split("-")[:2])


def share(rows):
    good = sum(row["verified"] for row in rows)
    return dict(passed=good, tasks=len(rows), rate=good / len(rows) if rows else None, interval=exact_interval(good, len(rows)))


def false_claims(rows):
    """Tasks reported as done that fail the hidden tests."""
    return sum(row["ended"] == "finish" and not row["verified"] for row in rows)


def paired(rows):
    """Counts and test for (row of A, row of B) pairs."""
    cells = collections.Counter((bool(a["verified"]), bool(b["verified"])) for a, b in rows)
    out = dict(both=cells[True, True], only_a=cells[True, False], only_b=cells[False, True], neither=cells[False, False])
    groups = collections.defaultdict(int)
    for a, b in rows:
        groups[template(a)] += b["verified"] - a["verified"]
    ahead = sum(x < 0 for x in groups.values()), sum(x > 0 for x in groups.values())
    # Tasks of one template are alike, so the test over templates is the more careful one.
    return dict(out, p=mcnemar(out["only_a"], out["only_b"]), templates=len(groups), templates_a=ahead[0], templates_b=ahead[1],
                templates_p=mcnemar(*ahead))


def policy(rows):
    """`rows` holds (first try, second try or None). Time counts until the last try ended, passed or not."""
    done = [(first["wall_s"] + (second["wall_s"] if second else 0.0), (second or first)["verified"], second or first) for first, second in rows]
    solved = sorted(time for time, good, _ in done if good)
    total = math.fsum(time for time, _, _ in done)
    ranked = solved + [math.inf] * (len(done) - len(solved))
    middle = statistics.median(ranked) if ranked else math.inf
    return dict(tasks=len(done), solved=len(solved), total_s=total, median_solved_s=statistics.median(solved) if solved else None,
                median_all_s=middle if math.isfinite(middle) else None, solved_per_hour=3600 * len(solved) / total if total else None,
                false_claims=false_claims([last for _, _, last in done]))


def repeated(bank, key):
    """The first model again and again. Returns (row of the try that ended it, seconds of all retries).

    An attempt that would end after the time per task counts as a timeout at that time.
    """
    left = bank.retry.budget()[1] - bank.first.tasks[key]["wall_s"]
    spent, row = 0.0, bank.retry.tasks[key]
    for run in (bank.retry, *bank.more):
        row = run.tasks[key]
        if spent + row["wall_s"] > left:
            return dict(row, verified=False, failure="timeout", ended="timeout", wall_s=max(spent, left)), max(spent, left)
        spent += row["wall_s"]
        if row["verified"]:
            break
    return dict(row, wall_s=spent), spent


def second_stage(rows):
    """Cost of the second tries alone."""
    time, good = math.fsum(row["wall_s"] for row in rows), [row["wall_s"] for row in rows if row["verified"]]
    return dict(total_s=time, median_pass_s=statistics.median(good) if good else None, s_per_rescue=time / len(good) if good else None,
                failures=dict(collections.Counter(row["failure"] for row in rows if row["failure"])))


def analyse(banks):
    """All numbers, by category and overall. Pure function of the loaded banks."""
    def part(kind, some):
        def pick(keys, bank):
            return [key for key in keys if kind is None or bank.first.tasks[key]["kind"] == kind]
        failed = [(bank.first.tasks[key], bank.retry.tasks[key], bank.other.tasks[key]) for bank in some for key in pick(bank.pairs, bank)]
        first = [bank.first.tasks[key] for bank in some for key in pick(bank.whole, bank)]
        retry, other = [b for _, b, _ in failed], [c for _, _, c in failed]

        def runs(what):
            return [(bank.first.tasks[key], getattr(bank, what).tasks[key] if key in bank.failed else None)
                    for bank in some for key in pick(bank.whole, bank)]
        out = dict(first=dict(share(first), false_claims=false_claims(first)),
                   retry=dict(share(retry), false_claims=false_claims(retry), **second_stage(retry)),
                   other=dict(share(other), false_claims=false_claims(other), **second_stage(other)),
                   rescue=paired([(b, c) for _, b, c in failed]),
                   policy_retry=policy(runs("retry")), policy_other=policy(runs("other")))
        if all(bank.more for bank in some):
            again = [repeated(bank, key)[0] for bank in some for key in pick(bank.pairs, bank)]
            done = {(bank.first.path, key): repeated(bank, key)[0] for bank in some for key in pick(bank.pairs, bank)}
            out.update(repeat=dict(share(again), false_claims=false_claims(again), **second_stage(again)), repeat_pairs=paired(list(zip(again, other))),
                       policy_repeat=policy([(bank.first.tasks[key], done.get((bank.first.path, key))) for bank in some for key in pick(bank.whole, bank)]))
        if all(bank.full for bank in some):
            both = [(bank.first.tasks[key], bank.full.tasks[key]) for bank in some
                    for key in pick(sorted(bank.first.tasks.keys() & bank.full.tasks.keys()), bank)]
            rows = [b for _, b in both]
            out.update(full=dict(share(rows), false_claims=false_claims(rows), **second_stage(rows)), table=paired(both))
        return out
    kinds = [kind for kind in agentload.KINDS + agentload.JOB_KINDS if any(row["kind"] == kind for bank in banks for row in bank.first.tasks.values())]
    base = banks[0]
    return dict(
        arms={what: run.name for what in ("first", "retry", "other", "full") if (run := getattr(base, what))},
        attempts=[run.attempt for run in (base.retry, *base.more)], budget=dict(first_s=base.first.budget()[0], second_s=base.retry.budget()[0], total_s=base.retry.budget()[1]),
        seeds=[bank.first.seed for bank in banks], categories={kind: part(kind, banks) for kind in kinds}, overall=part(None, banks),
        banks={str(bank.first.seed): part(None, [bank]) for bank in banks},
        neither=[dict(bank=key[0], task=key[1], first=bank.first.tasks[key]["failure"], retry=bank.retry.tasks[key]["failure"],
                      other=bank.other.tasks[key]["failure"]) for bank in banks for key in bank.pairs
                 if not bank.retry.tasks[key]["verified"] and not bank.other.tasks[key]["verified"]],
        cut=sum(len(bank.first.cut) + len(bank.dropped) for bank in banks),
        server_errors={what: n for what in ("first", "retry", "other", "full")
                       if (n := sum(row["failure"] == "server-error" for bank in banks if getattr(bank, what)
                                    for row in getattr(bank, what).tasks.values()))} |
                      ({"more": n} if (n := sum(row["failure"] == "server-error" for bank in banks for run in bank.more
                                                for row in run.tasks.values())) else {}))


# ---- Printing ----

def number(value, form="{:.1f}"):
    return "-" if value is None else form.format(value)


def rate(s):
    if s["rate"] is None:
        return "0/0"
    return f"{s['passed']}/{s['tasks']} = {s['rate']:.0%} [{s['interval'][0]:.0%}, {s['interval'][1]:.0%}]"


def section(name, s):
    out = [f"== {name} ==", f"  stage 1              {rate(s['first'])}"]
    if "table" in s:
        t = s["table"]
        out.append(f"  whole bank           both {t['both']}, only first {t['only_a']}, only other {t['only_b']}, neither {t['neither']}; "
                   f"McNemar p={t['p']:.3f}; other alone {rate(s['full'])}")
    r = s["rescue"]
    out += [f"  rescued by retry     {rate(s['retry'])}", f"  rescued by other     {rate(s['other'])}",
            f"  same failed tasks    both {r['both']}, only retry {r['only_a']}, only other {r['only_b']}, neither {r['neither']}; McNemar p={r['p']:.3f}",
            f"  by template          retry ahead in {r['templates_a']}, other ahead in {r['templates_b']} of {r['templates']}; p={r['templates_p']:.3f}"]
    if "repeat" in s:
        r = s["repeat_pairs"]
        out += [f"  rescued by retries   {rate(s['repeat'])} with all attempts inside the time per task",
                f"  retries and other    both {r['both']}, only retries {r['only_a']}, only other {r['only_b']}, neither {r['neither']}; "
                f"McNemar p={r['p']:.3f}, by template p={r['templates_p']:.3f}"]
    for key in ("retry", *(["repeat"] if "repeat" in s else []), "other"):
        q = s[key]
        out.append(f"  second tries, {key}  {q['total_s']:.0f} s in all, {number(q['s_per_rescue'])} s per rescue, median of a pass {number(q['median_pass_s'])} s; "
                   f"failures {q['failures'] or 'none'}")
    for order, key in (("first, retry", "policy_retry"), ("first, retries", "policy_repeat"), ("first, other", "policy_other")):
        if key not in s:
            continue
        q = s[key]
        out.append(f"  policy {order}  {q['solved']}/{q['tasks']} solved in {q['total_s']:.0f} s, {number(q['solved_per_hour'])} per hour; median time to a pass "
                   f"{number(q['median_solved_s'])} s, over all tasks {number(q['median_all_s'])} s")
    claims = [("stage 1", "first"), ("retry", "retry"), ("other", "other")] + ([("other on the whole bank", "full")] if "full" in s else [])
    out.append("  false completions    " + ", ".join(f"{arm} {s[key]['false_claims']}/{s[key]['tasks']}" for arm, key in claims) +
               f"; left at the end: with retry {s['policy_retry']['false_claims']}, with other {s['policy_other']['false_claims']}")
    return "\n".join(out)


def text(result):
    budget = result["budget"]
    out = [f"{what:6} {name}" for what, name in result["arms"].items()]
    out.append(f"banks {result['seeds']}; seconds per task: first try {budget['first_s']:g}, second try at most {budget['second_s']:g}" +
               (f", both together {budget['total_s']:g}" if budget["total_s"] is not None else "") + ". Intervals are exact, 95%.")
    if len(result["attempts"]) > 1:
        out.append(f"retries: attempts {result['attempts']} one after another until one passes or the time per task is spent")
    out += [section(kind, s) for kind, s in result["categories"].items()] + [section("all categories", result["overall"])]
    if len(result["banks"]) > 1:
        out += [f"bank {seed}: rescued by retry {rate(s['retry'])}, by other {rate(s['other'])}" for seed, s in result["banks"].items()]
    if "table" not in result["overall"]:
        out.append("No run of the other model on whole banks, so the table of both, one or neither is not available.")
    out.append(f"solved by neither second try: {len(result['neither'])}")
    out += [f"  bank {t['bank']} {t['task']}: first {t['first']}, retry {t['retry']}, other {t['other']}" for t in result["neither"]]
    if result["cut"]:
        out.append(f"NOTE: {result['cut']} tasks were cut off by the harness and are left out.")
    if result["server_errors"]:
        out.append(f"WARNING: tasks that ended in a server error count as failures here: {result['server_errors']}. "
                   "They say nothing about the model.")
    return "\n".join(out)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    one = sub.add_parser("failures", help="Write the list of tasks that a run did not verify, for agentload.py run --only")
    one.add_argument("file", type=Path)
    one.add_argument("--out", type=Path, required=True, help="New file")
    one = sub.add_parser("report", help="Compare the two kinds of second try")
    for name, words in (("first", "Stage 1, one file per bank"), ("retry", "The same model again on the failures"),
                        ("other", "The other model or setting on the same failures"), ("full", "The other model on whole banks"),
                        ("more", "Further attempts of the first model on the same failures")):
        one.add_argument(f"--{name}", type=Path, nargs="+", required=name not in ("full", "more"), help=words)
    one.add_argument("--json", action="store_true")
    args = cli.parse_args(argv)
    try:
        if args.command == "failures":
            found = agentload.unsolved(args.file)
            with args.out.open("x") as f:
                json.dump(found, f, indent=1)
                f.write("\n")
            print(f"{len(found['tasks'])} tasks, {found['cut']} cut off and left out: {args.out}")
        else:
            result = analyse(load(args.first, args.retry, args.other, args.full, args.more))
            print(json.dumps(result, indent=1) if args.json else text(result))
        return 0
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
