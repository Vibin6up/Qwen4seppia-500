"""Long-context copy check. Greedy, synthetic, graded by exact text. Never execute returned code.

Each request shows a long numbered register and asks for a run of entries to be repeated
exactly, then for one sum. Copying makes the suffix drafter propose long runs, so the wide
verification path is exercised beyond the 2,048-token point where sparse attention starts.
A reply is graded line by line against the register itself. No other arm is needed as a
reference, and two arms can also be compared with each other.

A second task rewrites a settings file over three turns. Unchanged lines are copied in long
accepted runs while changed lines are not, and each later turn must copy from the newest
version in the model's own earlier reply, not from the older one in the prompt.

Three more stages are optional:
  short  a rewrite that stays below 1,900 tokens in total, so attention is dense throughout
  ends   the same copy stopped at 300 to 315 tokens, compared with the full reply
  tool   a forced tool call whose argument is a copied run, with and without streaming

  python3 tools/copycheck.py run OUT.jsonl --port 18500 [--stages cases,cont,edit,short,ends]
  python3 tools/copycheck.py grade OUT.jsonl [OTHER.jsonl ...] [--engine-log LOG [--require-wide N]]

grade exits with 1 when a check of the optional stages or of the engine log fails.
"""
import argparse
import itertools
import json
import random
import re
import sys
import time
from pathlib import Path

import bench2

WORDS = ("amber basil cedar delta ember fjord grove harbor indigo juniper kestrel lumen "
         "meadow nectar onyx pewter quartz russet saffron thistle umber velvet willow zephyr").split()
SIZES = (150, 400, 1000)      # entries in the register: about 3K, 8K and 20K prompt tokens
SPANS = (40, 60, 60)          # entries to repeat


def entry(rng, j):
    note = " ".join(rng.choice(WORDS) for _ in range(4))
    return f"Item {j:04}: shelf {rng.randrange(100):02}, count {rng.randrange(1000):03}, status {rng.choice(('active', 'held', 'retired'))}, note {note}."


def case(size, span, seed):
    """Request body and the exact expected lines."""
    rng = random.Random(f"copycheck-{seed}-{size}")
    lines = [entry(rng, j) for j in range(size)]
    first = rng.randrange(size // 4, size - span - 1)
    want = lines[first:first + span]
    counts = [int(line.split("count ")[1][:3]) for line in want[:3]]
    ask = (f"Repeat items {first:04} through {first + span - 1:04} exactly as written above, one per line, "
           f"with nothing before them. After the last one write a line of the form TOTAL=<number>, where the "
           f"number is the sum of the counts of the first three items you repeated.")
    body = dict(model="qwen4-35b-a3b", temperature=0, max_tokens=span * 34 + 64, reasoning_effort="none",
                stream=True, stream_options={"include_usage": True},
                messages=[dict(role="user", content="Storeroom register.\n" + "\n".join(lines) + "\n\n" + ask)])
    return body, want + [f"TOTAL={sum(counts)}"]


def continued(seeds=(11, 12, 13, 14)):
    """Sampled tasks that copy and then write freely. These grade nothing beyond the copied lines.

    They are a detector. After a copied run the free text is sampled, so any change in what
    attention can see shifts a later token, and two builds that compute the same thing give
    the same text for the same seed.
    """
    out = []
    for seed in seeds:
        body, want = case(400, 40, seed)
        body = dict(body, temperature=1.0, top_k=20, top_p=0.95, seed=5000 + seed, max_tokens=40 * 34 + 900)
        body["messages"] = [dict(body["messages"][0], content=body["messages"][0]["content"] +
                                 " Below the TOTAL line, write a story of about 300 words set in this storeroom "
                                 "that uses at least six of the note words you just repeated.")]
        out.append((f"400-{seed}", body, want[:-1]))
    return out


def cases(seeds=(1, 2)):
    return [(f"{size}-{seed}", *case(size, span, seed)) for size, span in zip(SIZES, SPANS) for seed in seeds]


CHAINS = (120, 300)           # lines in the settings file: about 1.7K and 4K prompt tokens at the first turn
BODY = dict(model="qwen4-35b-a3b", temperature=0, reasoning_effort="none", stream=True,
            stream_options={"include_usage": True})


def chain(size, seed):
    """Three turns as (user text, expected reply lines). Changes accumulate on the true file."""
    rng = random.Random(f"copycheck-edit-{seed}-{size}")

    def value():
        return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(100):02}"

    lines = [f"setting_{j:04} = {value()}" for j in range(size)]
    original = "\n".join(lines)
    first = rng.randrange(size // 3, size // 2)
    span = range(first, first + 40)           # the third turn asks for this part again
    outside = sorted(set(range(size)) - set(span))
    asks = ("Settings file.\n" + original + "\n\nApply these changes and then write out the complete file, "
            "every line in order, with nothing before or after it:\n",
            "Apply these further changes to the file you just wrote and write out the complete file again "
            "in the same way:\n")
    turns = []
    for ask in asks:
        changes = []
        for j in sorted(rng.sample(outside, 3) + rng.sample(list(span), 2)):
            new = value()
            while lines[j].endswith(" " + new):
                new = value()
            lines[j] = f"setting_{j:04} = {new}"
            changes.append(f"- setting_{j:04} becomes {new}")
        turns.append((ask + "\n".join(changes), list(lines)))
    turns.append((f"Now write out only lines setting_{span[0]:04} through setting_{span[-1]:04} of the current file, "
                  f"exactly, with nothing before or after them.", [lines[j] for j in span]))
    return turns


SHORT_LINES, SHORT_CHANGES = 52, 8
SHORT_LIMIT = 1900            # prompt plus reply; sparse attention starts at 2,048


def short(seeds=(1, 2)):
    """Rewrite a small settings file. Evenly spread changes break the copy into many runs."""
    out = []
    for seed in seeds:
        rng = random.Random(f"copycheck-short-{seed}")

        def value():
            return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(100):02}"

        lines = [f"setting_{j:04} = {value()}" for j in range(SHORT_LINES)]
        original, changes = "\n".join(lines), []
        step = SHORT_LINES / SHORT_CHANGES
        for j in (int(step * (i + 0.5)) for i in range(SHORT_CHANGES)):
            new = value()
            while lines[j].endswith(" " + new):
                new = value()
            lines[j] = f"setting_{j:04} = {new}"
            changes.append(f"- setting_{j:04} becomes {new}")
        text = (f"Settings file {seed}.\n" + original + "\n\nApply these changes and then write out the complete file, "
                "every line in order, with nothing before or after it:\n" + "\n".join(changes))
        body = dict(BODY, max_tokens=1000, messages=[dict(role="user", content=text)])
        out.append((f"{SHORT_LINES}-{seed}", body, lines))
    return out


CAPS = range(300, 316)


def ends(seed=1):
    """The first copy task in full, then stopped at each length in CAPS.

    Each request has its own first line. Without it the engine would resume the parked prompt of
    an earlier request, and a resumed prompt gives the suffix matcher no text to propose from.
    """
    out = []
    for cap in (None, *CAPS):
        body, want = case(150, 40, seed)
        name = f"150-{seed}-" + (f"cap{cap}" if cap else "full")
        text = body["messages"][0]["content"].replace("Storeroom register.", f"Storeroom register, print {name}.", 1)
        body = dict(body, max_tokens=cap or body["max_tokens"], messages=[dict(role="user", content=text)])
        out.append((name, body, want))
    return out


SAVE = dict(type="function", function=dict(
    name="save", description="Save text to a file.",
    parameters=dict(type="object", properties=dict(text=dict(type="string", description="The exact text to save")),
                    required=["text"])))


def tool_cases(seed=1):
    """Forced calls of save(text) with a copied run as the text, each not streamed and streamed."""
    out = []
    for size, span in zip(SIZES, SPANS):
        body, want = case(size, span, seed)
        want = want[:-1]
        register = body["messages"][0]["content"].split("\n\n")[0]
        ask = (f"Call the tool save once. Its text must be items {want[0][5:9]} through {want[-1][5:9]} exactly as "
               f"written above, one per line, with nothing before or after them.")
        body = dict(body, max_tokens=span * 34 + 200, tools=[SAVE],
                    tool_choice=dict(type="function", function=dict(name="save")),
                    messages=[dict(role="user", content=register + "\n\n" + ask)])
        plain = {k: v for k, v in body.items() if k != "stream_options"}
        out.append((f"{size}-{seed}", dict(plain, stream=False), want))
        out.append((f"{size}-{seed}-stream", body, want))
    return out


TOOL_EDITS = (60, 150)        # lines in the file: below and above the 2,048-token start of sparse attention


def tool_edit_cases(seed=1):
    """Forced calls of save(text) whose text is a settings file with every fourth value changed.

    Every row repeats a row of the prompt up to its value, so a suffix-matching drafter keeps proposing the
    old value where the model must write the new one. Each case not streamed and streamed."""
    out = []
    for size in TOOL_EDITS:
        rng = random.Random(f"copycheck-tooledit-{seed}-{size}")

        def value():
            return f"{rng.choice(WORDS)}-{rng.choice(WORDS)}-{rng.randrange(100):02}"

        lines = [f"setting_{j:04} = {value()}" for j in range(size)]
        original, changes = "\n".join(lines), []
        for j in range(2, size, 4):
            new = value()
            while lines[j].endswith(" " + new):
                new = value()
            lines[j] = f"setting_{j:04} = {new}"
            changes.append(f"- setting_{j:04} becomes {new}")
        ask = ("Settings file.\n" + original + "\n\nApply these changes:\n" + "\n".join(changes) +
               "\n\nThen call the tool save once. Its text must be the complete changed file, every line in "
               "order, with nothing before or after it.")
        body = dict(BODY, max_tokens=size * 20 + 200, tools=[SAVE],
                    tool_choice=dict(type="function", function=dict(name="save")),
                    messages=[dict(role="user", content=ask)])
        plain = {k: v for k, v in body.items() if k != "stream_options"}
        out.append((f"edit{size}-{seed}", dict(plain, stream=False), list(lines)))
        out.append((f"edit{size}-{seed}-stream", body, list(lines)))
    return out


def tool_row(rec, got):
    """Common row for a streamed or plain tool reply. The answer is the parsed text argument."""
    if "payload" in rec:
        payload = rec.pop("payload")
        choice, usage = payload["choices"][0], payload.get("usage") or {}
        message = choice["message"]
        calls = [dict(name=c["function"]["name"], arguments=c["function"]["arguments"])
                 for c in message.get("tool_calls") or []]
        row = dict(rec, prompt=usage.get("prompt_tokens"), n=usage.get("completion_tokens"),
                   cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   finish=choice["finish_reason"], decode=None, content=message.get("content") or "",
                   timings=payload.get("timings"))
    else:
        row = bench2.digest_events(rec, got)
        calls = row.get("tool_calls") or []
        row["content"] = row["answer"]
    row.update(tool_calls=calls, arguments=calls[0]["arguments"] if calls else None, answer="", tool_error=None)
    try:
        call, = calls
        text = json.loads(call["arguments"])["text"]
        if call["name"] != "save" or not isinstance(text, str):
            raise ValueError("not save(text: string)")
        row["answer"] = text
    except (ValueError, KeyError, TypeError) as e:
        row["tool_error"] = f"{len(calls)} calls, {type(e).__name__}: {e}"
    return row


def grade(answer, want):
    """Exact comparison by line. Returns counts and the first wrong line index.

    wrong counts by position, so one repeated line makes every later line wrong. absent counts
    the expected lines that appear nowhere in the reply.
    """
    got = [line.rstrip() for line in answer.strip().splitlines()]
    wrong = [i for i, line in enumerate(want) if i >= len(got) or got[i] != line]
    return dict(lines=len(want), wrong=len(wrong), absent=len([line for line in want if line not in set(got)]),
                first_wrong=wrong[0] if wrong else None,
                extra=max(0, len(got) - len(want)), total_ok=bool(got) and got[-1] == want[-1],
                ok=not wrong and len(got) == len(want))


def divergence(a, b):
    """Index of the first differing character between two answers, or None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def first_line_difference(a, b):
    """(line index, line in a, line in b) for the first differing line, or None when equal."""
    for i, (x, y) in enumerate(itertools.zip_longest(a.splitlines(), b.splitlines())):
        if x != y:
            return i, x, y
    return None


def capped_grade(answer, want):
    """Grade the complete lines of a reply that was stopped in the middle of a line."""
    lines = answer.splitlines()[:-1]
    return grade("\n".join(lines), want[:len(lines)])


def check_ends(rows):
    """Every stopped reply must be the start of the full reply of the same lap. Returns failures."""
    bad = []
    full = {(r["lap"], r["name"].rsplit("-", 1)[0]): r for r in rows if r["name"].endswith("-full")}
    for r in rows:
        if r["name"].endswith("-full"):
            continue
        ref = full.get((r["lap"], r["name"].rsplit("-", 1)[0]))
        label = f"ends {r['name']} lap {r['lap']}"
        if ref is None:
            bad.append(f"{label}: no full reply to compare with")
            continue
        at = divergence(r["answer"], ref["answer"][:len(r["answer"])])
        print(f"  {label}: n={r['n']} of {ref['n']}, " +
              ("start of the full reply" if at is None else f"differs at character {at} of {len(r['answer'])}"))
        if at is not None:
            bad.append(f"{label}: differs from the full reply at character {at}")
        if not r["answer"]:
            bad.append(f"{label}: empty reply")
        if r["n"] != int(r["name"].rsplit("cap", 1)[1]) or r["finish"] != "length":
            bad.append(f"{label}: stopped with n={r['n']} and finish={r['finish']}")
        if r.get("cached"):
            bad.append(f"{label}: {r['cached']} prompt tokens came from an earlier request")
    return bad


W19 = re.compile(r"\bW19 (\d+) (\d+) (\d+) (\d+) (\d+)\s*$")
WIDE_STAGES = ("copy", "edit", "short")


def match_log(rows, text):
    """Pair rows with W19 lines. Returns ([line per row] or None, message).

    One engine often serves other clients before and after this one, so the rows are matched to
    one uninterrupted run of lines. Tokens must agree for every row, and rounds where known.
    """
    lines = [tuple(map(int, m.groups())) for m in map(W19.search, text.splitlines()) if m]

    def fits(row, line):
        rounds = (row.get("timings") or {}).get("spec_rounds")
        return row["n"] == line[0] and rounds in (None, line[1])

    starts = [i for i in range(len(lines) - len(rows) + 1)
              if all(fits(r, line) for r, line in zip(rows, lines[i:]))]
    if not rows or len(starts) != 1:
        return None, (f"{len(lines)} W19 lines for {len(rows)} rows, and {len(starts)} places where all token "
                      f"counts agree. Skipped.")
    at = starts[0]
    return lines[at:at + len(rows)], (f"{len(lines)} W19 lines, rows match lines {at + 1} to {at + len(rows)}")


def check_rounds(rows, text, require_wide=None):
    """Print wide rounds per row and stage. Returns failures."""
    lines, message = match_log(rows, text)
    print("engine log:", message)
    if lines is None:
        return ["engine log does not match the rows"]
    bad, totals = [], {}
    for r, (tokens, rounds, accepted, four, eight) in zip(rows, lines):
        other = rounds - four - eight
        kind = "linear or single" if r["stage"] == "tool" else "wide"
        print(f"  {r['stage']:>5} {r['name']:>14} lap {r['lap']} tokens={tokens} rounds={rounds} accepted={accepted} "
              f"4-row={four} 8-row={eight} {kind}={other}")
        if r["stage"] == "tool" and not 0 < other < tokens:
            bad.append(f"tool {r['name']} lap {r['lap']}: {other} linear or single rounds for {tokens} tokens")
        total = totals.setdefault(r["stage"], [0, 0, 0])
        for i, value in enumerate((tokens, rounds, other)):
            total[i] += value
    for stage, (tokens, rounds, other) in totals.items():
        kind = "linear or single" if stage == "tool" else "wide"
        print(f"  {stage} total: tokens={tokens} rounds={rounds} {kind}={other}")
        if require_wide is not None and stage in WIDE_STAGES and other < require_wide:
            bad.append(f"{stage}: {other} wide rounds, fewer than {require_wide}")
    if require_wide is not None and not set(totals) & set(WIDE_STAGES):
        bad.append("no stage in this file is expected to run wide rounds")
    return bad


def compare(rows, others):
    both = {(r["stage"], r["name"], r["lap"]): r for r in others}
    for r in rows:
        other = both.get((r["stage"], r["name"], r["lap"]))
        label = f"  {r['stage']:>4} {r['name']:>10} lap {r['lap']}"
        if other is None:
            continue
        if r["request_sha"] != other["request_sha"]:
            print(label, "different request (earlier replies differed)")
            continue
        at = divergence(r["answer"], other["answer"])
        note = "identical" if at is None else f"differs at character {at} of {len(r['answer'])}"
        if r["stage"] == "tool" and (r["tool_error"] or other["tool_error"]):
            note = f"not comparable: {r['tool_error'] or 'ok'} | {other['tool_error'] or 'ok'}"
        elif r["stage"] == "tool" and at is not None:
            line, x, y = first_line_difference(r["answer"], other["answer"]) or (None, None, None)
            note += f", line {line}: {x!r} | {y!r}"
        print(label, note)


def report(paths, engine_log=None, require_wide=None):
    """Print the grades. Returns (rows per file, failures of the optional checks)."""
    arms = [[json.loads(line) for line in Path(p).read_text().splitlines()] for p in paths]
    bad = []
    for rows, path in zip(arms, paths):
        ok = sum(r["grade"]["ok"] for r in rows)
        wrong = sum(r["grade"]["wrong"] for r in rows)
        absent = [r["grade"]["absent"] for r in rows if "absent" in r["grade"]]
        print(f"{path}: {ok}/{len(rows)} exact replies, {wrong} wrong lines of {sum(r['grade']['lines'] for r in rows)}" +
              (f", {sum(absent)} absent" if absent else ""))
        for r in rows:
            g = r["grade"]
            print(f"  {r['stage']:>4} {r['name']:>10} prompt={r['prompt']:>6} n={r['n']:>5} wrong={g['wrong']:>3} first_wrong={g['first_wrong']} "
                  f"absent={g.get('absent', '-')} "
                  f"extra={g['extra']} total_ok={g['total_ok']} finish={r['finish']} decode={r['decode'] and round(r['decode'], 1)}" +
                  (f" tool_error={r['tool_error']}" if r.get("tool_error") else ""))
            if r["stage"] == "short" and r["prompt"] + r["n"] > SHORT_LIMIT:
                bad.append(f"{path}: short {r['name']} lap {r['lap']} used {r['prompt'] + r['n']} tokens, more than {SHORT_LIMIT}")
        bad += [f"{path}: {x}" for x in check_ends([r for r in rows if r["stage"] == "ends"])]
    for (a, first), (b, second) in itertools.combinations(zip(paths, arms), 2):
        if len(arms) > 2:
            print(f"{a} | {b}")
        compare(first, second)
    if engine_log is not None:
        bad += check_rounds(arms[0], Path(engine_log).read_text(errors="replace"), require_wide)
    for line in bad:
        print("FAIL", line)
    return arms, bad


STAGES = ("cases", "cont", "edit", "short", "ends", "tool", "tooledit")
DEFAULT_STAGES = "cases,cont,edit"


def stage_list(text):
    names = text.split(",")
    unknown = [n for n in names if n not in STAGES]
    if unknown or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"Use each of {','.join(STAGES)} at most once, separated by commas")
    return names


def run_lap(lap, stages, send):
    """Send one lap. Every lap has its own registers, so none resumes a prompt of an earlier lap."""
    def seeds(*base):
        return tuple(s + 100 * lap for s in base)

    for stage in stages:
        if stage == "cases":
            for name, body, want in cases(seeds(1, 2)):
                send("copy", name, body, want, lap)
        elif stage == "cont":
            for name, body, want in continued(seeds(11, 12, 13, 14)):
                # Only the copied lines are graded; the story is compared between builds.
                send("cont", name, body, want, lap,
                     lambda answer, want: grade("\n".join(answer.strip().splitlines()[:len(want)]), want))
        elif stage == "edit":
            for size in CHAINS:
                for seed in seeds(1, 2):
                    messages = []
                    for turn, (text, want) in enumerate(chain(size, seed)):
                        messages.append(dict(role="user", content=text))
                        body = dict(BODY, max_tokens=len(want) * 20 + 64, messages=list(messages))
                        row = send("edit", f"{size}-{seed}-t{turn + 1}", body, want, lap)
                        # The model's real reply becomes history, as it would in a session.
                        messages.append(dict(role="assistant", content=row["answer"]))
        elif stage == "short":
            for name, body, want in short(seeds(1, 2)):
                send("short", name, body, want, lap)
        elif stage == "ends":
            for name, body, want in ends(*seeds(1)):
                send("ends", name, body, want, lap, grade if name.endswith("-full") else capped_grade)
        elif stage == "tool":
            for name, body, want in tool_cases(*seeds(1)):
                send("tool", name, body, want, lap)
        elif stage == "tooledit":
            # Rows carry the stage "tool": same reply parsing and the same round checks.
            for name, body, want in tool_edit_cases(*seeds(1)):
                send("tool", name, body, want, lap)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("mode", choices=["run", "grade"])
    cli.add_argument("files", nargs="+", type=Path)
    cli.add_argument("--port", type=int, default=18500)
    cli.add_argument("--start-at", type=float)
    cli.add_argument("--repeat", type=int, default=1, help="Send the set this many times, with new registers each time")
    cli.add_argument("--stages", type=stage_list, default=DEFAULT_STAGES, help="Comma-separated: " + ",".join(STAGES))
    cli.add_argument("--engine-log", type=Path, help="grade: engine log of the first file, for its W19 lines")
    cli.add_argument("--require-wide", type=int, metavar="N",
                     help="grade: fail when stage copy, edit or short has fewer than N wide rounds in total")
    args = cli.parse_args(argv)
    if args.require_wide is not None and args.engine_log is None:
        cli.error("--require-wide needs --engine-log")
    if args.mode == "grade":
        _, bad = report(args.files, args.engine_log, args.require_wide)
        return 1 if bad else 0
    args.files[0].parent.mkdir(exist_ok=True, parents=True)
    with args.files[0].open("x") as out:
        state = dict(start_at=args.start_at)

        def send(stage, name, body, want, lap, grader=grade):
            kw = dict(timeout=900, start_at=state.pop("start_at", None))
            if stage == "tool":
                rec, events = bench2.post(args.port, body, **kw)
                rec.update(stage=stage, name=name, t=time.time())
                row = tool_row(rec, events)
            else:
                row = bench2.run(args.port, stage, name, body, None, **kw)
            row.update(lap=lap, grade=grader(row["answer"], want))
            print(json.dumps(row), file=out, flush=True)
            print(lap, stage, name, row["prompt"], row["n"], row["grade"], flush=True)
            return row

        for lap in range(args.repeat):
            run_lap(lap, args.stages, send)
    report(args.files[:1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
