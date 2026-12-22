"""Long-context copy check. Greedy, synthetic, graded by exact text. Never execute returned code.

Each request shows a long numbered register and asks for a run of entries to be repeated
exactly, then for one sum. Copying makes the suffix drafter propose long runs, so the wide
verification path is exercised beyond the 2,048-token point where sparse attention starts.
A reply is graded line by line against the register itself. No other arm is needed as a
reference, and two arms can also be compared with each other.

A second task rewrites a settings file over three turns. Unchanged lines are copied in long
accepted runs while changed lines are not, and each later turn must copy from the newest
version in the model's own earlier reply, not from the older one in the prompt.

  python3 tools/copycheck.py run OUT.jsonl --port 18500
  python3 tools/copycheck.py grade OUT.jsonl [OTHER.jsonl]
"""
import argparse
import json
import random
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


def grade(answer, want):
    """Exact comparison by line. Returns counts and the first wrong line index."""
    got = [line.rstrip() for line in answer.strip().splitlines()]
    wrong = [i for i, line in enumerate(want) if i >= len(got) or got[i] != line]
    return dict(lines=len(want), wrong=len(wrong), first_wrong=wrong[0] if wrong else None,
                extra=max(0, len(got) - len(want)), total_ok=bool(got) and got[-1] == want[-1],
                ok=not wrong and len(got) == len(want))


def divergence(a, b):
    """Index of the first differing character between two answers, or None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def report(paths):
    arms = [[json.loads(line) for line in Path(p).read_text().splitlines()] for p in paths]
    for rows, path in zip(arms, paths):
        ok = sum(r["grade"]["ok"] for r in rows)
        wrong = sum(r["grade"]["wrong"] for r in rows)
        print(f"{path}: {ok}/{len(rows)} exact replies, {wrong} wrong lines of {sum(r['grade']['lines'] for r in rows)}")
        for r in rows:
            g = r["grade"]
            print(f"  {r['stage']:>4} {r['name']:>10} prompt={r['prompt']:>6} n={r['n']:>5} wrong={g['wrong']:>3} first_wrong={g['first_wrong']} "
                  f"extra={g['extra']} total_ok={g['total_ok']} finish={r['finish']} decode={r['decode'] and round(r['decode'], 1)}")
    if len(arms) == 2:
        both = {(r["stage"], r["name"], r["lap"]): r for r in arms[1]}
        for r in arms[0]:
            other = both.get((r["stage"], r["name"], r["lap"]))
            label = f"  {r['stage']:>4} {r['name']:>10} lap {r['lap']}"
            if other is None:
                continue
            if r["request_sha"] != other["request_sha"]:
                print(label, "different request (earlier replies differed)")
                continue
            at = divergence(r["answer"], other["answer"])
            print(label, "identical" if at is None else f"differs at character {at} of {len(r['answer'])}")
    return arms


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("mode", choices=["run", "grade"])
    cli.add_argument("files", nargs="+", type=Path)
    cli.add_argument("--port", type=int, default=18500)
    cli.add_argument("--start-at", type=float)
    cli.add_argument("--repeat", type=int, default=2, help="Send the whole set this many times")
    args = cli.parse_args()
    if args.mode == "grade":
        report(args.files)
    else:
        args.files[0].parent.mkdir(exist_ok=True, parents=True)
        with args.files[0].open("x") as out:
            def send(stage, name, body, want, lap):
                row = bench2.run(args.port, stage, name, body, None, timeout=900,
                                 start_at=args.start_at if state["first"] else None)
                state["first"] = False
                row.update(lap=lap, grade=grade(row["answer"], want))
                print(json.dumps(row), file=out, flush=True)
                print(lap, stage, name, row["prompt"], row["n"], row["grade"], flush=True)
                return row

            state = dict(first=True)
            for lap in range(args.repeat):
                for name, body, want in cases():
                    send("copy", name, body, want, lap)
                for name, body, want in continued():
                    # Only the copied lines are graded; the story is compared between builds.
                    row = bench2.run(args.port, "cont", name, body, None, timeout=900)
                    state["first"] = False
                    copied = "\n".join(row["answer"].strip().splitlines()[:len(want)])
                    row.update(lap=lap, grade=grade(copied, want))
                    print(json.dumps(row), file=out, flush=True)
                    print(lap, "cont", name, row["prompt"], row["n"], row["grade"], flush=True)
                for size in CHAINS:
                    for seed in (1, 2):
                        messages = []
                        for turn, (text, want) in enumerate(chain(size, seed)):
                            messages.append(dict(role="user", content=text))
                            body = dict(BODY, max_tokens=len(want) * 20 + 64, messages=list(messages))
                            row = send("edit", f"{size}-{seed}-t{turn + 1}", body, want, lap)
                            # The model's real reply becomes history, as it would in a session.
                            messages.append(dict(role="assistant", content=row["answer"]))
        report(args.files[:1])
