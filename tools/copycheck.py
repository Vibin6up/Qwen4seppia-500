"""Long-context copy check. Greedy, synthetic, graded by exact text. Never execute returned code.

Each request shows a long numbered register and asks for a run of entries to be repeated
exactly, then for one sum. Copying makes the suffix drafter propose long runs, so the wide
verification path is exercised beyond the 2,048-token point where sparse attention starts.
A reply is graded line by line against the register itself. No other arm is needed as a
reference, and two arms can also be compared with each other.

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


def cases(seeds=(1, 2)):
    return [(f"{size}-{seed}", *case(size, span, seed)) for size, span in zip(SIZES, SPANS) for seed in seeds]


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
            print(f"  {r['name']:>8} prompt={r['prompt']:>6} n={r['n']:>5} wrong={g['wrong']:>3} first_wrong={g['first_wrong']} "
                  f"extra={g['extra']} total_ok={g['total_ok']} finish={r['finish']} decode={r['decode'] and round(r['decode'], 1)}")
    if len(arms) == 2:
        both = {r["name"]: r for r in arms[1]}
        for r in arms[0]:
            other = both.get(r["name"])
            if other and r["request_sha"] == other["request_sha"]:
                at = divergence(r["answer"], other["answer"])
                print(f"  {r['name']:>8} identical" if at is None else f"  {r['name']:>8} differs at character {at} of {len(r['answer'])}")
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
            first = True
            for lap in range(args.repeat):
                for name, body, want in cases():
                    row = bench2.run(args.port, "copy", name, body, None, timeout=600,
                                     start_at=args.start_at if first else None)
                    first = False
                    row.update(lap=lap, grade=grade(row["answer"], want))
                    print(json.dumps(row), file=out, flush=True)
                    print(lap, name, row["prompt"], row["n"], row["grade"], flush=True)
        report(args.files[:1])
