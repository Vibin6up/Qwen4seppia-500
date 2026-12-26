"""Check completed synthetic long-context groups offline. Keep event files private."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from long_context import DIGEST, LONG, WARM, fixture, grade, verify


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_group(n, phase, group):
    require(group["phase"] == phase, "Unexpected phase")
    rows = group["rows"]
    require(sorted(r["worker"] for r in rows) == list(range(n)), "Missing or duplicate worker")
    wall = group["seconds"]
    require(math.isfinite(wall) and wall > 0, "Invalid elapsed time")
    for r in rows:
        i = r["worker"]
        start, first, last, end = (r[k] for k in ("start", "first", "last", "end"))
        require(start <= first <= last <= end and start < end, "Invalid stream times")
        limit = fixture(n, phase, i)[2]
        require(type(r["tokens"]) is int and 0 < r["tokens"] <= limit + 2, "Invalid output count")
        ok, foreign = grade(n, phase, i, r["answer"], r["finish"])
        require(not foreign, "Foreign worker marker")
        require(ok and phase in LONG, "Expected exact long answer and normal stop")
        cap = 1048576 // n
        require(type(r["prompt"]) is int and cap - 1024 <= r["prompt"] <= cap - limit,
                "Prompt outside context band")
        if phase in WARM:
            require(type(r["cached"]) is int and r["prompt"] - 256 <= r["cached"] <= r["prompt"],
                    "Insufficient prefix reuse")
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    require(wall >= span, "Group time excludes requests")
    overlap = min(r["last"] for r in rows) - max(r["first"] for r in rows)
    if phase in WARM:
        require(overlap > 0, "No common streaming interval")
    return dict(seconds=wall, tokens=sum(r["tokens"] for r in rows), overlap=max(0, overlap),
                first_p50=median(r["first"] - r["start"] for r in rows))


def summarize(n, groups):
    verify(n)
    require(len(groups) == len(LONG), "Expected cold and four warm groups")
    checked = {k: check_group(n, k, g) for k, g in zip(LONG, groups)}
    elapsed = sum(checked[k]["seconds"] for k in WARM)
    tokens = sum(checked[k]["tokens"] for k in WARM)
    rates = []
    for i in range(n):
        own = [r for g in groups if g["phase"] in WARM for r in g["rows"] if r["worker"] == i]
        rates.append(sum(r["tokens"] for r in own) / sum(r["end"] - r["start"] for r in own))
    return dict(groups=checked, warm_aggregate=tokens / elapsed, equal_share=tokens / elapsed / n,
                worker_rates=rates, worker_mean=sum(rates) / n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clients", type=int, choices=DIGEST)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.clients, json.loads(args.events.read_text())), indent=2))
