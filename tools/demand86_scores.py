"""Recompute aggregate FE rates from four complete client logs without exporting text."""
import argparse
import csv
import json
from pathlib import Path
import sys

from lane_bench import LONG, SHORT, WARM
from sm86_timing import analyze, pairs
from splice_metrics import timings

TRIALS = ("NAME160A2", "UNION8", "RESOLVE-B", "WIDE-B")


def score(trial, lines, reference):
    report = analyze(lines)
    summary = report["summary"]
    groups = list(map(json.loads, lines))[1:-1]
    t = timings(groups)
    if pairs(reference, lines):
        raise ValueError("Different answers or failures. Report separately.")
    if {r["prompt"] for r in groups[3]["rows"]} != {130558}:
        raise ValueError("Different cold input length")
    return dict(trial=trial, workers=8, context_each=131072, initial_each=130558,
                cold_s=summary["cold_s"], warm_tokens=t["generated"],
                warm_s=round(t["wall_s"], 9), aggregate_tps=round(t["aggregate"], 2),
                mean_worker_tps=summary["mean_worker_tps"],
                p50_first_ms=round(t["p50_ms"], 2), p95_first_ms=round(t["p95_ms"], 2),
                first_wait_sum_s=round(t["first_s"], 6),
                short_pass=sum(report["tasks"][k]["passed"] for k in SHORT),
                short_total=24, long_pass=sum(report["tasks"][k]["passed"] for k in LONG),
                long_total=40, **{k+"_tps": summary["task_tps"][k] for k in WARM})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", type=Path, nargs=4, help="rates files in order " + ", ".join(TRIALS))
    logs = [p.read_text().splitlines() for p in ap.parse_args().logs]
    rows = [score(name, data, logs[0]) for name, data in zip(TRIALS, logs)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
