"""Recompute local performance and compare answer fingerprints without executing outputs."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import bench
from verify_results import check, inputs


def summarize(rows):
    suite = {187: "core", 193: "full"}.get(len(rows))
    check(suite and [r["request_sha"] for r in rows] == inputs(suite), "incomplete or different inputs")
    for row in rows:
        if row["stage"] != "tool":
            check(bench.digest(row["answer"].encode()) == row["sha"], "answer hash")
    data = {}
    for label, stages in [("chat", ("timed", "fresh")), ("python", ("code",))]:
        subset = [r for r in rows if r["stage"] in stages]
        check(all(r["decode"] and not r["reasoning"] for r in subset), "invalid stream")
        n = sum(r["n"] - 1 for r in subset)
        seconds = sum((r["n"] - 1) / r["decode"] for r in subset)
        times = sorted(r["first_ms"] for r in subset)
        wall = sum(r["elapsed"] for r in subset)
        data.update({label + "_tokens_after_first": n, label + "_seconds": round(seconds, 8),
                     label + "_tps": round(n / seconds, 4), label + "_wall_seconds": round(wall, 8),
                     label + "_overall": round((n + len(subset)) / wall, 4),
                     label + "_first_ms": round(statistics.median(times), 3),
                     label + "_p95_ms": round(times[(95 * len(times) - 1) // 100], 3),
                     label + "_peak": round(max(r["decode"] for r in subset), 3),
                     label + "_truncated": sum(r["finish"] == "length" for r in subset),
                     label + "_hash": bench.digest("".join(r["sha"] for r in subset).encode())})
    data["over300"] = sum(r["decode"] >= 300 for r in rows if r["stage"] in ("timed", "fresh"))
    for stage in ("quality", "tool", "check", "extra"):
        data[stage + "_ok"] = sum(r["check"] is True for r in rows if r["stage"] == stage)
    data["inputs"] = bench.digest("".join(row["request_sha"] for row in rows).encode())
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", nargs="+", type=Path)
    args = cli.parse_args()
    with (Path(__file__).resolve().parents[1] / "results/public55.csv").open() as f:
        references = list(csv.DictReader(f))
    for path in args.files:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        data = summarize(rows)
        print(path)
        bench.report(rows)
        for label in ("chat", "python"):
            matches = [ref["variant"] for ref in references if ref[label+"_hash"] == data[label+"_hash"]]
            print(label, "exact output sets matching PUBLIC55:", matches or "none")
        print("Chat >=300 tok/s:", data["over300"], "/ 60. Truncated:", data["chat_truncated"])
