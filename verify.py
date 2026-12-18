"""Verify the public evidence or compare two local screen/validation directories."""
import argparse
import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
MAIN = "warm code0 prose0 code1 prose1 code2 prose2 talk fix plan 4k prime follow edit late late2 early".split()
CHECKS = "fix-long plan-long base tail-a tail-b unrelated tail-after-switch head tail-after-head".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files():
    lines = (RESULTS / "SHA256SUMS").read_text().splitlines()
    files = {p.name: p for p in RESULTS.glob("*.jsonl")}
    require(len(files) == len(lines) == 9, "Expected nine evidence files")
    for line in lines:
        digest, name = line.split()
        path = files.pop(name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch in {name}")
        for record in path.read_text().splitlines():
            require("answer" not in json.loads(record), f"Raw answer in {name}")
    print("All nine evidence checksums match.")


def load(path, expected):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    names = [r.get("name", r.get("label")) for r in rows]
    require(names == expected, f"Missing or out-of-order requests in {path}")
    for r in rows:
        require(math.isfinite(r["elapsed"]) and r["elapsed"] > 0, f"Invalid duration in {path}")
        if "answer" in r:
            digest = hashlib.sha256(r["answer"].encode()).hexdigest()
            require(digest == r["sha"], f"Answer checksum mismatch in {path}")
    return dict(zip(names, rows))


def read_pair(base, filename, published):
    if published:
        suffix = "" if filename == "main" else "-checks"
        return RESULTS / f"{base}{suffix}.jsonl"
    return Path(base) / f"{filename}.jsonl"


def verify(pair):
    public = not pair
    pair = pair or ["control1", "retain1"]
    if public:
        verify_files()
    runs = []
    for base in pair:
        main = load(read_pair(base, "main", public), MAIN)
        checks = load(read_pair(base, "checks", public), CHECKS)
        runs.append(main | checks)
    left, right = runs
    for name in left:
        key = "request_sha" if name in MAIN else "input_sha"
        require(left[name][key] == right[name][key], f"Unmatched input for {name}")
    changed = [name for name in left if left[name]["sha"] != right[name]["sha"]]
    print(f"Matching output hashes: {len(left)-len(changed)}/{len(left)}. Changes: {changed}")
    for arm, rows in zip(pair, runs):
        failed = [name for name, r in rows.items() if r.get("check", r.get("exact")) is False]
        print(f"{arm} strict failures: {failed}")
        if public:
            require(failed == ["fix", "plan", "fix-long", "plan-long", "tail-b"], "Check results changed")

    def report(label, names, field, expected):
        a, b = [sum(Decimal(str(rows[k][field])) for k in names) for rows in runs]
        if field == "first_ms":
            a, b = a / 1000, b / 1000
        displayed = [x.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP) for x in (a, b)]
        print(f"{label}: {displayed[0]} s -> {displayed[1]} s ({(b/a-1):+.1%} elapsed)")
        if public:
            require(tuple(map(float, displayed)) == expected, f"Unexpected {label} total")

    report("16K first token", ["edit"], "first_ms", (2.256, 0.590))
    report("16K edit", ["edit"], "elapsed", (2.947, 1.278))
    report("16K sequence", MAIN[-6:], "elapsed", (13.633, 8.671))
    report("28K sequence", CHECKS[2:], "elapsed", (27.579, 12.446))
    for name in ["edit", "late", "late2", "early", "tail-a", "tail-b", "tail-after-switch", "head", "tail-after-head"]:
        a, b = left[name]["cached"], right[name]["cached"]
        print(f"{name} cached tokens: {a} -> {b}")
        if public:
            expected = 0 if name in ("early", "head") else 12288 if name in MAIN else 24576
            require((a, b) == (0, expected), f"Unexpected cache count for {name}")
    if public:
        require(not changed, "Paired output hashes differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Optional reference and candidate directories")
    args = parser.parse_args()
    if len(args.runs) not in (0, 2):
        parser.error("Supply two run directories or no arguments")
    verify(args.runs)
