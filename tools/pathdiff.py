"""Compare the logits of two engine logs written with HF_ROUND_DIST=1, position by position.

    python3 tools/pathdiff.py PLAIN_LOG TREE_LOG

Both runs must send the same requests in the same order. A position is an output index, 0 is the token
chosen from the prefill logits. The logits at position p follow from the prompt and the tokens before p,
so they are comparable while those tokens agree. The first position with different tokens is therefore
still compared, and nothing after it. A tree log has logits for the root row of each round only.
The order of the arguments does not matter to the numbers, and two tree logs work too. Standard library
only."""
import argparse
import json
import math

import roundlog

BUCKETS = (1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025)


def requests(path):
    """[(HFROUNDS record, {position: HFDIST record})] in request order, and the count of bad lines.

    A request without HFROUNDS "out" was not logged by a build with patch 29, or not logged at all."""
    data, bad = roundlog.read(path)
    dists = {}
    for d in data["HFDIST"]:
        if "at" in d:
            dists.setdefault(d["req"], {})[d["at"]] = d
    found = [(r, dists.get(r["req"], {})) for r in data["HFROUNDS"] if "out" in r]
    return sorted(found, key=lambda x: x[0]["req"]), bad


def logits(d):
    return dict(zip(d["id"], d["logit"]))


def margin(d):
    """Difference of the two largest logits."""
    top = sorted(d["logit"], reverse=True)[:2]
    return top[0] - top[1] if len(top) == 2 else math.inf


def compare(a, b):
    """Difference b - a over the ids present in both lists. None without a common id."""
    x, y = logits(a), logits(b)
    diff = [y[i] - x[i] for i in x if i in y]
    if not diff:
        return None
    mean = sum(diff) / len(diff)
    return dict(n=len(diff), max=max(map(abs, diff)), rms=math.sqrt(sum(v * v for v in diff) / len(diff)),
                mean=mean, spread=math.sqrt(sum((v - mean) ** 2 for v in diff) / len(diff)))


def align(left, right):
    """Compare two (HFROUNDS, dists) pairs of the same request."""
    (ra, da), (rb, db) = left, right
    ta, tb = [ra["first"], *ra["out"]], [rb["first"], *rb["out"]]
    shared = min(len(ta), len(tb))
    split = next((i for i in range(shared) if ta[i] != tb[i]), None)
    last = shared - 1 if split is None else split
    rows = []
    for at in sorted(set(da) & set(db)):
        if at <= last and (row := compare(da[at], db[at])) is not None:
            rows.append(dict(at=at, **row))
    out = dict(tokens=shared if split is None else split, split=split, rows=rows,
               length=(len(ta), len(tb)))
    if split is not None:
        out["picked"] = (ta[split], tb[split])
        # None: no list at this position, for example a token that was accepted inside a tree round.
        out["margins"] = tuple(margin(d[split]) if split in d else None for d in (da, db))
    return out


def growth(rows):
    """Rows of all requests grouped by position: (first, last, rows, max, rms, rms without the mean)."""
    out = []
    for i, low in enumerate(BUCKETS):
        high = BUCKETS[i + 1] - 1 if i + 1 < len(BUCKETS) else math.inf
        part = [r for r in rows if low <= r["at"] <= high]
        if part:
            out.append((low, max(r["at"] for r in part), len(part), max(r["max"] for r in part),
                        *(math.sqrt(sum(r[k] ** 2 for r in part) / len(part)) for k in ("rms", "spread"))))
    return out


def slope(rows):
    """Least-squares exponent of rms ~ position^k. None when the rows do not determine it."""
    points = [(math.log(r["at"]), math.log(r["rms"])) for r in rows if r["at"] > 0 and r["rms"] > 0]
    if len(points) < 2:
        return None
    mx, my = (sum(p[i] for p in points) / len(points) for i in (0, 1))
    sxx = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / sxx if sxx > 0 else None


def same_request(a, b):
    # At temperature 0 nothing is drawn, and a client that sends no seed gets a new one per run.
    keys = ("temperature", "top_k", "top_p", "min_p") if a["temperature"] == 0 == b["temperature"] else \
        ("seed", "temperature", "top_k", "top_p", "min_p")
    return all(a[k] == b[k] for k in keys)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plain")
    p.add_argument("tree")
    p.add_argument("--positions", action="store_true", help="Print every compared position")
    p.add_argument("--json", action="store_true", help="Print one JSON object per request instead of text")
    a = p.parse_args(argv)
    (left, bad_left), (right, bad_right) = requests(a.plain), requests(a.tree)
    if bad_left or bad_right:
        print(f"skipped malformed lines: {bad_left} and {bad_right}")
    if not left or not right:
        print("no request with an HFROUNDS \"out\" list in one of the logs: was HF_ROUND_DIST=1 set?")
        return 2
    if len(left) != len(right):
        print(f"the logs hold {len(left)} and {len(right)} requests: they cannot be aligned by order")
        return 2
    every, tokens, splits, equal = [], 0, 0, 0
    for i, (x, y) in enumerate(zip(left, right)):
        if not same_request(x[0], y[0]):
            print(f"request {i}: seed or sampling settings differ, the logs do not match")
            return 2
        r = align(x, y)
        every += r["rows"]
        tokens += r["tokens"]
        splits += r["split"] is not None
        equal += sum(row["max"] == 0 for row in r["rows"])
        if a.json:
            print(json.dumps(dict(request=i, **r)))
            continue
        peak = max((row["max"] for row in r["rows"]), default=0.0)
        text = f"request {i:3d}  equal tokens {r['tokens']:5d}  compared {len(r['rows']):5d}  max {peak:.5f}"
        if r["split"] is None:
            text += "  same tokens" if r["length"][0] == r["length"][1] else f"  lengths {r['length']}"
        else:
            margins = " / ".join("not logged" if m is None else f"{m:.5f}" for m in r["margins"])
            text += f"  parts at {r['split']}: {r['picked'][0]} / {r['picked'][1]}, top-two margin {margins}"
        print(text)
        if a.positions:
            for row in r["rows"]:
                print(f"    at {row['at']:5d}  ids {row['n']:3d}  max {row['max']:.6f}  rms {row['rms']:.6f}"
                      f"  mean {row['mean']:+.6f}  rms without mean {row['spread']:.6f}")
    if a.json:
        return 0
    print(f"\n{len(left)} requests, {splits} part, {tokens} equal tokens"
          + (f", {splits / (tokens + splits):.4%} part per token" if tokens + splits else ""))
    print(f"{len(every)} positions compared, {equal} with identical logits")
    if every:
        print("\npositions      rows        max        rms  rms without mean")
        for low, high, n, top, rms, spread in growth(every):
            print(f"{f'{low}-{high}':>11} {n:7d} {top:10.6f} {rms:10.6f} {spread:17.6f}")
        k = slope(every)
        print("rms ~ position^k: " + ("not determined" if k is None else f"k = {k:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
