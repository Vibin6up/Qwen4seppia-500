"""Summarise HFROUNDS, HFTRACE and HFPATH lines from an engine log. Standard library only.

HF_ROUNDS=1, HF_ROUND_EVENTS=1 and HF_TRACE=1 make the engine print these lines (patches/13-trace.patch).
Rates here leave out the first token, which is sampled before the first round.
"""
import argparse
import collections
import json
import statistics
import sys

KINDS = ("tree", "wide", "linear", "single")
PHASES = ("us_pre", "us_width", "us_submit", "us_accept", "us_host", "us_advance")
GPU = ("gpu_gap", "gpu_draft", "gpu_wait", "gpu_verify", "gpu_accept")
ROUND_KEYS = ("kind", "pos", "ctr", "rows", "offered", "acc", "emit", "term", "next", "next_rank",
              "slen", "scnt", "has_tree") + PHASES
NODE_KEYS = ("node_tok", "node_par", "node_dep", "node_mass", "node_rank", "node_src")
TAGS = ("HFROUNDS", "HFTRACE", "HFPATH")


def valid_rounds(r):
    """True when every array has the length the header promises."""
    n = r["n"]
    trees = sum(r["has_tree"])
    probs = sum(a + 1 for a, t in zip(r["acc"], r["has_tree"]) if t) if r["temperature"] > 0 else 0
    return (all(len(r[k]) == n for k in ROUND_KEYS) and all(len(r[k]) == 7 * trees for k in NODE_KEYS)
            and all(len(r[k]) == n for k in GPU if k in r)
            and len(r["path"]) == trees and len(r["prob"]) == probs
            and (not n or r["temperature"] <= 0 or len(r["u"]) == max(r["ctr"]) - r["ctr"][0] + 8))


def read(path):
    """Return ({tag: [records]}, number of malformed tagged lines). Other lines are ignored."""
    out, bad = {tag: [] for tag in TAGS}, 0
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            tag, _, body = line.partition(" ")
            tag = tag.strip()
            if tag not in out:
                continue
            try:
                record = json.loads(body)
                ok = isinstance(record, dict)
                if ok and tag == "HFROUNDS":
                    ok = valid_rounds(record)
                elif ok and tag == "HFPATH":
                    ok = isinstance(record["reasons"], list)
                elif ok:
                    ok = isinstance(record["us"], dict)
            except (ValueError, KeyError, TypeError, IndexError):
                ok = False
            if ok:
                out[tag].append(record)
            else:
                bad += 1
    return out, bad


def draws(r, i):
    """The verifier's uniforms for depths 0 to 7 of round i. Empty for greedy requests."""
    start = r["ctr"][i] - r["ctr"][0]
    return [u / 2**24 for u in r["u"][start:start + 8]]


def nodes(r):
    """Yield (round index, [seven node dicts], accepted node numbers) for each recorded tree."""
    at = 0
    for i, present in enumerate(r["has_tree"]):
        if not present:
            continue
        rows = [{k[5:]: r[k][7 * at + j] for k in NODE_KEYS} for j in range(7)]
        yield i, rows, [int(c) for c in r["path"][at]]
        at += 1


def round_us(r, i):
    return sum(r[p][i] for p in PHASES)


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize(requests):
    """Pool HFROUNDS records into one summary."""
    kinds, rows, emitted, depth = (collections.Counter() for _ in range(4))
    moves, gpu = collections.defaultdict(list), collections.defaultdict(list)
    times, tokens = [], 0
    for r in requests:
        before = None
        for i in range(r["n"]):
            kind = KINDS[r["kind"][i]] if 0 <= r["kind"][i] < len(KINDS) else "other"
            kinds[kind] += 1
            rows[kind, r["rows"][i]] += 1
            emitted[r["emit"][i]] += 1
            depth[r["acc"][i]] += 1
            tokens += r["emit"][i]
            times.append(round_us(r, i))
            if kind == "tree":
                if before is not None:
                    moves[before, r["rows"][i]].append([r[p][i] for p in PHASES])
                for g in GPU:
                    if g in r and r[g][i] is not None and r[g][i] >= 0:
                        gpu[r["rows"][i], g].append(r[g][i])
            before = r["rows"][i] if kind == "tree" else None
    n = len(times)
    return dict(requests=len(requests), rounds=n, tokens=tokens,
                per_round=tokens / n if n else 0.0, kinds=dict(kinds), rows=dict(rows),
                emitted=dict(sorted(emitted.items())), accepted=dict(sorted(depth.items())),
                transitions={k: dict(count=len(v), **{p: statistics.fmean(c) for p, c in
                                                      zip(PHASES, zip(*v))})
                             for k, v in sorted(moves.items())},
                gpu={k: statistics.fmean(v) for k, v in sorted(gpu.items())},
                p50_us=percentile(times, .5) if n else 0, p95_us=percentile(times, .95) if n else 0,
                rate=tokens * 1e6 / sum(times) if sum(times) else 0.0,
                dropped=sum(r["dropped"] for r in requests), bad=sum(r["bad"] for r in requests))


def group(requests, by):
    out = collections.defaultdict(list)
    for r in requests:
        key = {"all": "all", "temp": f"temperature {r['temperature']:g}",
               "request": f"request {r['req']}"}[by]
        out[key].append(r)
    return dict(out)


def show(name, s):
    n = max(1, s["rounds"])
    share = lambda c: "  ".join(f"{k}:{v} ({100 * v / n:.1f}%)" for k, v in c.items())
    print(f"\n[{name}] requests {s['requests']}  rounds {s['rounds']}  tokens {s['tokens']}")
    if not s["rounds"]:
        return
    print(f"  tokens/round {s['per_round']:.3f}   round p50 {s['p50_us'] / 1000:.3f} ms  "
          f"p95 {s['p95_us'] / 1000:.3f} ms   implied {s['rate']:.2f} tok/s")
    print("  path      ", share(s["kinds"]))
    print("  path/rows ", share({f"{k}/{w}": v for (k, w), v in sorted(s["rows"].items())}))
    print("  emitted   ", share(s["emitted"]))
    print("  accepted  ", share(s["accepted"]))
    if s["transitions"]:
        print("  mean host us by tree rows, previous>current")
        print("   ", "rows".ljust(6), "count".rjust(7), *(p[3:].rjust(8) for p in PHASES))
        for (a, b), v in s["transitions"].items():
            print("   ", f"{a}>{b}".ljust(6), str(v["count"]).rjust(7),
                  *(f"{v[p]:8.1f}" for p in PHASES))
    if s["gpu"]:
        print("  mean gpu us by tree rows  ",
              "  ".join(f"{w}/{g[4:]}:{v:.1f}" for (w, g), v in s["gpu"].items()))
    if s["dropped"] or s["bad"]:
        print(f"  WARNING: {s['dropped']} rounds not recorded, {s['bad']} trees disagree with the host")


def show_traces(traces):
    def gaps(a, b):
        return [t["us"][b] - t["us"][a] for t in traces
                if t["us"].get(a) is not None and t["us"].get(b) is not None]
    print(f"\n[HFTRACE] requests {len(traces)}. Median ms between points")
    for a, b in (("recv", "parsed"), ("render_begin", "render_end"), ("recv", "queued"),
                 ("queued", "started"), ("started", "state_ready"), ("state_ready", "prefill_end"),
                 ("prefill_end", "first_token"), ("first_token", "first_round"),
                 ("first_token", "first_content"), ("last_token", "end_sync"), ("recv", "done")):
        values = gaps(a, b)
        if values:
            print(f"  {a + ' > ' + b:30} {statistics.median(values) / 1000:10.3f}  n={len(values)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--by", choices=["all", "temp", "request"], default="all",
                        help="Also split the round summary by temperature or by request")
    args = parser.parse_args(argv)
    for path in args.logs:
        data, bad = read(path)
        print(f"== {path}: " + "  ".join(f"{t} {len(data[t])}" for t in TAGS) + f"  malformed {bad}")
        if data["HFROUNDS"]:
            show("all", summarize(data["HFROUNDS"]))
            if args.by != "all":
                for name, requests in sorted(group(data["HFROUNDS"], args.by).items()):
                    show(name, summarize(requests))
        if data["HFTRACE"]:
            show_traces(data["HFTRACE"])
        if data["HFPATH"]:
            count = collections.Counter(x for r in data["HFPATH"] for x in r["reasons"])
            print(f"\n[HFPATH] {len(data['HFPATH'])} requests without tree or wide verification")
            for reason, n in count.most_common():
                print(f"  {reason:28} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
