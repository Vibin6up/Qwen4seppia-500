"""Summarise HFROUNDS, HFTRACE, HFPATH and HFDIST lines from an engine log. Standard library only.

HF_ROUNDS=1, HF_ROUND_EVENTS=1 and HF_TRACE=1 make the engine print these lines (patches/13-trace.patch).
Rates here leave out the first token, which is sampled before the first round.
--ze-replay needs HF_ROUND_DIST=1. It repeats the race picks from the logged root distributions.
"""
import argparse
import collections
import json
import math
import statistics
import struct
import sys

KINDS = ("tree", "wide", "linear", "single")
PHASES = ("us_pre", "us_width", "us_submit", "us_accept", "us_host", "us_advance")
GPU = ("gpu_gap", "gpu_draft", "gpu_wait", "gpu_verify", "gpu_accept")
ROUND_KEYS = ("kind", "pos", "ctr", "rows", "offered", "acc", "emit", "term", "next", "next_rank",
              "slen", "scnt", "has_tree") + PHASES
NODE_KEYS = ("node_tok", "node_par", "node_dep", "node_mass", "node_rank", "node_src")
TAGS = ("HFROUNDS", "HFTRACE", "HFPATH", "HFDIST")


def valid_rounds(r):
    """True when every array has the length the header promises."""
    n = r["n"]
    trees = sum(r["has_tree"])
    probs = sum(a + 1 for a, t in zip(r["acc"], r["has_tree"]) if t) if r["temperature"] > 0 else 0
    return (all(len(r[k]) == n for k in ROUND_KEYS) and all(len(r[k]) == 7 * trees for k in NODE_KEYS)
            and all(len(r[k]) == n for k in GPU if k in r)
            and len(r["path"]) == trees and len(r["prob"]) == probs
            and (not n or r["temperature"] <= 0
                 or len(r["u"]) == (0 if r.get("sampler") == "race" else max(r["ctr"]) - r["ctr"][0] + 8)))


def valid_dist(d):
    # Patch 29 adds "at" (output position of token, 0 is the token after the prefill) and "path", and
    # logs greedy requests and the one-row path as well.
    n = len(d["node_tok"])
    return (d["sampler"] in ("cdf", "race") and d["temperature"] >= 0 and len(d["id"]) > 0
            and d.get("path", "tree") in ("tree", "plain") and isinstance(d.get("at", 0), int)
            and len(d["id"]) == len(d["logit"]) == len(d["prob"])
            and len(d["node_par"]) == len(d["node_dep"]) == n
            and len(d["cand"]) == len(d["q"]) == 16 * n and all(isinstance(d[k], int) for k in
                                                               ("req", "round", "seed", "ctr", "token")))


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
                elif ok and tag == "HFDIST":
                    ok = valid_dist(record)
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
    """The verifier's uniforms for depths 0 to 7 of round i. Empty for greedy requests and the race law."""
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


# The race law of src/kernels/head/ze.cuh. Every float operation there is correctly rounded, so rounding
# the double result of the same operation to a float gives the same bits.
M64 = 2**64 - 1


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ x >> 30) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ x >> 27) * 0x94D049BB133111EB) & M64
    return x ^ x >> 31


def two_atanh(s):
    w = f32(s * s)
    r = f32(1 / 9)
    for d in (7, 5, 3):
        r = f32(f32(r * w) + f32(1 / d))
    t = f32(s + s)
    return f32(t + f32(t * f32(w * r)))


def log_pos(x):
    ix = struct.unpack("<i", struct.pack("<f", x))[0]
    e = (ix - 0x3F3504F3) >> 23
    m = struct.unpack("<f", struct.pack("<i", ix - e * 2**23))[0]
    low = two_atanh(f32(f32(m - 1) / f32(m + 1)))
    return f32(f32(e * f32(0.693359375)) + f32(f32(e * f32(-2.12194440e-4)) + low))


def exponential(seed, position, token):
    """E[t,i] = -log U[t,i] for one request seed, output position and token id."""
    bits = mix(mix((seed ^ position * 0xD1B54A32D192ED03) & M64) ^ (0x5A455241 << 32 | token & 0xFFFFFFFF))
    z = min(64 - bits.bit_length(), 40)
    v = ((bits >> 40 - z) + (0.5 if z == 40 else 0)) * 2.0**(-24 - z)
    if z == 40:
        v = f32(v)
    return two_atanh(f32(v / f32(2 - v))) if v < 0.25 else -log_pos(f32(1 - v))


def race_scores(d, seed):
    """[(score, token)] of the supported root tokens, best first. Equal scores: smaller id first."""
    inv_t = f32(1 / f32(max(d["temperature"], 1e-6)))
    scored = [(f32(f32(z * inv_t) - log_pos(exponential(seed, d["ctr"], i))), i)
              for i, z, p in zip(d["id"], d["logit"], d["prob"]) if p > 0]
    return sorted(scored, key=lambda x: (-x[0], x[1]))


def ze_order(cand, q, seed, position, inv_qt=1.0):
    """Candidate tokens in the order of Phi. beta does not change the order within one list."""
    live = [(exponential(seed, position, c) / p**inv_qt, c) for c, p in zip(cand, q) if p > 0]
    return [c for _, c in sorted(live)]


def log_phi(cand, q, seed, position, beta, inv_qt):
    """log Phi per candidate, ze_rank() in ze.cuh in double precision."""
    t = [p**inv_qt if p > 0 else 0.0 for p in q]
    scale = sum(q) / sum(t) if inv_qt != 1 and sum(t) > 0 else 1.0
    a = [max(-beta * exponential(seed, position, c) / (x * scale), -1e30) if x > 0 else -1e30
         for c, x in zip(cand, t)]
    top = max(a)
    norm = top + math.log(sum(math.exp(max(x - top, -700)) for x in a if x > -1e30) or 1.0)
    return [x - norm if x > -1e30 else x for x in a]


def tree_check(d, r, built):
    """Repeat the ZE tree of one round from the logged lists. Returns (nodes checked, first difference).

    built: the seven logged nodes. The lists belong to the nodes of the raw tree when the width rule uses
    raw scores, so the check ends at the first ZE node whose list was not logged."""
    paths, lists = [], {}
    for i, (tok, par) in enumerate(zip(d["node_tok"], d["node_par"])):
        paths.append(paths[par] + (tok,) if i else ())
        lists[paths[i]] = (d["cand"][16 * i:16 * i + 16], d["q"][16 * i:16 * i + 16])
    inv_qt = 1 / r["ze_qtemp"]
    tree, score, open_, children = [()], [0.0], [], collections.Counter()
    for v in range(1, 8):
        path = tree[v - 1]
        if len(path) < 7:
            if path not in lists:
                return v - 1, None
            cand, q = lists[path]
            phi = log_phi(cand, q, d["seed"], d["ctr"] + len(path), r["ze_beta"], inv_qt)
            open_ += [(score[v - 1] + x, v - 1, c) for x, c in zip(phi, cand)]
        ranked = sorted((x for x in open_ if children[x[1]] < 4), key=lambda x: -x[0])
        best, node = ranked[0], built[v - 1]
        if (node["par"], node["tok"]) != best[1:]:
            mine = [x for x in ranked if x[1:] == (node["par"], node["tok"])]
            if not mine or best[0] - mine[0][0] > 1e-4 * max(1.0, abs(best[0])):
                return v, (node["par"], node["tok"], *best[1:])
            best = mine[0]
        open_.remove(best)
        children[best[1]] += 1
        tree.append(tree[best[1]] + (best[2],))
        score.append(best[0])
    return 7, None


REPLAY_SEEDS = 16


def ze_replay(dists, requests=()):
    """Repeat the race picks and ZE trees of the logged rounds, and compare root rankings.

    The ranking table uses the logged target and drafter distributions with REPLAY_SEEDS other seeds, so
    it also works for a log of the CDF law. It covers the first drafted position only. Greedy records
    have no draw to repeat and are left out."""
    dists = [d for d in dists if d["temperature"] > 0]
    out = dict(rounds=len(dists), race=0, wrong=[], near=0, hits={}, samples=0, nodes=0, trees=0, tree_wrong=[])
    hits = collections.Counter()
    ranked = {r["req"]: (r, {i: rows for i, rows, _ in nodes(r)}) for r in requests if r.get("ze_rank")}
    for d in dists:
        r, built = ranked.get(d["req"], (None, {}))
        if d["round"] in built and d["node_tok"]:
            n, wrong = tree_check(d, r, built[d["round"]])
            out["trees"] += 1
            out["nodes"] += n
            if wrong:
                out["tree_wrong"].append((d["req"], d["round"], n, wrong))
        if d["sampler"] == "race":
            out["race"] += 1
            scored = race_scores(d, d["seed"])
            if len(scored) > 1 and scored[0][0] - scored[1][0] <= 4 * 2**-23 * abs(scored[0][0]):
                out["near"] += 1
            if not scored or scored[0][1] != d["token"]:
                out["wrong"].append((d["req"], d["round"], d["token"], scored[0][1] if scored else None))
        if not d["node_tok"]:
            continue
        cand, q = d["cand"][:16], d["q"][:16]
        orders = {"ordinary": [c for _, c in sorted(zip([-p for p in q], cand))]}
        for k in range(REPLAY_SEEDS):
            seed = mix(d["seed"] + 1 + k)
            pick = race_scores(d, seed)[0][1]
            out["samples"] += 1
            orders["ZE, q as is"] = ze_order(cand, q, seed, d["ctr"])
            orders["ZE, q at request T"] = ze_order(cand, q, seed, d["ctr"], 1 / d["temperature"])
            hits["absent"] += pick not in orders["ordinary"]
            for name, order in orders.items():
                for n in (1, 2, 3):
                    hit, plain = pick in order[:n], pick in orders["ordinary"][:n]
                    hits[name, n] += hit
                    hits[name, n, "won"] += hit and not plain
                    hits[name, n, "lost"] += plain and not hit
    out["hits"] = {k: v / out["samples"] for k, v in hits.items()}
    return out


def show_replay(r):
    print(f"\n[ze-replay] {r['rounds']} rounds, {r['race']} with the race law: "
          f"{len(r['wrong'])} disagreements, {r['near']} near ties")
    for req, i, token, want in r["wrong"][:20]:
        print(f"  request {req} round {i}: logged {token}, replayed {want}")
    if r["trees"]:
        print(f"  ZE trees: {r['trees']} rebuilt, {r['nodes']} nodes compared, {len(r['tree_wrong'])} differ")
        for req, i, n, (par, tok, want_par, want) in r["tree_wrong"][:20]:
            print(f"  request {req} round {i} node {n}: logged {tok} under {par}, "
                  f"rebuilt {want} under {want_par}")
    if r["samples"]:
        print(f"  Root hit rate with n candidates, {REPLAY_SEEDS} fresh seeds per logged distribution")
        for name in ("ordinary", "ZE, q as is", "ZE, q at request T"):
            print(f"  {name:20}", "  ".join(f"n={n} {r['hits'][name, n]:.3f}" for n in (1, 2, 3)))
        absent = r["hits"]["absent"]
        print(f"  Absent from the list: {absent:.3f}. Listed but not among the first n of the ordinary order: "
              "share captured, and share of all picks lost")
        for name in ("ZE, q as is", "ZE, q at request T"):
            print(f"  {name:20}", "  ".join(
                f"n={n} {r['hits'][name, n, 'won'] / max(1e-9, 1 - absent - r['hits']['ordinary', n]):.3f}"
                f" -{r['hits'][name, n, 'lost']:.3f}" for n in (1, 2, 3)))


# Why a tree round stopped before the request ended. "not offered" and "childless" are both a listed token
# that this node did not offer. childless: the stop node has no verified child, another branch is deeper.
STOPS = ("absent from list", "not offered", "childless", "tree end")


def stop_reason(r, i, rows, path):
    """Index in STOPS for round i, or None for the last round of a request."""
    if r["term"][i]:
        return None
    if r["next_rank"][i] < 0:
        return 0
    seen = rows[:r["rows"][i] - 1]    # only these were verified
    if any(x["par"] == (path[-1] if path else 0) for x in seen):
        return 1
    return 2 if any(x["dep"] == r["acc"][i] + 1 for x in seen) else 3


def round_us(r, i):
    return sum(r[p][i] for p in PHASES)


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize(requests):
    """Pool HFROUNDS records into one summary."""
    kinds, rows, emitted, depth = (collections.Counter() for _ in range(4))
    moves, gpu = collections.defaultdict(list), collections.defaultdict(list)
    times, tokens, stops = [], 0, collections.defaultdict(collections.Counter)
    for r in requests:
        if r["temperature"] > 0:
            for i, tree, path in nodes(r):
                why = stop_reason(r, i, tree, path)
                if why is not None:
                    stops[r["rows"][i]][STOPS[why]] += 1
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
                stops={k: dict(v) for k, v in sorted(stops.items())},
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
    if s["stops"]:
        print("  why sampled tree rounds stop, by rows. A better order within the list can only win the last three")
        pooled = sum((collections.Counter(v) for v in s["stops"].values()), collections.Counter())
        for name, v in [*s["stops"].items(), ("all", pooled)]:
            total = sum(v.values())
            print(f"    {name!s:4}", "  ".join(f"{k} {100 * v.get(k, 0) / total:.1f}%" for k in STOPS),
                  f" n={total}")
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
    parser.add_argument("--ze-replay", action="store_true",
                        help="Recompute the race picks in HFDIST lines. Exit code 1 on a disagreement")
    args = parser.parse_args(argv)
    failed = False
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
        laws = collections.Counter(
            (r.get("sampler", "cdf"), r.get("ze_rank", 0), r.get("ze_beta"), r.get("ze_qtemp"),
             r.get("ze_scorer"), r.get("width", 0)) for r in data["HFROUNDS"] if r["temperature"] > 0)
        for (law, rank, beta, qtemp, scorer, width), n in laws.items():
            print(f"\n[law] {n} sampled requests: {law}, width {width or 'adaptive'}, ranking " +
                  (f"ZE beta {beta:g} drafter temperature {qtemp:g} width rule on {scorer} scores"
                   if rank else "ordinary"))
        if args.ze_replay:
            replay = ze_replay(data["HFDIST"], data["HFROUNDS"])
            show_replay(replay)
            lost = sum(r.get("dist_dropped", 0) for r in data["HFROUNDS"])
            if lost:
                print(f"  {lost} rounds were over the recording limit")
            failed |= bool(replay["wrong"] or replay["tree_wrong"]) or not replay["race"]
            if not replay["race"]:
                print("  No race-law rounds with a distribution in this log")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
