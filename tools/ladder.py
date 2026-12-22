"""Concurrency ladder for one local OpenAI-compatible server. Never execute returned code or tools.

N clients send the 60 sampled chats that bench2.py times, split round-robin, each client one request at
a time. All clients start together. With --clients the same requests are sent whatever N is. The
aggregate rate is all completion tokens over the wall window from the first send to the last reply, and
the per-reply rates are bench2's. Laps repeat the set with other seeds for a longer
window. A full queue (HTTP 503) is retried after a second and counted.

--levels 1,2,4,8 runs several levels one after another against the same server, each into its own file
beside OUTPUT (name-c1.jsonl, name-c2.jsonl, ...), in the order given. Level k uses laps k, k+1, ... so no
level repeats another level's seeds; the prompts repeat, so later levels can meet cached prompts (each
row records its cached prompt tokens). Balance the order across runs: up on one card, down on the other.
"""
import argparse
import copy
import http.client
import json
import threading
import time
from pathlib import Path

import bench
import bench2

CHAT = ("timed", "fresh")


def tasks(laps=1, first=0):
    """The chat requests of the full suite, lap by lap. Later laps shift the seed, so no request repeats."""
    chats = [t for t in bench.schedule("full") if t[0] in CHAT]
    out = []
    for lap in range(first, first + laps):
        for stage, name, body, expected in chats:
            body = copy.deepcopy(body)
            if lap and "seed" in body:
                body["seed"] += 1000003 * lap
            out.append((stage, f"{lap}:{stage}:{name}", body, expected))
    return out


def share(items, clients):
    """Round-robin split. Client i takes items i, i + clients, ..."""
    return [items[i::clients] for i in range(clients)]


def summary(rows, clients):
    """Aggregate figures for one level. Pure function of the rows."""
    good = [r for r in rows if "error" not in r]
    out = dict(clients=clients, replies=len(good), errors=len(rows) - len(good),
               retries=sum(r.get("retries", 0) for r in rows))
    if not good:
        return out
    begin, end = min(r["start"] for r in good), max(r["end"] for r in good)
    tokens = sum(r["n"] for r in good)
    firsts = sorted(r["first_ms"] for r in good if r.get("first_ms") is not None)
    out.update(window_s=end - begin, tokens=tokens, aggregate=tokens / (end - begin) if end > begin else None,
               per_reply_strict=bench2.pooled_strict(good), per_reply_legacy=bench2.pooled_legacy(good),
               first_ms_p50=bench2.percentile(firsts, 50) if firsts else None,
               first_ms_p95=bench2.percentile(firsts, 95) if firsts else None,
               prompt_tokens=sum(r.get("prompt") or 0 for r in good),
               cached_tokens=sum(r.get("cached") or 0 for r in good))
    return out


def one(port, task, zero, retries, timeout, start_at=None):
    """Send one request, retrying while the queue is full. Times are seconds after the common start."""
    stage, name, body, expected = task
    # The wait for a queue place counts as this request's time, from the common start for a first request.
    tried, start = 0, max(time.monotonic(), start_at or 0)
    while True:
        try:
            row = bench2.run(port, stage, name, body, expected, timeout=timeout, start_at=start_at)
            break
        except RuntimeError as error:
            if "HTTP 503" in str(error) and tried < retries:
                tried, start_at = tried + 1, None
                time.sleep(1)
                continue
            row = dict(stage=stage, name=name, error=str(error)[:300])
            break
        except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
            # A broken stream or a malformed event is a failed reply, not a lost client.
            row = dict(stage=stage, name=name, error=f"{type(error).__name__}: {error}"[:300])
            break
    row.update(start=start - zero, end=time.monotonic() - zero, retries=tried)
    return row


def drive(port, clients, laps, out, start_at=None, retries=30, timeout=600, first=0):
    """Run one level and return its rows in completion order. `out` gets one JSON line per reply."""
    zero = start_at if start_at is not None else time.monotonic() + 0.2
    rows, lock = [], threading.Lock()

    def client(index, mine):
        for k, task in enumerate(mine):
            row = one(port, task, zero, retries, timeout, zero if k == 0 else None)
            row["client"] = index
            with lock:
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)

    threads = [threading.Thread(target=client, args=(i, part)) for i, part in enumerate(share(tasks(laps, first), clients))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lost = len(tasks(laps, first)) - len(rows)
    if lost:        # a client died on something unforeseen: say so in the rows, never report fewer silently
        for _ in range(lost):
            row = dict(stage="lost", name="", error="client stopped before sending or recording this request",
                       start=0.0, end=time.monotonic() - zero, retries=0, client=-1)
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)
    return rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("output", type=Path, help="New JSON lines file outside any Git tree")
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--clients", type=int, default=1)
    cli.add_argument("--levels", help="Comma-separated client counts to run in this order, in place of --clients")
    cli.add_argument("--laps", type=int, default=1, help="Send the 60 chats this many times, with other seeds")
    cli.add_argument("--start-at", type=float, help="CLOCK_MONOTONIC second at which every client sends first")
    cli.add_argument("--retries", type=int, default=30, help="Retries of one request while the queue is full")
    cli.add_argument("--timeout", type=float, default=600)
    args = cli.parse_args(argv)
    try:
        levels = [int(x) for x in args.levels.split(",")] if args.levels else [args.clients]
    except ValueError:
        cli.error("--levels takes whole numbers such as 1,2,4,8")
    if not all(1 <= n <= 64 for n in levels) or args.laps < 1 or len(set(levels)) != len(levels):
        cli.error("Use 1 to 64 clients, each level once, and at least one lap")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    errors = 0
    for k, clients in enumerate(levels):
        path = args.output.with_name(f"{args.output.stem}-c{clients}{args.output.suffix}") if args.levels else args.output
        with path.open("x") as out:
            rows = drive(args.port, clients, args.laps, out, args.start_at if k == 0 else None, args.retries,
                         args.timeout, first=k * args.laps)
        result = summary(rows, clients)
        print(json.dumps(result, indent=1), flush=True)
        errors += result["errors"]
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
