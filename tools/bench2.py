"""Streaming client that keeps per-burst arrival times. Never execute returned code or tools.

Same request bodies as bench.py, so request hashes stay comparable. The legacy
decode rate is reproduced exactly. Extra fields let a reviewer separate tokens
that arrived inside the timed interval from tokens that did not.
"""
import argparse
import http.client
import json
import math
import random
import statistics
import time
from pathlib import Path

import bench

KINDS = {"content": "c", "reasoning_content": "r"}


def post(port, body, timeout=240, host="127.0.0.1", start_at=None):
    """Send one request. Return (record, bursts). Times are seconds after send."""
    data = json.dumps(body).encode()
    rec = dict(request_sha=bench.digest(data))
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        if start_at is not None:
            time.sleep(max(0.0, start_at - time.monotonic()))
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        headers = time.monotonic() - start
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(400)!r}")
        if not body.get("stream"):
            payload = json.load(response)
            return dict(rec, headers=headers, elapsed=time.monotonic() - start, payload=payload), []
        bursts, pending, events = [], b"", []
        while True:
            # read1 returns what has arrived. One timestamp per arrival burst.
            piece = response.read1(1 << 16)
            now = time.monotonic() - start
            if not piece:
                break
            pending += piece
            *lines, pending = pending.split(b"\n")
            for line in lines:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    events.append((now, json.loads(line[5:])))
        if pending.startswith(b"data:") and b"[DONE]" not in pending:
            events.append((now, json.loads(pending[5:])))
        return dict(rec, headers=headers, elapsed=now), events
    finally:
        conn.close()


def digest_events(rec, events, expected=None):
    """Fold stream events into one row. Pure function, used by the tests."""
    usage, finish, answer, reasoning, calls = {}, None, "", "", {}
    bursts = []  # [seconds, characters, kind]
    extra = None
    for at, event in events:
        if "error" in event:
            raise RuntimeError(event["error"])
        usage = event.get("usage") or usage
        extra = event.get("timings") or extra
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            finish = choice.get("finish_reason") or finish
            for key, kind in KINDS.items():
                text = delta.get(key)
                if text:
                    if bursts and bursts[-1][0] == at and bursts[-1][2] == kind:
                        bursts[-1][1] += len(text)
                    else:
                        bursts.append([at, len(text), kind])
                    if kind == "c":
                        answer += text
                    else:
                        reasoning += text
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call.get("index", 0), dict(name="", arguments=""))
                func = call.get("function") or {}
                slot["name"] += func.get("name") or ""
                slot["arguments"] += func.get("arguments") or ""
                size = len(func.get("name") or "") + len(func.get("arguments") or "")
                if size:
                    bursts.append([at, size, "t"])
    n = usage.get("completion_tokens")
    if not n or not finish:
        raise RuntimeError("Incomplete response")
    timed = [b for b in bursts if b[2] in "cr"]
    first = timed[0][0] if timed else None
    last = timed[-1][0] if timed else None
    row = dict(rec, prompt=usage.get("prompt_tokens"), n=n,
               cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               first_ms=1000 * first if first is not None else None,
               decode=(n - 1) / (last - first) if timed and last > first else None,
               reasoning=len(reasoning), finish=finish, sha=bench.digest(answer.encode()),
               answer=answer, bursts=[[round(a, 6), c, k] for a, c, k in bursts],
               check=answer.strip() == expected if isinstance(expected, str) else None)
    if calls:
        row["tool_calls"] = [calls[k] for k in sorted(calls)]
    if extra:
        row["timings"] = extra
    return row


def run(port, stage, name, body, expected, **kw):
    rec, events = post(port, body, **kw)
    rec.update(stage=stage, name=name, t=time.time())   # wall clock at the end, to align GPU telemetry
    if "payload" in rec:
        payload = rec.pop("payload")
        choice = payload["choices"][0]
        row = dict(rec, finish=choice["finish_reason"], n=(payload.get("usage") or {}).get("completion_tokens"))
        if stage == "tool":
            try:
                call, = choice["message"]["tool_calls"]
                func = call["function"]
                row["check"] = func["name"] == "read_file" and json.loads(func["arguments"]) == expected
            except (KeyError, ValueError, TypeError):
                row["check"] = False
        return row
    return digest_events(rec, events, expected)


# ---- Metrics. All take rows from one arm. Tokens are server-reported. ----

def interval(row):
    """(tokens inside the timed interval, seconds). Characters apportion the tokens.

    The legacy rate divides n-1 by last-first. The first burst can carry more than
    one token and a stop token arrives after the last text. Both were produced
    outside the interval. This estimate removes them: content tokens are n minus
    one stop token when the reply stopped by itself, and the share of characters
    that arrived after the first burst gives the share of tokens.
    """
    timed = [b for b in row.get("bursts", []) if b[2] in "cr"]
    if len(timed) < 2 or timed[-1][0] <= timed[0][0]:
        return None
    total = sum(b[1] for b in timed)
    first = sum(b[1] for b in timed if b[0] == timed[0][0])
    tokens = row["n"] - (1 if row["finish"] == "stop" else 0)
    return tokens * (total - first) / total, timed[-1][0] - timed[0][0]


def pooled_legacy(rows):
    part = [r for r in rows if r.get("decode")]
    seconds = sum((r["n"] - 1) / r["decode"] for r in part)
    return sum(r["n"] - 1 for r in part) / seconds if seconds else None


def pooled_strict(rows):
    spans = [x for x in map(interval, rows) if x]
    seconds = sum(s for _, s in spans)
    return sum(t for t, _ in spans) / seconds if seconds else None


def pooled_wall(rows):
    part = [r for r in rows if r.get("n") and r.get("elapsed")]
    seconds = sum(r["elapsed"] for r in part)
    return sum(r["n"] for r in part) / seconds if seconds else None


def percentile(values, q):
    """Nearest-rank percentile, q in (0, 100]."""
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[min(len(ordered), max(1, math.ceil(q * len(ordered) / 100))) - 1]


def bootstrap(rows, metric, repeats=2000, seed=20261221, level=95):
    """Percentile interval for a pooled metric, resampling whole replies."""
    rng = random.Random(seed)
    rows = list(rows)
    if len(rows) < 2:
        return None
    draws = []
    for _ in range(repeats):
        value = metric([rows[rng.randrange(len(rows))] for _ in rows])
        if value is not None:
            draws.append(value)
    tail = (100 - level) / 2
    return percentile(draws, tail), percentile(draws, 100 - tail)


def cadence(rows):
    """Estimated tokens per arrival burst and seconds between bursts, after the first."""
    tokens, gaps = [], []
    for row in rows:
        timed = [b for b in row.get("bursts", []) if b[2] in "cr"]
        total = sum(b[1] for b in timed)
        if len(timed) < 3 or not total:
            continue
        content = row["n"] - (1 if row["finish"] == "stop" else 0)
        for before, after in zip(timed, timed[1:]):
            gaps.append(after[0] - before[0])
            tokens.append(content * after[1] / total)
    if not gaps:
        return None
    return dict(bursts=len(gaps), tokens_per_burst=sum(tokens) / len(tokens),
                ms_per_burst=1000 * sum(gaps) / len(gaps),
                p50_ms=1000 * statistics.median(gaps), p95_ms=1000 * percentile(gaps, 95))


def summarize(rows, stages=("timed", "fresh"), threshold=300):
    part = [r for r in rows if r["stage"] in stages and r.get("decode")]
    if not part:
        return None
    each = [r["decode"] for r in part]
    strict = [t / s for t, s in filter(None, map(interval, part))]
    firsts = [r["first_ms"] for r in part]
    low, high = bootstrap(part, pooled_strict) or (None, None)
    return dict(replies=len(part), legacy=pooled_legacy(part), strict=pooled_strict(part),
                strict_low=low, strict_high=high, wall=pooled_wall(part),
                median_legacy=statistics.median(each),
                median_strict=statistics.median(strict) if strict else None,
                over=sum(x >= threshold for x in each),
                over_strict=sum(x >= threshold for x in strict),
                first_p50=statistics.median(firsts), first_p95=percentile(firsts, 95),
                elapsed_p50=statistics.median(r["elapsed"] for r in part),
                elapsed_p95=percentile([r["elapsed"] for r in part], 95),
                tokens=sum(r["n"] for r in part),
                truncated=sum(r["finish"] == "length" for r in part),
                cadence=cadence(part))


def paired(reference, candidate, stages=("timed", "fresh"), metric=pooled_strict,
           repeats=2000, seed=20261221):
    """Percent change of a pooled metric, resampling prompts shared by both arms."""
    def index(rows):
        return {(r["stage"], r["name"], r["request_sha"]): r for r in rows
                if r["stage"] in stages and r.get("decode")}
    a, b = index(reference), index(candidate)
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return None
    def change(sample):
        x, y = metric([a[k] for k in sample]), metric([b[k] for k in sample])
        return 100 * (y / x - 1) if x and y else None
    rng = random.Random(seed)
    draws = [d for d in (change([keys[rng.randrange(len(keys))] for _ in keys])
                         for _ in range(repeats)) if d is not None]
    return dict(prompts=len(keys), percent=change(keys),
                low=percentile(draws, 2.5), high=percentile(draws, 97.5))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", choices=["core", "full", "prefix"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--port", type=int, default=18500)
    cli.add_argument("--start-at", type=float, help="CLOCK_MONOTONIC second at which the first request is sent")
    args = cli.parse_args()
    rows = []
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out:
        for i, task in enumerate(bench.schedule(args.suite)):
            row = run(args.port, *task, start_at=args.start_at if i == 0 else None)
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            print(len(rows), *task[:2], row.get("first_ms"), row.get("decode"), flush=True)
    print(json.dumps(summarize(rows), indent=1))
