"""Local synthetic long-context replay. No execution of generated text."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import statistics
import threading
import time
import urllib.request as http

from four_clients import example
from lane134 import PROFILES, ROOT
from swarm_bench import judge, task, local, MODEL, url

SHORT = ("tool", "shortedit", "code")
LONG = ("cold", "cached", "correct", "edit", "repeat")
WARM = LONG[1:]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture(profile, kind, worker):
    if kind in SHORT:
        idx = worker + {"tool": 208, "shortedit": 0, "code": 400}[kind]
        prompt, _, key = task("edit" if kind == "shortedit" else kind, idx)
        return [dict(role="user", content=prompt)], key, 512 if kind == "shortedit" else 256, idx
    name = {"cold": "read", "cached": "read", "repeat": "edit"}.get(kind, kind)
    messages, answer = example(worker, name, profile, direct_edit=PROFILES[profile].direct)
    return messages, answer, 192, None


def markers(text):
    return set(re.findall(r"\b\d{7}\b", text))


def payload(item, worker):
    messages, _, limit, idx = item
    data = dict(messages=messages, model=MODEL, max_tokens=limit, temperature=0, stream=True,
                stream_options={"include_usage": True}, reasoning_effort="off")
    if idx is None:
        data["seed"] = 8110 + worker
    return data


def read_stream(response):
    words = []
    first = last = finish = usage = None
    timing = {}
    for line in response:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            break
        event = json.loads(line[5:])
        if event.get("error"):
            raise RuntimeError("Engine returned a streaming error")
        usage = event.get("usage") or usage
        timing = event.get("timings") or timing
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content") or ""
            if text:
                last = time.monotonic()
                first = first or last
                words.append(text)
            finish = choice.get("finish_reason") or finish
    else:
        raise RuntimeError("Incomplete stream")
    if not first or not finish or not usage:
        raise RuntimeError("Missing content, finish reason or usage")
    reused = usage.get("prompt_tokens_details", {}).get("cached_tokens", timing.get("cache_n"))
    return "".join(words), finish, first, last, usage, reused


def check(kind, item, text, finish, foreign_codes):
    _, target, _, idx = item
    if idx is None:
        foreign = bool(markers(text) & foreign_codes)
        good = text == target
    else:
        foreign = any(x != target for x in re.findall(r"run_[0-9a-f]{9}", text))
        good = judge("edit" if kind == "shortedit" else kind, idx, text)
    return good and finish == "stop", foreign


def request(kind, worker, item, foreign_codes, barrier):
    req = http.Request(url + "chat/completions", json.dumps(payload(item, worker)).encode(),
                       {"Content-Type": "application/json"})
    barrier.wait(timeout=25)
    start = time.monotonic()
    with local.open(req, timeout=3300 if kind == "cold" else 510) as response:
        text, finish, first, last, usage, reused = read_stream(response)
    end = time.monotonic()
    good, foreign = check(kind, item, text, finish, foreign_codes)
    return dict(i=worker, start=start, first=first, last=last, end=end,
                prompt=usage["prompt_tokens"], nt=usage["completion_tokens"], cached=reused,
                ok=good, foreign=foreign, finish=finish, prompt_sha=sha(json.dumps(item[0])),
                expected_sha=sha(item[1]), answer_sha=sha(text))


def check_stats(profile, *, before_warmup=False):
    with local.open(url + "stats", timeout=20) as r:
        info = json.load(r)
    validate_stats(profile, info, before_warmup=before_warmup)


def validate_stats(profile, info, *, before_warmup=False):
    kv = info["kv"]
    # Seppia live.cpp populates resident statistics on its first VRAM refresh.
    if not before_warmup and (not kv["resident_active"] or kv["resident_pages"] != 8704):
        raise RuntimeError("Resident cache layout differs from reference")
    for note in info["perf_gates"]["fallback_notes"]:
        if note["tag"] == "kv_resident_overflow":
            raise RuntimeError("KV resident pages dropped")
    if (kv["max_tokens"] != profile.pool or kv["format"] != "int8"
            or info["drafter"]["kind"] != "hybrid"
            or info["batch"]["max"] != profile.slots or info["has_vision"] or info["spill"]["active"] or info["spill"]["off_gpu_expert_bytes"]):
        raise RuntimeError("Wrong context, KV, model features or expert placement")


def validate(p, kind, rows):
    for r in rows:
        if r["foreign"] or not 0 < r["nt"] <= {"shortedit": 514, "tool": 258, "code": 258}.get(kind, 194):
            raise RuntimeError("Unexpected marker or generation length")
        if kind in LONG and (not r["ok"] or not p.budget-1024 <= r["prompt"] <= p.budget-192):
            raise RuntimeError("Failed exact long check or prompt bounds")
        if kind in WARM and not (type(r["cached"]) is int and 0 < r["prompt"]-r["cached"] <= 256):
            raise RuntimeError("Prefix restoration missed")
    if kind in WARM and len(rows) > 1 and max(r["first"] for r in rows) >= min(r["last"] for r in rows):
        raise RuntimeError("Missing common streaming interval")


def summarize(groups):
    warm = [g for g in groups if g["task"] in WARM]
    turns = [r for g in warm for r in g["rows"]]
    seconds = sum(g["seconds"] for g in warm)
    rates = []
    for worker in sorted({r["i"] for r in turns}):
        rows = [r for r in turns if r["i"] == worker]
        rates.append(sum(x["nt"] for x in rows) / sum(x["end"]-x["start"] for x in rows))
    cold = next(g for g in groups if g["task"] == "cold")
    return dict(warm_tps=round(sum(x["nt"] for x in turns)/seconds, 2),
                warm_s=round(seconds, 9), warm_tokens=sum(x["nt"] for x in turns),
                cold_s=round(cold["seconds"], 6),
                cold_p50_first_s=round(statistics.median(r["first"]-r["start"] for r in cold["rows"]), 6),
                task_tps={g["task"]: round(sum(r["nt"] for r in g["rows"])/g["seconds"], 2)
                          for g in warm},
                checks={g["task"]: [sum(r["ok"] for r in g["rows"]), len(g["rows"])]
                        for g in groups},
                mean_worker_tps=round(statistics.mean(rates), 2),
                per_worker_tps=[round(x, 2) for x in rates],
                p50_first_ms=round(statistics.median(1000*(x["first"]-x["start"]) for x in turns), 2),
                passed=sum(r["ok"] for g in groups for r in g["rows"]),
                total=sum(len(g["rows"]) for g in groups))


def run(profile, log, pause):
    p = PROFILES[profile]
    items = {(k,i): fixture(profile,k,i) for k in SHORT+LONG for i in range(p.workers)}
    own = [markers(items["cold", i][1] + " " + items["correct", i][1]) for i in range(p.workers)]
    codes = set.union(*own)
    if len(codes) != 4*p.workers:
        raise RuntimeError("Ambiguous worker markers")
    groups = []
    check_stats(p, before_warmup=True)
    for index, kind in enumerate(("tool",)+SHORT+LONG):
        if index:
            pause()
        count = p.workers if index else 1
        barrier = threading.Barrier(count)
        start = time.monotonic()
        with ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(request, kind, i, items[kind,i], codes-own[i], barrier)
                    for i in range(count)]
            rows = [job.result() for job in jobs]
        seconds = time.monotonic()-start
        group = dict(task=kind if index else "warmup", seconds=seconds, rows=rows)
        print(json.dumps(group), file=log, flush=True)
        print(group["task"], f"{seconds:.3f}s", sum(r["ok"] for r in rows), "/", count, flush=True)
        check_stats(p)
        validate(p, kind, rows)
        if index:
            groups.append(group)
    result = summarize(groups)
    print(json.dumps(result), file=log, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=PROFILES)
    ap.add_argument("--pause", type=float, default=3, help="Minimum seconds between groups")
    ap.add_argument("--manual", action="store_true", help="Confirm cooldown before each group")
    args = ap.parse_args()
    if not 3 <= args.pause <= 600:
        ap.error("Use 3 to 600 seconds")
    def pause():
        time.sleep(args.pause)
        if args.manual:
            input("Confirm cooldown, then press Enter. ")
    out = ROOT / "runs" / f"{args.profile}-{time.time_ns()}.jsonl"
    out.parent.mkdir(exist_ok=True)
    print("Metrics and fingerprints", out, flush=True)
    with out.open("x") as log:
        result = run(args.profile, log, pause)
    print(json.dumps(result, indent=2))
    if result["passed"] != result["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
