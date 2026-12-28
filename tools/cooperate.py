"""Synthetic, read-only cooperative inference. Never runs generated code."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from random import Random
from time import perf_counter as now
import json
import threading
import urllib.request


def digest(x):
    return sha256(x.encode()).hexdigest()


def puzzle(kind, seed, job):
    # Immutable, separate pages. The owner's verifier is never sent as a tool.
    assert kind in ("tree", "clue") and 0 <= job < 32
    r = Random(1000 * seed + job)
    nums = r.sample(range(1000000, 9999999), 8)
    keys = [''.join(v) for v in product('LR', repeat=3)]
    pick = r.randrange(8)
    if kind == "tree":
        text = "Start at the root. Follow the path " + keys[pick] + ". L is left, R is right. Leaves from left to right:\n"
        text += " ".join(map(str, nums))
    else:
        # Only one half of each pairing is visible per request.
        side = ["left", "right"][job % 2]
        text = f"Sheet {job//2:02} {side} fragment. Find the value for key {keys[pick]} in this table:\n"
        text += " ".join(f"{k}={v}" for k, v in zip(keys, nums))
    return text + "\nReturn only the seven-digit value. No punctuation or explanation.", str(nums[pick])


def call(messages, cache=False, limit=32):
    import lane_bench as b
    obj = dict(messages=messages, model=b.MODEL, stream=True, stream_options={"include_usage": True},
               cache_prompt=cache, temperature=0, reasoning_effort="off", max_tokens=limit)
    req = urllib.request.Request(b.url + "chat/completions", json.dumps(obj).encode(),
                                 {"Content-Type": "application/json"})
    t = now()
    with b.local.open(req, timeout=330) as response:
        text, finish, first, last, use, reused = b.read_stream(response)
    return text, dict(t=t, first=first, last=last, end=now(), finish=finish, nt=use["completion_tokens"],
                      prompt=use["prompt_tokens"], cached=reused, sha=digest(text))


def solutions(kind, done):
    if kind == "tree":
        return len(done)
    return sum(i in done and i+1 in done for i in range(0, 32, 2))


def episode(n, kind, seed, quota, policy, send=call):
    assert quota % n == 0 and 0 < quota <= 32 and policy in ("solo", "stripe", "board")
    # Both kinds use identical assignments across policies before allocation.
    # A local random permutation has no within-worker duplicate. Two workers can collide.
    pairs = list(range(quota//2))
    Random(seed).shuffle(pairs)
    order = [2*p+i for p in pairs for i in range(2)]
    tasks = [puzzle(kind, seed, j) for j in range(quota)]
    assert len(set(y for _, y in tasks)) == quota
    perms = [Random(47*seed+i).sample(order, quota) for i in range(n)]
    done, rows = set(), []
    read_count = 0
    with ThreadPoolExecutor(max_workers=n) as ex:
        start = now()
        for turn in range(quota//n):
            barrier = threading.Barrier(n)
            jobs = []
            for i in range(n):
                lane = (i + seed) % n
                if policy == "stripe":
                    job = order[n*turn+lane]
                elif policy == "solo":
                    job = perms[lane][turn]
                else:
                    # No reservation in this condition. Same-wave collisions remain possible.
                    read_count += len(done)
                    job = next(j for j in perms[lane] if j not in done)
                jobs.append(job)

            def step(i):
                job = jobs[i]
                q, answer = tasks[job]
                barrier.wait(timeout=10)
                text, row = send([dict(role="user", content=q)])
                v = now()
                ok = text == answer and row["finish"] == "stop"
                foreign = any(y in text for k, (_, y) in enumerate(tasks) if k != job)
                return dict(row, agent=i, turn=turn, job=job, ok=ok, foreign=foreign,
                            verify=now()-v, prompt_sha=digest(q))
            batch = list(ex.map(step, range(n)))
            rows.extend(batch)
            done.update(r["job"] for r in batch if r["ok"])
            if any(r["foreign"] for r in batch):
                raise RuntimeError("foreign marker")
        wall = now() - start
    return dict(n=n, kind=kind, policy=policy, seed=seed, quota=quota, wall=wall,
                unique=solutions(kind, done), fragments=len(done), reads=read_count,
                duplicates=len(rows)-len({r["job"] for r in rows}), rows=rows)


def save(f, rec):
    print(json.dumps(rec), file=f, flush=True)
    print(rec["n"], rec["kind"], rec["policy"], rec["seed"], rec["quota"],
          sum(r["ok"] for r in rec["rows"]), rec["unique"], round(rec["wall"], 3), flush=True)


def run(n, check):
    with open("scores.jsonl", "x") as f:
        for quota in sorted({16, n*4}):
            for kind in ("tree", "clue"):
                for seed in (3912, 3913):
                    policies = ["solo", "stripe", "board"]
                    for policy in (policies if seed % 2 == 0 else policies[::-1]):
                        save(f, episode(n, kind, seed, quota, policy))
                        check()
