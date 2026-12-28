"""One disposable board per episode. No host actions based on generated text."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Condition
from random import Random
from time import perf_counter as now
import json
from cooperate import digest, call, save

class Board:
    def __init__(self, scope, n, policy):
        self.scope, self.n, self.policy = scope, n, policy
        self.cv = [Condition() for _ in range(n)]
        self.box = [{} for _ in range(n)]
        self.sent = self.reads = self.volume = self.ignored = 0

    def post(self, scope, worker, job, event):
        if scope != self.scope:
            raise ValueError("scope")
        for i in (range(self.n) if self.policy == "broadcast" else [worker]):
            with self.cv[i]:
                if job in self.box[i]:
                    self.ignored += 1
                    continue
                self.box[i][job] = event
                self.sent += 1
                self.volume += len(event.encode())
                self.cv[i].notify()

    def read(self, worker, job):
        with self.cv[worker]:
            if not self.cv[worker].wait_for(lambda: job in self.box[worker], timeout=15):
                raise TimeoutError("no event")
            self.reads += 1
            return self.box[worker].pop(job)


def directory(seed, j):
    r = Random(seed*100 + j)
    keys = "MAPLE CEDAR PINE OAK ELM PALM ASH LIME".split()
    r.shuffle(keys)
    labels = "AMBER BLUE GREEN RED WHITE GOLD BLACK PINK".split()
    r.shuffle(labels)
    vals = r.sample(range(1000000, 9999999), 8)
    idx = r.randrange(8)
    q = '\n'.join(f"{k} = {l}" for k, l in zip(keys, labels))
    left = f"Copy only the color for {keys[idx]} in uppercase. No explanation.\n{q}\n{keys[idx]} ="
    pairs = list(zip(labels, vals))
    r.shuffle(pairs)
    right = "Use the incoming color to look up the number. Return only the seven digits.\n"
    right += '\n'.join(f"{k} = {v}" for k, v in pairs)
    return left, labels[idx], right, str(vals[idx])


def trial(n, seed, policy, send=call, delay=0.0):
    assert n in (2,4,8) and policy in ("barrier", "direct", "broadcast")
    tasks = [directory(seed, j) for j in range(8)]
    board = Board(seed, n, policy)
    sync = Barrier(n, timeout=20)
    def worker(i):
        rows = []
        sync.wait()
        for wave in range(8//n):
            own = wave*n + (i+seed)%n
            other = wave*n + (i+seed-1)%n
            for stage, job in enumerate([own, other]):
                left, color, right, code = tasks[job]
                waited = now()
                if stage == 0:
                    q = left
                    if i == 0 and delay:
                        import time
                        time.sleep(delay)
                else:
                    if policy == "barrier":
                        sync.wait()
                    event = board.read(i, job)
                    q = right + "\nUnread 1. " + event
                dispatch = now()
                text, row = send([dict(role="user", content=q)])
                v = now()
                ok = text == (color if not stage else code) and row["finish"] == "stop"
                if stage == 0:
                    payload = text if ok else "MISSING"
                    board.post(seed, (i+1)%n, job, f"Source {job:02}. Verified {int(ok)}. Color = {payload}")
                foreign = any(y in text for k, (_,_,_,y) in enumerate(tasks) if k != job)
                if foreign:
                    raise RuntimeError("foreign marker")
                rows.append(dict(row, job=job, stage=stage, agent=i, prompt_sha=digest(q),
                                 ok=ok, foreign=foreign, queue=dispatch-waited, verify=now()-v))
            if policy == "barrier":
                sync.wait()
        return rows
    start = now()
    with ThreadPoolExecutor(max_workers=n) as ex:
        rows = sum(ex.map(worker, range(n)), [])
    good = [{r["job"] for r in rows if r["stage"]==s and r["ok"]} for s in (0,1)]
    wall = now()-start
    assert board.reads == 8 and len(rows) == 16
    return dict(n=n, kind="route", policy=policy, seed=seed, quota=16, wall=wall,
                unique=len(good[0]&good[1]), reads=board.reads, sent=board.sent,
                bytes_sent=board.volume, delay=delay, rows=rows)


def run(arm,n,check):
    with open('scores.jsonl','x') as f:
        for seed in [4912,4913]:
            modes = ["barrier","direct","broadcast"]
            for mode in (modes if seed%2==0 else modes[::-1]):
                save(f,trial(n,seed,mode))
                check()
