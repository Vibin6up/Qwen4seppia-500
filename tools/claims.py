"""Measure duplicate suppression, failure tracking and expiring tickets."""
from concurrent.futures import ThreadPoolExecutor
from random import Random
from time import perf_counter as clock, sleep
from threading import Barrier
from cooperate import puzzle, digest, call, save


class Registry:
    def __init__(self, scope, tasks, mode):
        self.scope, self.tasks, self.mode = scope, tasks, mode
        self.done, self.seen, self.tried = set(), set(), set()
        self.held = {}
        self.events = self.bad = self.bytes = 0

    def take(self, owner, order, tick, ttl=3):
        self.held = {k:v for k,v in self.held.items() if v[1] > tick}
        choices = [k for k in order if k not in self.done and k not in self.held]
        job = next((k for k in choices if k not in self.tried), choices[0])
        if self.mode=="lease":
            self.held[job] = (owner,tick+ttl)
        return job

    def post(self, scope, uid, owner, job, text, stop, tick):
        if scope!=self.scope or job not in range(len(self.tasks)) or uid in self.seen:
            return False
        if self.mode=="lease" and (job not in self.held or self.held[job][0]!=owner
                                    or self.held[job][1]<=tick):
            return False
        self.seen.add(uid)
        self.held.pop(job,None)
        exact = text == self.tasks[job][1] and stop=="stop"
        if self.mode!="once" or (exact and job not in self.done):
            self.events += 1
            self.bytes += len(f"{job:02}|{uid}|{int(exact)}".encode())
            self.tried.add(job)
        if exact:
            self.done.add(job)
        else:
            self.bad += 1
        return exact


def trial(n, kind, seed, mode, send=call, delay=.025):
    q=16
    pairs=list(range(q//2))
    Random(seed).shuffle(pairs)
    order=[2*k+i for k in pairs for i in range(2)]
    tasks=[puzzle(kind,seed,j) for j in range(q)]
    board=Registry(seed,tasks,mode)
    perms=[Random(47*seed+i).sample(order,q) for i in range(n)]
    from cooperate import solutions
    rows=[]
    start=clock()
    # Stale results cannot change the state of a new episode.
    assert not board.post(seed-1,-1,0,0,"0000000","stop",0) and not board.tried
    with ThreadPoolExecutor(max_workers=n) as pool:
        for turn in range(q//n):
            jobs=[board.take((i,turn),perms[(seed+i)%n],turn) for i in range(n)]
            sync=Barrier(n,timeout=15)
            def worker(i):
                j=jobs[i]
                sync.wait()
                if i==0 and turn==0:
                    sleep(delay)
                text,r=send([dict(role="user",content=tasks[j][0])])
                return text,dict(r,agent=i,job=j,turn=turn,prompt_sha=digest(tasks[j][0]))
            for text,r in pool.map(worker,range(n)):
                i,j=r['agent'],r['job']
                msg=(seed,turn*n+i,(i,turn),j,text,r["finish"],turn)
                before=clock()
                r["ok"]=board.post(*msg)
                assert not board.post(*msg)
                r["verify"]=clock()-before
                r["foreign"]=any(y in text for k,(_,y) in enumerate(tasks) if k!=j)
                if r["foreign"]:
                    raise RuntimeError('foreign marker')
                rows.append(r)
    return dict(n=n,kind=kind,policy=mode,seed=seed,quota=q,wall=clock()-start,
                unique=solutions(kind,board.done),duplicate_events=q,delayed=delay,
                events=board.events,bytes_sent=board.bytes,failed=board.bad,
                duplicates=q-len({r["job"] for r in rows}),rows=rows)


def run(arm,n,check):
    with open('scores.jsonl','x') as f:
        for kind in ("tree","clue"):
            for seed in (3912,3913):
                policies=["once","attempt","lease"]
                for mode in (policies if seed%2==0 else policies[::-1]):
                    save(f,trial(n,kind,seed,mode))
                    check()
