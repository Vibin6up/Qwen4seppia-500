"""Synthetic client-side scheduling tests. The server owns and validates all KV state."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from threading import Barrier
from time import perf_counter, sleep

from cooperate import call, digest
from swarm_history import document, private


@dataclass(frozen=True)
class Branch:
    # One immutable engine, template and tokenizer per process. Never persist this key.
    scope: str
    document: str
    agent: int
    record: int
    value: int

    def messages(self, corrected):
        question = (f"JUNIPER = {private(self.agent)}. Output only the RECORD {self.record} "
                    "and JUNIPER numbers in that order separated by a space.")
        expected = f"{self.value} {private(self.agent)}"
        messages = [dict(role="user", content=self.document),
                    dict(role="assistant", content="OK"), dict(role="user", content=question)]
        if corrected:
            question = (f"Correction. JUNIPER is now {private(self.agent)+17}. "
                        "Output only the same RECORD and new JUNIPER numbers separated by a space.")
            messages += [dict(role="assistant", content=expected), dict(role="user", content=question)]
            expected = f"{self.value} {private(self.agent)+17}"
        return messages, expected


def primes(batch):
    # Batch only. No waiting for future arrivals. Exact first turn with a known OK boundary.
    groups = defaultdict(list)
    for b in batch:
        if b.scope:
            groups[b.scope, b.document].append(b)
    return [members[0].messages(False)[0][:1] for members in groups.values() if len(members) > 1]


class Pressure:
    def __init__(self, capacity):
        self.capacity = capacity
        self.protect = False

    def admit(self, parked, returning):
        if parked >= self.capacity:
            self.protect = True
        elif parked <= self.capacity // 2:
            self.protect = False
        return returning or not self.protect


def jobs(seed, n, shared):
    result = []
    for i in range(n):
        page, codes = document(seed, None if shared else i)
        if not shared:
            # Short pressure test. Preserve all eight records, shorten only filler.
            lines = page.splitlines(True)
            page = ''.join(line for j,line in enumerate(lines)
                           if not line.startswith('Log ') or j % 4 == 0)
        task = (i+seed) % n
        result.append(Branch('fixture' if shared else f'private-{i}', page, i, task, codes[task]))
    return result


def wave(batch, corrected, cache, send):
    sync = Barrier(len(batch), timeout=15)
    def job(b):
        msgs, want = b.messages(corrected)
        sync.wait()
        text, row = send(msgs, cache, 32)
        foreign = any(str(private(s.agent)+d) in text for s in batch
                      if s.agent != b.agent for d in (0,17))
        return dict(row, agent=b.agent, prompt_sha=digest(json.dumps(msgs)),
                    foreign=foreign, ok=text == want and row['finish']=='stop')
    with ThreadPoolExecutor(len(batch)) as pool:
        return list(pool.map(job,batch))


def trial(mode, seed, check, log, send=call):
    shared = mode in ('normal','auto')
    hot = jobs(seed,8,shared)
    pressure = Pressure(len(hot))
    def record(phase, start, rows, reuse=False):
        wall = perf_counter()-start
        passed = all(r['ok'] and not r['foreign'] and
                     ((31000 <= r['prompt'] <= 32768) if shared else
                      (6000 <= r['prompt'] <= 10000)) for r in rows)
        if reuse:
            passed &= all((r['cached'] or 0) >= 31000 for r in rows)
        ttft = [r['first']-start for r in rows]
        print(json.dumps(dict(mode=mode,seed=seed,phase=phase,wall=wall,rows=rows,
                              last_first=max(ttft),passed=passed)),file=log,flush=True)
        print(mode,seed,phase,round(wall,3),sum(r['ok'] for r in rows),
              [r['cached'] for r in rows],passed,flush=True)
        check()
        if not passed:
            raise RuntimeError('exact response, isolation, size or prefix check failed')
    start = perf_counter()
    if mode == 'auto':
        requests = primes(hot)
        if len(requests) != 1:
            raise ValueError('unexpected shared fixture')
        for msgs in requests:
            text,row = send(msgs,True,8)
            print(json.dumps(dict(mode=mode,seed=seed,phase='prime',rows=[row])),file=log,flush=True)
            if text != 'OK' or row['finish'] != 'stop' or (row['cached'] or 0) > 1500:
                raise RuntimeError('unexpected prime or stale snapshot')
    record('lookup', start, wave(hot,False,True,send),mode=='auto')
    if not shared:
        transient = jobs(seed+100,4,False)
        admit = mode=='always' or pressure.admit(len(hot), False)
        record('transient',perf_counter(),wave(transient,False,admit,send))
    record('correction',perf_counter(),wave(hot,True,pressure.admit(len(hot),True),send))


def run(arm,n,check):
    if n!=8 or arm not in ('auto8','park8'):
        raise ValueError(arm)
    text,row=call([dict(role='user',content='Reply with exactly OK and nothing else.')])
    if text!='OK' or row['finish']!='stop':
        raise RuntimeError('warmup')
    check()
    cases = ([('normal',6913),('auto',6912),('auto',6914),('normal',6915)] if arm=='auto8'
             else [('always',7712),('pressure',7720),('pressure',7728),('always',7736)])
    with open('sessions.jsonl','x') as log:
        for i,(mode,seed) in enumerate(cases):
            if i:
                sleep(22)
            trial(mode,seed,check,log)
