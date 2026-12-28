"""Compare synchronized waves and per-client refill on fixed short synthetic queues."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import threading
import time

import lane_bench as b
from sm86_probes import call

KINDS=('tool','prose','shortedit','tool')


def item(mixed,worker,step):
    idx=14000+32*int(mixed)+4*worker+step
    kind=KINDS[(step+worker)%4] if mixed else 'tool'
    task='edit' if kind=='shortedit' else 'tool'
    prompt,_,key=b.task(task,idx)
    cap=512 if task=='edit' else 256
    if kind=='prose':
        goal=f'Run {key} passed its review. No changes were written.'
        prompt='Return exactly the following one-line status, without quotation marks.\n'+goal
        return kind,([dict(role='user',content=prompt)],goal,cap,None)
    return kind,([dict(role='user',content=prompt)],key,cap,idx)


def metrics(turns):
    if {(r['i'],r['step']) for r in turns}!={(i,j) for i in range(8) for j in range(4)} or len(turns)!=32:
        raise ValueError('wrong job set')
    elapsed=max(r['end'] for r in turns)-min(r['start'] for r in turns)
    busy=sum(r['end']-r['start'] for r in turns)
    if elapsed<=0 or busy<=0 or busy>8*elapsed:
        raise ValueError('invalid client times')
    p95=sorted(r['end']-r['start'] for r in turns)[math.ceil(.95*len(turns))-1]
    return dict(tokens=sum(r['nt'] for r in turns),wall_s=elapsed,
                aggregate=sum(r['nt'] for r in turns)/elapsed,
                useful=sum(r['nt'] for r in turns if r['ok'])/elapsed,
                client_idle_fraction=1-busy/(8*elapsed),p95_service_s=p95,
                slowest_edit_s=max((r['end']-r['start'] for r in turns if r['kind']=='shortedit'),default=None),
                passed=sum(r['ok'] for r in turns))


def send(kind,i,job,foreign,gate):
    if kind!='prose':
        return b.request(kind,i,job,foreign,gate)
    text,r=call(job[0][0]['content'],job[2],barrier=gate)
    wrong=any(key not in job[1] for key in re.findall(r"run_[0-9a-f]{9}",text))
    return dict(r,i=i,foreign=wrong,ok=text==job[1] and r['finish']=='stop' and not wrong)


def run(mixed,refill,log,request=send):
    gates=[threading.Barrier(8) for _ in range(4)]
    failed=threading.Event()
    def worker(i):
        results=[]
        for step in range(4):
            if failed.is_set():
                raise RuntimeError('stopped')
            kind,job=item(mixed,i,step)
            gate=threading.Barrier(1) if refill and step else gates[step]
            ready=time.monotonic()
            try:
                r=request(kind,i,job,set(),gate)
                if r['foreign'] or not 0<r['nt']<=job[2]+2:
                    raise RuntimeError('marker or length stop')
            except BaseException:
                failed.set()
                for g in gates:
                    g.abort()
                raise
            r.update(step=step,ready=ready,kind=kind)
            with output:
                print(json.dumps(r),file=log,flush=True)
            results.append(r)
        return results
    output=threading.Lock()
    with ThreadPoolExecutor(8) as pool:
        rows=[r for group in pool.map(worker,range(8)) for r in group]
    result=dict(mixed=mixed,refill=refill,**metrics(rows))
    print(json.dumps(result),file=log,flush=True)
    return result
