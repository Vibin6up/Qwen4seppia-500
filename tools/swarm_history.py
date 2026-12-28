"""Matched assignments with shared or independent 32K histories."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import perf_counter as now
from random import Random
import json
from cooperate import call,digest
from sm86_prefix import shared, private


def document(seed, own):
    text = shared()[0]['content']
    # Every owner gets a different inventory under the independent condition.
    label = 'shared' if own is None else f'private {own}'
    r = Random(seed * 17 + (own if own is not None else 10))
    codes = r.sample(range(1000000, 5999999),8)
    text = f"File {seed} {label}. "+text
    for j,v in enumerate(codes):
        text = text.replace(f"Log 0-{50+j*291}: blue inventory check complete.",
                            f"Signed RECORD {j} = {v}.")
    if own is not None:
        text = text.replace('blue inventory', ('red' if own%2 else 'green')+' inventory')
    return text, codes


def measure(n, mode, seed, send=call):
    shared_doc = mode in ("shared", "cold")
    docs = [document(seed,None if shared_doc else i) for i in range(n)]
    assert len(set(y for x,ys in docs for y in ys))==(8 if shared_doc else 8*n)
    waves=[]
    start=now()
    if mode=="shared":
        text, row=send([dict(role="user",content=docs[0][0])], True, 8)
        if text!="OK" or row["finish"]!="stop":
            raise ValueError("prime")
        waves.append(dict(label="prime",rows=[row],wall=now()-start))
    for stage in ["lookup","correction"]:
        sync=Barrier(n, timeout=30)
        def step(i):
            page, keys=docs[i]
            task=(i+seed)%n
            prompt=f"JUNIPER = {private(i)}. Output only the RECORD {task} and JUNIPER numbers in that order separated by a space."
            msgs=[dict(role="user",content=page),dict(role="assistant",content="OK"),
                  dict(role="user",content=prompt)]
            target=f"{keys[task]} {private(i)}"
            if stage=="correction":
                msgs.extend([dict(role="assistant",content=target),
                             dict(role="user",content=f"Correction. JUNIPER is now {private(i)+17}. Output only the same RECORD and new JUNIPER numbers separated by a space.")])
                target=f"{keys[task]} {private(i)+17}"
            sync.wait()
            text,row=send(msgs,mode!="cold",32)
            foreign=any(str(private(j)+delta) in text for j in range(n) if i!=j for delta in (0,17))
            if not shared_doc:
                foreign |= any(str(v) in text for j,(_,vals) in enumerate(docs) if i!=j for v in vals)
            return dict(row,agent=i,job=task,foreign=foreign,prompt_sha=digest(json.dumps(msgs)),
                        ok=text==target and row['finish']=='stop')
        t=now()
        with ThreadPoolExecutor(n) as pool:
            rows=list(pool.map(step,range(n)))
        good=all(r["ok"] and not r["foreign"] and 31000<=r["prompt"]<=32768 for r in rows)
        if mode=='cold':
            good &= all(r['cached']==0 for r in rows)
        if stage=='lookup' and mode=='shared':
            good &= all((r['cached'] or 0)>=31000 for r in rows)
        waves.append(dict(label=stage,rows=rows,wall=now()-t))
        if not good:
            break
    return dict(n=n,seed=seed,mode=mode,waves=waves,passed=good,wall=now()-start)


def run(arm,n,check):
    with open('history.jsonl','x') as f:
        for mode in ("shared","independent","cold"):
            rec=measure(n,mode,6912)
            print(json.dumps(rec),file=f,flush=True)
            print(mode,rec["passed"],round(rec["wall"],3),flush=True)
            check()
            if not rec["passed"]:
                return
            if mode!="cold":
                # Cool on the monitored server, outside timed trials.
                import time
                time.sleep(25)
