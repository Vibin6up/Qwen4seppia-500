"""Matched CPU-side HTTP client for the FE Seppia / TensorFold screen."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

import lane_bench as b
import sm86_wave as scale
from sm86_evidence import grade,example
from sm86_diagnose import CLARIFY

LEN={32768:2215,98304:6590}


def prepare(i,task,size):
    messages,want,_,_=b.fixture('eight',task,i)
    return scale.truncate(messages,LEN[size]),want


def chat(messages,cap,gate,*,engine="seppia"):
    # Both servers use non-thinking. Their wire spellings differ.
    effort={"seppia":"off","tensorfold":"none"}[engine]
    from urllib.request import Request
    opts=dict(model=b.MODEL,messages=messages,temperature=0,max_tokens=cap,
              stream=True,stream_options=dict(include_usage=True),reasoning_effort=effort)
    req=Request(b.url+'chat/completions',json.dumps(opts).encode(),
                {'Content-Type':'application/json'})
    gate.wait(timeout=45)
    start=time.monotonic()
    with b.local.open(req,timeout=360) as resp:
        text,finish,first,last,u,cached=b.read_stream(resp)
    return text,dict(start=start,end=time.monotonic(),first=first,last=last,prompt=u['prompt_tokens'],
                     nt=u['completion_tokens'],cached=cached,finish=finish,
                     prompt_sha=b.sha(json.dumps(messages)),answer_sha=b.sha(text))


def run(log,workers,size,send=chat):
    if size not in LEN or workers not in (1,4):
        raise ValueError('layout')
    refs=[example(185,i,0)[1] for i in range(8)]
    tasks=('evidence','cold','cached','correct','edit','repeat')
    fixtures={(i,k):prepare(i,k,size) for i in range(workers) for k in tasks[1:]}
    own=[b.markers(fixtures[i,'cold'][1]+fixtures[i,'correct'][1]) for i in range(workers)]
    for k in tasks:
        gate=threading.Barrier(workers)
        def worker(i):
            if k=='evidence':
                prompt,target=example(185,i,0)
                text,r=send([dict(role='user',content=prompt+CLARIFY)],256,gate)
                keys=[s for j,q in enumerate(refs) if j!=i for s in (q['path'],*q['evidence'])]
                return dict(r,i=i,**grade(text,target,r['finish'],keys))
            messages,want=fixtures[i,k]
            text,r=send(messages,192,gate)
            leak=bool(b.markers(text)&(set.union(*own)-own[i]))
            return dict(r,i=i,ok=text==want and r['finish']=='stop' and not leak,foreign=leak)
        start=time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            rows=list(pool.map(worker,range(workers)))
        group=dict(task=k,seconds=time.monotonic()-start,rows=rows)
        print(json.dumps(group),file=log,flush=True)
        print(k,sum(r['ok'] for r in rows),[r['prompt'] for r in rows],flush=True)
        if any(r['foreign'] or not 0<r['nt']<=(258 if k=='evidence' else 194) for r in rows):
            raise RuntimeError('worker marker or length stop')
        if k!='evidence' and any(not size-1400 <= r['prompt'] <= size-192 or not r['ok'] for r in rows):
            raise RuntimeError('context checks failed')
        time.sleep(4)
