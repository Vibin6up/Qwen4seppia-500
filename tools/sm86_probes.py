"""Opt-in local diagnostics. Classify synthetic replies without executing them."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import urllib.request as http

import lane_bench as b
from sm86_evidence import example, grade

SEED = 162


def call(prompt,limit,barrier=None,reason='off',seed=None):
    data=dict(messages=[dict(role='user',content=prompt)],model=b.MODEL,temperature=0,
              reasoning_effort=reason,stream=True,stream_options=dict(include_usage=True),
              max_tokens=limit)
    if seed is not None:
        data['seed']=seed
    req=http.Request(b.url+'chat/completions',json.dumps(data).encode(),
                     {'Content-Type':'application/json'})
    if barrier:
        barrier.wait(timeout=15)
    start=time.monotonic()
    with b.local.open(req,timeout=400) as response:
        text,finish,first,last,usage,reused=b.read_stream(response)
    end=time.monotonic()
    return text,dict(first_ms=round(1000*(first-start),3),elapsed_ms=round(1000*(end-start),3),
                     start=start,end=end,nt=usage['completion_tokens'],prompt=usage['prompt_tokens'],
                     cached=reused,finish=finish,answer_sha=b.sha(text),prompt_sha=b.sha(prompt))


def diagnose(i,text):
    """Keep the original grade. Test how much of a failed response parses as a function."""
    clean=re.sub(r'^\s*\x60{3}(?:json|python|py)?\s*|\s*\x60{3}\s*$', '', text).strip()
    result=dict(parse=True,prefix_pass=False,after_lines=0)
    try:
        ast.parse(clean)
    except (ValueError,SyntaxError,RecursionError) as e:
        result.update(parse=False,line=getattr(e,'lineno',None))
    if len(clean)>8192:
        return result
    lines=clean.splitlines()
    for end in range(len(lines)-1,0,-1):
        if b.judge('code',i,'\n'.join(lines[:end])):
            result.update(prefix_pass=True,after_lines=len(lines)-end)
            break
    return result


def code(log,variant,order):
    barrier=threading.Barrier(8)
    keys=[b.task('code',400+i)[2] for i in range(8)]
    def worker(i):
        prompt,_,key=b.task('code',400+i)
        if variant=='format':
            prompt+='\nStart directly with def. End immediately after the function body. Include no prose outside the docstring and no Markdown.'
        text,row=call(prompt,256,barrier)
        foreign=any(k in text for k in keys if k!=key)
        ok=b.judge('code',400+i,text) and row['finish']=='stop' and not foreign
        return dict(row,worker=i,ok=ok,foreign=foreign,diagnosis=diagnose(400+i,text) if not ok else {})
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(worker,order))
    print(json.dumps(dict(variant=variant,order=order,rows=rows)),file=log,flush=True)
    if any(r['foreign'] for r in rows):
        raise RuntimeError('foreign code marker')
    print(variant,order,sum(r['ok'] for r in rows),flush=True)


def evidence(log,budget,workers=3,focus=False):
    references=[example(SEED,i,0)[1] for i in range(8)]
    for worker in range(workers):
        prompt,want=example(SEED,worker,budget,focus=focus)
        other=[token for r in references if r!=want for token in (r['path'],*r['evidence'])]
        text,row=call(prompt,256,seed=SEED+worker)
        scores=grade(text,want,row['finish'],other)
        print(json.dumps(dict(row,worker=worker,budget=budget,focus=focus,**scores)),file=log,flush=True)
        print(budget,worker,row['prompt'],row['cached'],scores,flush=True)
        if scores['foreign']:
            raise RuntimeError('foreign evidence marker')
        if budget and not budget-2048 <= row['prompt'] <= budget-192:
            raise RuntimeError('prompt length out of range')
        time.sleep(4)


def latency(log):
    # Counterbalance output cap and prefix reuse. Report actual lengths and cache hits.
    for trial in range(4):
        limits=(1,8,24,64)
        for limit in (limits if trial%2==0 else limits[::-1]):
            marker=hashlib.sha256(f'latency/{trial}/{limit}'.encode()).hexdigest()[:12]
            prompt=f'Session {marker}.\n'+('Archive entry is blue and has passed validation.\n'*30)
            prompt+='Copy the word green exactly 100 times with spaces only.'
            for repeat in range(2):
                text,row=call(prompt,limit)
                print(json.dumps(dict(row,trial=trial,limit=limit,repeat=repeat,
                                      follows=all(w=='green' for w in text.split()) and bool(text.strip()))),
                      file=log,flush=True)
                time.sleep(.25)


def run(stage,log):
    if stage=='format':
        for variant in ('original','format'):
            for order in (list(range(8)),list(reversed(range(8)))):
                code(log,variant,order)
                time.sleep(4)
    elif stage=='latency':
        latency(log)
    elif stage=='short':
        evidence(log,0)
        evidence(log,0,focus=True)
    elif stage in ('128','256'):
        evidence(log,int(stage)*1024)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('format','latency','short','128','256'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--run-isolated',action='store_true',required=True)
    a=parser.parse_args()
    with a.out.open('x') as log:
        run(a.stage,log)
