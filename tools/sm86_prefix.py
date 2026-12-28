"""Exact-prefix fixture. A separate workload from the independent Lane134 histories."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request

import lane_bench as b


def shared(edited=False):
    header='Document 178. Keep this reference for the follow-up. Reply with just OK.\n'
    rows=[header]
    for i in range(2194):
        if i==73:
            rows.append(f'SIGNED ORCHID = {5604298 if edited else 5604297}.\n')
        if i==1855:
            rows.append('SIGNED MAPLE = 6921547.\n')
        rows.append(f'Log 0-{i}: blue inventory check complete.\n')
    return [dict(role='user',content=''.join(rows))]


def private(i):
    if i not in range(8):
        raise ValueError('worker')
    return 7123451+i*7317


def case(i,kind):
    if kind not in ('branch','correct','mutation','swap'):
        raise ValueError('unknown turn')
    worker=1-i if kind=='swap' else i
    m=shared(kind=='mutation')
    m.append(dict(role='assistant',content='OK'))
    order='Output only the ORCHID, MAPLE and JUNIPER numbers in that order separated by spaces.'
    m.append(dict(role='user',content=f'Worker {worker}. JUNIPER = {private(worker)}. '+order))
    a=5604298 if kind=='mutation' else 5604297
    want=f'{a} 6921547 {private(worker)}'
    if kind=='correct':
        m.extend([dict(role='assistant',content=want),
                  dict(role='user',content=f'Correction. JUNIPER is now {private(worker)+17}. '+order)])
        want=f'{a} 6921547 {private(worker)+17}'
    return m,want


def request(msg,cache,limit,barrier=None):
    data=dict(model=b.MODEL,messages=msg,cache_prompt=cache,max_tokens=limit,
              temperature=0,reasoning_effort='off',stream=True,stream_options=dict(include_usage=True))
    req=Request(b.url+'chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    if barrier:barrier.wait(timeout=15)
    start=time.monotonic()
    with b.local.open(req,timeout=120) as res:
        answer,stop,first,_,counts,cached=b.read_stream(res)
    if not 31000 <= counts['prompt_tokens']<=32768 or counts['completion_tokens']>limit+2:
        raise RuntimeError('length mismatch')
    return answer,dict(prompt_sha=b.sha(json.dumps(msg)),answer_sha=b.sha(answer),
                       prompt=counts['prompt_tokens'],nt=counts['completion_tokens'],
                       finish=stop,cached=cached,first_ms=(first-start)*1000,
                       elapsed_ms=(time.monotonic()-start)*1000)


def run(log,mode,workers=2,send=request):
    if workers not in (2,8) or mode not in ('cold','normal','prime'):
        raise ValueError('unknown configuration')
    def emit(record):
        print(json.dumps(record),file=log,flush=True)
    start=time.monotonic()
    if mode=='prime':
        answer,info=send(shared(),True,8)
        emit(dict(task='prime',ok=answer=='OK',**info))
        if answer!='OK' or info['finish']!='stop':
            raise RuntimeError('prime must match the synthetic assistant message')
    for kind in ('branch','correct','swap','mutation'):
        if workers==8 and kind=='swap':continue
        gate=threading.Barrier(workers)
        def one(i):
            msg,want=case(i,kind)
            text,row=send(msg,mode!='cold',32,gate)
            wrong=any(str(private(j)+d) in text and str(private(j)+d) not in want
                      for j in range(workers) for d in (0,17))
            return dict(i=i,ok=text==want and row['finish']=='stop',foreign=wrong,**row)
        t=time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            rows=list(pool.map(one,range(workers)))
        end=time.monotonic()
        emit(dict(task=kind,mode=mode,seconds=end-t,total=end-start,rows=rows))
        if not all(r['ok'] and not r['foreign'] for r in rows):
            raise RuntimeError('failed exact reply or worker marker')
        if mode=='cold' and any(r['cached']!=0 for r in rows):
            raise RuntimeError('unexpected cold reuse')
        if mode=='prime' and kind=='branch' and any((r['cached'] or 0)<31000 for r in rows):
            raise RuntimeError('shared prefix miss')
        if kind=='mutation' and any((r['cached'] or 0)>1500 for r in rows):
            raise RuntimeError('reuse beyond first mutation needs investigation')
