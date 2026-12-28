"""CPU replay for numeric cache131 page diagnostics. No model inputs needed."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path

PAGE=16
BYTES=1088
SLOTS=8704
LAYERS=10


def read(lines):
    h=hashlib.sha256()
    prior={}
    steps=[]
    count=0
    for raw in lines:
        if not raw.startswith(b'cache131 '):
            continue
        h.update(raw)
        layer,epoch,missing,hand,ns,n,*r=map(int,raw.split()[1:])
        if layer!=count%LAYERS or n not in range(1,9) or len(r)!=3*n+1+3*SLOTS or r[3*n]!=SLOTS:
            raise ValueError('page trace shape')
        if layer==0:
            batch=r[:3*n]
            new=False
            layers=[]
        if batch!=r[:3*n]:
            raise ValueError('mismatched batch')
        a=r[3*n+1:]
        if prior.get(layer)!=(epoch,a[::3]):
            new=True
        prior[layer]=epoch+1,a[1::3]
        need={p for p,b in zip(a[1::3],a[2::3]) if b&2}
        misses=need-set(a[::3])
        if len(misses)!=missing or any(p<0 or p>=65536 for p in need):
            raise ValueError('page miss accounting')
        layers.append((need,misses))
        if layer==LAYERS-1:
            steps.append((new,layers))
        count+=1
    if not steps or count%LAYERS:
        raise ValueError('incomplete trace')
    return steps,h.hexdigest()


def resident(steps,width,shared,reserve_mib):
    # One cache per layer in the reference. Deduplicate across layers only in the hypothetical store.
    spare=LAYERS*SLOTS*BYTES*PAGE-reserve_mib*2**20
    capacity=spare//(width*PAGE)//(1 if shared else LAYERS)
    if capacity<=0 or reserve_mib<0:
        raise ValueError('capacity')
    volume=[0,0]
    for new,layers in steps:
        if new:
            caches=[OrderedDict() for _ in range(1 if shared else LAYERS)]
        for j,(need,_) in enumerate(layers):
            cache=caches[0 if shared else j]
            if len(need)>capacity:
                raise ValueError('layer cannot fit')
            volume[int(not new)]+=sum(p not in cache for p in need)*width*PAGE
            for p in sorted(need):
                cache[p]=True
                cache.move_to_end(p)
            while len(cache)>capacity:
                cache.popitem(last=False)
    return dict(capacity=capacity,first=volume[0],later=volume[1],total=sum(volume))


def traffic(steps):
    # Perfect within-step sharing. Every layer sees its own needed pages before advancing.
    missed=unique=stageable=0
    for _,layers in steps:
        counts=Counter()
        for j,(_,misses) in enumerate(layers):
            counts.update(misses)
            if j:
                stageable+=min(128,len(misses))
        missed+=sum(counts.values())
        unique+=len(counts)
    return dict(steps=len(steps),segments=sum(new for new,_ in steps),
                misses=missed,distinct_per_step_sum=unique,int8_bytes=missed*PAGE*BYTES,
                whole_bytes=unique*PAGE*2048,
                # 2048 bytes split across ten layers with each slice rounded up to 16 bytes.
                slice_bytes=missed*PAGE*208,
                ideal_128_per_next_layer=stageable*PAGE*BYTES)


def schedule(steps,budget=128):
    """Optimistic equal-budget two-layer lookahead versus one-layer.

    Assume perfect foreknowledge, no worker quota, no partial pages, and a copy
    budget per interval. Spare capacity may move work only one interval earlier.
    Both schedules ultimately fetch every miss exactly once. No state survives
    across steps. The model is optimistic about addresses and overlap.
    """
    if budget<=0:
        raise ValueError('invalid budget')
    single=double=total=0
    for _,layers in steps:
        counts=[len(misses) for _,misses in layers]
        total+=sum(counts)
        single+=sum(min(budget,v) for v in counts[1:])
        for j in range(1,len(counts)):
            left=budget
            for k in range(j,min(j+2,len(counts))):
                take=min(left,counts[k])
                counts[k]-=take
                double+=take
                left-=take
    return dict(demand=total,single=single,double=double,extra=double-single)


def report(lines):
    steps,digest=read(lines)
    return dict(trace=digest,observed=traffic(steps),oracle=schedule(steps),
                lru_reference=resident(steps,BYTES,False,0),
                lru_shared={str(x):resident(steps,2048,True,x) for x in [0,128,256,448]})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    with parser.parse_args().path.open('rb') as stream:
        print(json.dumps(report(stream),indent=2))
