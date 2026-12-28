"""Causal CPU screen for possible next-layer staging. No changes to generation."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from sm86_pages import LAYERS, PAGE, SLOTS, BYTES


def propose(history, resident, budget):
    # No slot contents or selections from the destination layer enter ranking.
    prev=history[-1]-resident
    last3=Counter(p for past in history[-3:] for p in past)
    votes=Counter(p for past in history for p in past)
    def order(score,minimum=0):
        return set(sorted((p for p in prev if score[p]>=minimum),
                          key=lambda p:(-score[p],(p*2654435761)&0xffffffff))[:budget])
    return {'previous':order(Counter()),'votes':order(votes),
            'last3':order(last3),'all3':order(last3,3)}


def report(lines,budget=128):
    if not 1<=budget<=128:
        raise ValueError('bad budget')
    totals=defaultdict(Counter)
    digest=hashlib.sha256()
    count=0
    for line in lines:
        if not line.startswith(b'cache131 '):
            continue
        digest.update(line)
        layer,_,m,_,_,n,*raw=map(int,line.split()[1:])
        if (layer!=count%LAYERS or not 1<=n<=8 or len(raw)!=3*n+1+3*SLOTS
                or raw[3*n]!=SLOTS):
            raise ValueError('trace dimensions')
        if not layer:
            history=[]
            group=raw[:3*n]
        if raw[:3*n]!=group:
            raise ValueError('inconsistent slot table')
        a=raw[3*n+1:]
        resident=set(a[::3])
        predictions=propose(history,resident,budget) if layer else {}
        selected={p for p,f in zip(a[1::3],a[2::3]) if f&2}
        missing=selected-resident
        if len(missing)!=m or any(p<0 or p>=65536 for p in selected):
            raise ValueError('miss mismatch')
        for name,chosen in predictions.items():
            hit=len(chosen&missing)
            totals[name].update(calls=1,demand=m,staged=len(chosen),hits=hit,
                                unused_bytes=(len(chosen)-hit)*PAGE*BYTES,
                                remaining=m-hit)
        history.append(selected)
        count+=1
    if not count or count%LAYERS:
        raise ValueError('incomplete trace')
    return dict(sha=digest.hexdigest(),calls=count,budget=budget,counts=dict(totals))


if __name__=='__main__':
    with Path(sys.argv[1]).open('rb') as f:
        print(json.dumps(report(f),indent=2))
