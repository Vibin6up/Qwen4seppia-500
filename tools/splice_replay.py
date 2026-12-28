"""Check all session rows against independently rebuilt answers and handoff boundaries."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from splice_sessions import jobs


def digest(text):
    return sha256(text.encode()).hexdigest()


def review(records, arm):
    expected = {
        'auto8':[('normal',6913),('auto',6912),('auto',6914),('normal',6915)],
        'park8':[('always',7712),('pressure',7720),('pressure',7728),('always',7736)]
    }[arm]
    planned = [(m,s,phase) for m,s in expected for phase in
               (['prime','lookup','correction'] if m=='auto' else
                ['lookup','correction'] if m=='normal' else
                ['lookup','transient','correction'])]
    if [(r['mode'],r['seed'],r['phase']) for r in records]!=planned:
        raise ValueError("incomplete or unbalanced run")
    totals = defaultdict(lambda: dict(seconds=0,verified=0,correction_hits=0,lookup=[],resume=[]))
    for (mode,seed,phase),group in zip(planned,records):
        rows=group['rows']
        if phase=='prime':
            if (len(rows)!=1 or rows[0]['sha']!=digest('OK') or rows[0]['finish']!='stop'
                    or (rows[0]['cached'] or 0)>1500):
                raise ValueError("invalid first turn")
            continue
        n=4 if phase=='transient' else 8
        if phase=='transient':
            seed += 100
        shared=arm=='auto8'
        specs=jobs(seed,n,shared)
        if not group['passed'] or sorted(r['agent'] for r in rows)!=list(range(n)):
            raise ValueError("worker count or live validation failed")
        start= max(r['first'] for r in rows)-group['last_first']
        if not (0 < group['last_first'] <= group['wall'] and
                start <= min(r['t'] for r in rows)+1e-6 and
                max(r['end'] for r in rows)-start <= group['wall']+1e-6):
            raise ValueError("bad timing")
        for r in rows:
            i=r['agent']
            vals=Random(17*seed+(10 if shared else i)).sample(range(1000000,5999999),8)
            marker=7123451+7317*i+(17 if phase=='correction' else 0)
            answer=f'{vals[(seed+i)%n]} {marker}'
            prompt,_=specs[i].messages(phase=='correction')
            if (r['sha']!=digest(answer) or r['prompt_sha']!=digest(json.dumps(prompt))
                    or r['finish']!='stop' or r['foreign'] or not r['ok']):
                raise ValueError("answer or input changed")
            if phase=='lookup' and mode=='auto' and (r['cached'] or 0)<31000:
                raise ValueError("missed shared reference")
        t=totals[mode]
        t['seconds']+=group['wall']
        t['verified']+=len(rows)
        if phase=='correction':
            t['correction_hits']+=sum((r['cached'] or 0)>=0.95*r['prompt'] for r in rows)
            t['resume'].append(group['wall'])
        if phase=='lookup':
            t['lookup'].append(group['wall'])
    return dict(totals)


if __name__=='__main__':
    data=list(map(json.loads,Path(sys.argv[2]).read_text().splitlines()))
    print(json.dumps(review(data,sys.argv[1]),indent=2))
