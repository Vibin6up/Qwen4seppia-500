"""Inspect the optional TRACE161 stream. Device spans inside QSA overlap their parent."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

COLUMNS = ('host', 'qsa', 'gdn', 'experts', 'select', 'resolve', 'copy_wait_consume', 'attention')


def parse(lines):
    last = None
    records = []
    for line in lines:
        if line.startswith('dispatch161 '):
            active,rows,bucket,restored,spec = map(int,line.split()[1:])
            if not (0 < active <= rows and (rows <= bucket or (bucket == 0 and rows == active)) and restored in (0,1) and spec in (0,1)):
                raise ValueError('invalid dispatch')
            last = dict(active=active, rows=rows, bucket=bucket, restored=restored, spec=spec)
            records.append(last)
        if line.startswith('split161 '):
            a,r,used,*values=line.split()[1:]
            if last is None or (int(a),int(r))!=(last['active'],last['rows']) or int(used)<=0:
                raise ValueError('missing or mismatched dispatch')
            times=dict(zip(COLUMNS,map(float,values),strict=True))
            if not all(math.isfinite(x) and x>=0 for x in times.values()):
                raise ValueError('invalid event duration')
            last['sample']=times
            last=None
    if not records or not any('sample' in r for r in records):
        raise ValueError('no samples')
    return records


def aggregate(records):
    samples=[r['sample'] for r in records if 'sample' in r]
    out=dict(steps=len(records), samples=len(samples), rows=sum(r['rows'] for r in records),
             verify_buckets=sum(r["bucket"] for r in records), direct_steps=sum(r["bucket"]==0 for r in records), spec_steps=sum(r['spec'] for r in records),
             active=dict(Counter(r['active'] for r in records)))
    if samples:
        for label,fn in [('mean_ms',mean),('median_ms',median)]:
            out[label]={k:round(fn(s[k] for s in samples),5) for k in COLUMNS}
    return out


def report(lines):
    rows=parse(lines)
    return {label:aggregate([r for r in rows if r['restored']==value])
            for label,value in [('ordinary',0),('bounded',1)]}


def warm_only(lines):
    """Slice a complete, barrier-separated 65-response Lane134 run after its cold wave."""
    lines=list(lines)
    ends=[i for i,line in enumerate(lines) if line.startswith('chat id=') and ' prompt=' in line]
    if len(ends)!=65 or any(' finish=stop' not in lines[i] for i in ends):
        raise ValueError('need 65 normal completions')
    if any('dispatch161 ' in l for l in lines[ends[-1]+1:]):
        raise ValueError('unexpected later request')
    rows=parse(lines[ends[32]+1:ends[-1]+1])
    return dict(warm=aggregate(rows),full=aggregate([r for r in rows if r['active']==8]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine',type=Path)
    parser.add_argument('--warm',action='store_true')
    args=parser.parse_args()
    with args.engine.open() as f:
        print(json.dumps((warm_only if args.warm else report)(f),indent=2))
