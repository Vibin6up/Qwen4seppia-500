"""Read synthetic eight-worker measurements without loading a model."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from lane_bench import LONG, SHORT, PROFILES, validate, summarize


def stages(events):
    """Times relative to submission, in microseconds. Never sum across workers."""
    a, *rest = events
    if a[0] != 'admit' or not rest or rest[-1][0] != 'token':
        raise ValueError('incomplete timing')
    start = a[1]
    stages = ('enter', 'target', 'post', 'suffix', 'ring', 'done')
    edges = [0] + [start[x] for x in stages]
    values = dict(zip(('queue', 'before_restore', 'restore', 'post', 'suffix', 'admit'),
                      (b-a for a,b in zip(edges, edges[1:]))))
    clock, count = edges[-1], 0
    if len(rest) < 3 or len(rest) % 2 != 1:
        raise ValueError('expected paired part and finish')
    for i in range(0,len(rest)-1,2):
        (part, t), (finish, f) = rest[i:i+2]
        if (part != 'part' or finish != 'finish' or t['slot'] != start['slot']
                or bool(f['final']) != (i == len(rest)-3)
                or not clock <= t['begin'] <= t['end'] <= f['at']):
            raise ValueError('unordered trace')
        for label, delta in [('schedule', t['begin']-clock), ('forward', t['end']-t['begin']),
                             ('finish', f['at']-t['end'])]:
            values[label] = values.get(label,0) + delta
        clock = f['at']
        count += t['count']
    total = rest[-1][1]['us']
    values['to_token'] = total - clock
    if min(values.values()) < 0 or sum(values.values()) != total:
        raise ValueError('inconsistent first-token time')
    return dict(values, total=total, tail=count, prompt=start['start']+count)


def timeline(lines):
    events = {}
    for line in lines:
        match = re.search(r'lat (admit|part|finish|token) (id=\d+ .*)',line)
        if match:
            event = {k:int(v) for k,v in re.findall(r'(\w+)=(-?\d+)',match[2])}
            events.setdefault(event['id'],[]).append((match[1],event))
    return [stages(seq) for seq in events.values()]


def analyze(lines, trace=None, *, budget=131072):
    if budget not in (4096,32768,131072):
        raise ValueError("unrecognized prompt budget")
    groups = [json.loads(line) for line in lines]
    if [x.get('task') for x in groups] != ['warmup', *SHORT, *LONG, None]:
        raise ValueError('incomplete benchmark')
    groups = groups[1:-1]
    results = {}
    for group in groups:
        task, rows = group['task'], group['rows']
        if sorted(r['i'] for r in rows) != list(range(8)):
            raise ValueError('expected exactly eight independent responses')
        validate(replace(PROFILES['eight'],budget=budget),task,rows)
        firsts = [r['first']-r['start'] for r in rows]
        ends = [r['end']-r['start'] for r in rows]
        if not all(0 <= r['start'] <= r['first'] <= r['last'] <= r['end'] for r in rows):
            raise ValueError('invalid clocks')
        seconds = group['seconds']
        if not math.isfinite(seconds) or seconds < max(r['end'] for r in rows)-min(r['start'] for r in rows):
            raise ValueError('invalid group duration')
        overlap = min(r['last'] for r in rows)-max(r['first'] for r in rows)
        results[task] = dict(wall_ms=round(seconds*1000,2), first_ms=round(median(firsts)*1000,2),
                             last_client_ms=round(max(ends)*1000,2),
                             overlap_ms=round(max(0,overlap)*1000,2),
                             passed=sum(r['ok'] for r in rows))
    summary = summarize(groups)
    if trace is not None:
        stages_by_admit = timeline(trace)
        if len(stages_by_admit)!=32:
            raise ValueError('expected 32 restored requests')
        for i,group in enumerate(groups[-4:]):
            chunk = stages_by_admit[i*8:(i+1)*8]
            signature = Counter((r['prompt'],r['prompt']-r['cached']) for r in group['rows'])
            if signature != Counter((r['prompt'],r['tail']) for r in chunk):
                raise ValueError('unmatched server and client tokens')
            results[group['task']]['server_mean_ms'] = {
                k:round(mean(row[k] for row in chunk)/1000,3)
                for k in chunk[0] if k not in ('tail','prompt')}
    return dict(summary=summary,tasks=results)


def pairs(a,b):
    def keyed(rows):
        result = {}
        for line in rows:
            group = json.loads(line)
            if group.get('task') in (*SHORT, *LONG):
                for row in group['rows']:
                    key=(group['task'],row['i'])
                    if key in result:
                        raise ValueError('duplicate response')
                    result[key]=row
        return result
    left,right = keyed(a), keyed(b)
    if left.keys()!=right.keys() or len(left)!=64:
        raise ValueError('unpaired results')
    counts = Counter()
    for key,x in left.items():
        y = right[key]
        if any(x[k]!=y[k] for k in ('prompt_sha','expected_sha','prompt')):
            raise ValueError('different input')
        if x['answer_sha']!=y['answer_sha']:
            counts[key[0]]+=1
        if x['ok'] and not y['ok']:
            counts['new_failures']+=1
    return dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rates',type=Path)
    ap.add_argument('--engine',type=Path)
    ap.add_argument('--against',type=Path)
    ap.add_argument('--budget',type=int,choices=(4096,32768,131072),default=131072)
    args=ap.parse_args()
    data=args.rates.read_text().splitlines()
    result=analyze(data,args.engine.read_text().splitlines() if args.engine else None,budget=args.budget)
    if args.against:
        prior=args.against.read_text().splitlines()
        analyze(prior,budget=args.budget)
        result['changed']=pairs(prior,data)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
