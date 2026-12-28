"""Offline reconciliation of restored verification rows and sparse attention calls."""
from collections import Counter
from pathlib import Path
import argparse
import json
import re


def summarize(text):
    counts = Counter()
    widths = Counter()
    pending = None
    for line in text.splitlines():
        if line.startswith('restored decode '):
            m = re.fullmatch(r'restored decode active=(\d+) rows=(\d+) spec=(\d+) graph=(\d+) tree=(\d+)',line)
            if not m or pending:
                raise ValueError('incomplete restored step')
            n,width,spec,graph,tree = map(int,m.groups())
            if not (1 <= n <= 8 and n <= width <= 24) or graph or tree:
                raise ValueError('invalid step')
            counts['steps'] += 1
            counts['eight_active'] += int(n == 8)
            counts['rows'] += width
            widths[width] += 1
            if width>16:
                if n!=8 or not spec:
                    raise ValueError('unexpected wide step')
                pending=width
        elif line.startswith('union24 '):
            m = re.fullmatch(r'union24 rows=(\d+) united=(\d+) launches=(\d+) peak_bound=(\d+)',line)
            if not m or not pending:
                raise ValueError('unexpected proof')
            width,united,launches,peak=map(int,m.groups())
            if not (width==pending and 0<=united<=10 and 24<=peak<=512*width+24):
                raise ValueError('invalid union counters')
            if (united==10)!=(peak<=8224):
                raise ValueError('inconsistent page bound')
            if united==10:
                if launches!=10:
                    raise ValueError('wrong launch count')
            elif (launches-united) not in [(10-united)*g for g in range(2,9)]:
                raise ValueError('inconsistent fallback')
            counts['wide']+=1
            counts['united']+=united
            counts['split']+=10-united
            counts['wide_launches']+=launches
            counts['peak_bound']=max(counts['peak_bound'],peak)
            pending=None
    if pending or not widths:
        raise ValueError('missing completion')
    return dict(counts, widths=dict(widths))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    print(json.dumps(summarize(parser.parse_args().log.read_text())))
