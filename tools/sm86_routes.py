"""Summarize per-layer routing counts. No token IDs, weights or expert IDs."""
import json
from pathlib import Path
import sys


def report(lines):
    steps={}
    for line in lines:
        if not line.startswith('routes176 '):
            continue
        tag,layer,rows,workers,separate,unique=map(int,line.split()[1:])
        if not (1<=workers<=8 and workers<=rows<=16 and 8<=unique<=separate<=8*rows and separate>=8*workers):
            raise ValueError('invalid routing count')
        group=steps.setdefault(tag,[])
        if layer!=len(group) or (layer and group[0][:2]!=(rows,workers)):
            raise ValueError('invalid order')
        group.append((rows,workers,separate,unique))
    if not steps or any(len(g)!=40 for g in steps.values()):
        raise ValueError('incomplete routing trace')
    def summarize(groups):
        flat=[r for g in groups for r in g]
        return dict(steps=len(groups),assignments=sum(8*r[0] for r in flat),
                    summed_worker_unique=sum(r[2] for r in flat),batch_unique=sum(r[3] for r in flat))
    return dict(all=summarize(list(steps.values())),eight=summarize([g for g in steps.values() if g[0][1]==8]))


if __name__=='__main__':
    with Path(sys.argv[1]).open() as log:
        print(json.dumps(report(log),indent=2))
