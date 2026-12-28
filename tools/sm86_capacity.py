"""Rebuild the two proposed shared 3M layouts using the matching Lane134 worker identities."""
from dataclasses import replace

LAYOUTS={'quad768':('four',49807,786432),'eight384':('eight',25231,393216)}
COLORS=('blue','green','silver','red','purple')


def make(bench,layout,task,worker):
    original,rows,budget=LAYOUTS[layout]
    if worker not in range(bench.PROFILES[original].workers):
        raise ValueError('invalid worker')
    if task in bench.SHORT:
        return bench.fixture(original,task,worker)
    op={'cold':'read','cached':'read','repeat':'edit'}.get(task,task)
    messages,want=bench.example(worker,op,original,direct_edit=True)
    lines=messages[0]['content'].splitlines(True)
    signed=[line for line in lines if line.startswith('SIGNED RECORD ')]
    if len(signed)!=3:
        raise ValueError('unexpected reference fixture')
    insert=dict(zip((rows//30,rows//2,rows*29//30),signed))
    out=[lines[0]]
    for i in range(rows):
        if i in insert:
            out.append('\n'+insert[i]+'\n')
        out.append(f'Log {worker}-{i}: {COLORS[i%5]} inventory check complete.\n')
    out.append(lines[-1])
    messages[0]['content']=''.join(out)
    return messages,want,192,None


def profile(bench,layout):
    ref,_,budget=LAYOUTS[layout]
    return replace(bench.PROFILES[ref],run=layout,pool=3*(1<<20),budget=budget,direct=True)
