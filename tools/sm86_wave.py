"""Prepare matched short and 32K eight-worker diagnostic histories."""
from dataclasses import replace

LENGTHS={4096:245,32768:2215,131072:8769}


def truncate(messages, rows):
    """Move the three original signed records in proportion to available space."""
    lines = messages[0]['content'].splitlines(True)
    records = [s for s in lines if s.startswith('SIGNED RECORD ')]
    filler = [s for s in lines if s.startswith('Log ')]
    if len(records)!=3 or len(filler)!=8769 or not lines[-1].startswith('Return the three'):
        raise ValueError('unexpected source fixture')
    inserts=dict(zip((rows//30,rows//2,rows*29//30),records))
    out=[lines[0]]
    for i,line in enumerate(filler[:rows]):
        if i in inserts:
            out.append('\n'+inserts[i]+'\n')
        out.append(line)
    out.append(lines[-1])
    return [dict(role='user',content=''.join(out)),*messages[1:]]


def scale(bench, size):
    if size not in LENGTHS:
        raise ValueError(size)
    original=bench.fixture
    def fixture(profile,kind,worker):
        msgs,target,limit,idx=original(profile,kind,worker)
        if idx is None:
            msgs=truncate(msgs,LENGTHS[size])
        return msgs,target,limit,idx
    bench.fixture=fixture
    bench.PROFILES['eight']=replace(bench.PROFILES['eight'],budget=size)


def run(bench, size, log, pause):
    scale(bench,size)
    return bench.run('eight',log,pause)
