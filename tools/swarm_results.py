"""Reconcile a complete local run and emit only aggregate statistics."""
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from statistics import mean
from swarm_bench import RUNS, schedule, judge


def summarize(name, output):
    if not __debug__ or not re.fullmatch('[a-zA-Z0-9_-]+', name):
        raise ValueError('Use an unoptimized interpreter and a valid run name')
    w = csv.writer(output, lineterminator='\n')
    w.writerow('run,clients,task,requests,passed,output_tokens,seconds,aggregate_tps,passing_tps,passes_per_second,mean_request_tps,p50_first_ms,p95_first_ms,peak_overlap,lost_vs_solo,gained_vs_solo,capped,foreign'.split(','))
    reference = {}
    expected_schedule = list(schedule())
    d = RUNS / name
    lines = (d / 'rates.jsonl').read_text().splitlines()
    assert lines[-1] == 'COMPLETE'
    blocks = list(map(json.loads, lines[:-1]))
    responses = list(map(json.loads, (d / 'responses.jsonl').read_text().splitlines()))
    assert len(blocks) == 25 and len(responses) == 193
    assert blocks.pop(0)['seq'] == 1 and responses.pop(0)['correct']
    assert [b['c'] for b in blocks] == [i for i in (1, 2, 4, 8, 8, 4, 2, 1) for k in range(3)]
    solo = {}
    for j, b in enumerate(blocks):
        assert (b['k'], b['c'], b['offset'], b['seq']) == expected_schedule[j]
        a = responses[j * 8:(j + 1) * 8]
        assert [x['i'] for x in a] == list(range(b['offset'], b['offset'] + 8))
        assert b['tok'] == sum((x['n'] for x in a)) and b['ok'] == sum((x['correct'] for x in a))
        assert b['seq'] == len(a) == 8 and max((x['end'] for x in a)) - min((x['start'] for x in a)) <= b['s'] + 1e-05
        for x in a:
            marker = 'run_' + hashlib.sha256(('swarm-20261226-%d' % x['i']).encode()).hexdigest()[:9]
            assert marker == x['marker'] and b['k'] == x['kind'] and (x['start'] <= x['first'] <= x['end'])
            assert x['foreign'] == any((key != marker for key in re.findall('run_[0-9a-f]{9}', x['out'])))
            assert x['correct'] == (judge(x['kind'], x['i'], x['out']) and x['finish'] == 'stop')
            if b['c'] == 1:
                solo[x['i']] = x['correct']
        b['items'] = a
    for c in (1, 2, 4, 8):
        for k in ('tool', 'edit', 'code', 'all'):
            bb = [b for b in blocks if b['c'] == c and (k == 'all' or b['k'] == k)]
            a = [x for b in bb for x in b['items']]
            ids = sorted((x['i'] for x in a))
            assert len(set(ids)) == len(ids) == (48 if k == 'all' else 16) and reference.setdefault(k, ids) == ids
            tm = sum((b['s'] for b in bb))
            tok = sum((x['n'] for x in a))
            ok = [x for x in a if x['correct']]
            delays = sorted((1000 * (x['first'] - x['start']) for x in a))
            w.writerow([
                name, c, k, len(a), len(ok), tok, round(tm, 5),
                round(tok / tm, 2), round(sum(x['n'] for x in ok) / tm, 2),
                round(len(ok) / tm, 3),
                round(mean(x['n'] / (x['end'] - x['start']) for x in a), 2),
                round(statistics.median(delays)), round(delays[math.ceil(0.95 * len(a)) - 1]),
                max(b['peak'] for b in bb),
                sum(solo[x['i']] and not x['correct'] for x in a),
                sum(not solo[x['i']] and x['correct'] for x in a),
                sum(x['finish'] == 'length' for x in a), sum(x['foreign'] for x in a),
            ])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 tools/swarm_results.py NAME')
    summarize(sys.argv[1], sys.stdout)
