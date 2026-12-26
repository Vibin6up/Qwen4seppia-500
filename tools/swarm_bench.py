"""Loopback-only reproduction of the matched Seppia benchmark. Never execute outputs."""
import argparse
import ast
import concurrent.futures as futures
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
import urllib.request as http

T = time.monotonic
url = 'http://127.0.0.1:18781/v1/'
MODEL = 'qwen4-35b-a3b'
RUNS = Path(__file__).resolve().parents[1] / 'runs'


class NoRedirect(http.HTTPRedirectHandler):

    def redirect_request(self, *args):
        raise RuntimeError('Unexpected redirect from local server')


local = http.build_opener(http.ProxyHandler({}), NoRedirect())


def task(kind, i):
    key = 'run_' + hashlib.sha256(('swarm-20261226-%d' % i).encode()).hexdigest()[:9]
    if kind == 'tool':
        goal = {'name': 'review', 'parameters': {'run': key, 'start': i + 3, 'end': i + 10, 'write': False}}
        q = f'Return only JSON with keys name and parameters for review. Parameters are run (string "{key}"), start (integer {i + 3}), end (start plus seven), write (boolean false). No extra keys.'
        return (q, goal, key)
    if kind == 'edit':
        names = ['amber', 'brass', 'cedar', 'denim', 'ember', 'frost', 'glade', 'hazel', 'indigo', 'jade', 'kelp', 'lime', 'moss', 'navy', 'olive', 'pearl', 'quartz', 'rose', 'sand', 'teal']
        a = names[i % 20:] + names[:i % 20]
        old = 'def ' + key + '(row):\n    return {\n' + ''.join((f'        "{k}": row["{k}"],\n' for k in a)) + '    }'
        new = old.replace('row["' + a[4] + '"]', 'row["' + a[4] + '"] + 1').replace('row["' + a[13] + '"]', 'row["' + a[13] + '"] * 2')
        q = f'Return the entire Python function only. Preserve all field names and order. Add 1 to the value for {a[4]} and multiply the value for {a[13]} by 2. Make no other changes.\n' + old
        return (q, new, key)
    q = f'Write only a self-contained Python function {key}(items) that takes a list of integers and returns a list of the distinct integers in order of first appearance. No imports. Include a brief docstring explaining time and space complexity.'
    return (q, None, key)


def judge(k, i, s):
    q, want, key = task(k, i)
    if key not in s:
        return False
    s = re.sub('^\\s*```(?:json|python|py)?\\s*|\\s*```\\s*$', '', s).strip()
    try:
        if k == 'tool':
            return json.dumps(json.loads(s), sort_keys=True) == json.dumps(want, sort_keys=True)
        tree = ast.parse(s)
        if k == 'edit':
            return ast.dump(tree) == ast.dump(ast.parse(want))
        return len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and (tree.body[0].name == key) and bool(ast.get_docstring(tree.body[0])) and any((isinstance(n, ast.Return) for n in ast.walk(tree)))
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return False


def request(k, i, bar):
    q, _, key = task(k, i)
    d = dict(model=MODEL, messages=[{'role': 'user', 'content': q}], stream=True, stream_options={'include_usage': True}, temperature=0, reasoning_effort='off', max_tokens=512 if k == 'edit' else 256)
    req = http.Request(url + 'chat/completions', json.dumps(d).encode(), {'Content-Type': 'application/json'})
    bar.wait(timeout=8)
    start = T()
    first = None
    out = ''
    nt = None
    finish = None
    with local.open(req, timeout=75) as f:
        for raw in f:
            if not raw.startswith(b'data:'):
                continue
            if raw[5:].strip() == b'[DONE]':
                break
            j = json.loads(raw[5:])
            if j.get('usage'):
                nt = j['usage'].get('completion_tokens')
            for c in j.get('choices', []):
                txt = c.get('delta', {}).get('content') or ''
                if txt and first is None:
                    first = T()
                out += txt
                finish = c.get('finish_reason') or finish
    t = T()
    assert first and nt and (nt <= d['max_tokens'] + 2), (i, finish, nt)
    return dict(kind=k, i=i, start=start, first=first, end=t, n=nt, finish=finish, correct=judge(k, i, out) and finish == 'stop', marker=key, foreign=any((x != key for x in re.findall('run_[0-9a-f]{9}', out))), out=out)


def block(k, n, offset, count, pool, out, rates):
    t0 = T()
    rows = []
    peak = 0
    for lo in range(offset, offset + count, n):
        bar = threading.Barrier(n)
        jobs = [pool.submit(request, k, i, bar) for i in range(lo, lo + n)]
        a = [j.result() for j in jobs]
        rows.extend(a)
        peak = max(peak, max((sum((y['first'] <= r['first'] < y['end'] for y in a)) for r in a)))
        for r in a:
            print(json.dumps(r), file=out, flush=True)
        assert not any((r['foreign'] for r in a)), 'foreign run marker'
    elapsed = T() - t0
    ms = sorted(((r['first'] - r['start']) * 1000 for r in rows))
    m = dict(k=k, c=n, offset=offset, seq=count, ok=sum((r['correct'] for r in rows)), tok=sum((r['n'] for r in rows)), s=round(elapsed, 5), tps=round(sum((r['n'] for r in rows)) / elapsed, 2), p95=round(ms[math.ceil(0.95 * count) - 1]), peak=peak)
    print(json.dumps(m), file=rates, flush=True)
    return m['ok']


def schedule():
    for j, order in enumerate(((1, 2, 4, 8), (8, 4, 2, 1))):
        for n in order:
            for kind, base in (('tool', 208), ('edit', 0), ('code', 400)):
                yield (kind, n, base + j * 16, 8)


def check():
    if not __debug__:
        raise RuntimeError('Run without -O to keep checks enabled')
    for k in ['tool', 'edit']:
        for i in range(32):
            _, w, key = task(k, i)
            s = json.dumps(w) if k == 'tool' else w
            assert judge(k, i, s) and (not judge(k, i + 1, s)) and (not judge(k, i, s.replace(key, 'bad')))


def run(folder):
    check()
    with local.open(url + 'models', timeout=5) as response:
        if [model['id'] for model in json.load(response)['data']] != [MODEL]:
            raise RuntimeError('Expected the dedicated local Seppia server')
    folder.mkdir(parents=True, exist_ok=False)
    with futures.ThreadPoolExecutor(8) as pool, (folder / 'responses.jsonl').open('x') as out, (folder / 'rates.jsonl').open('x') as rates:
        warm = block('tool', 1, 100, 1, pool, out, rates)
        if warm != 1:
            raise RuntimeError('Warmup failed')
        for k, n, offset, count in schedule():
            block(k, n, offset, count, pool, out, rates)
            if k == 'code':
                time.sleep(9)
        print('COMPLETE', file=rates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('check')
    sub.add_parser('run').add_argument('name')
    args = parser.parse_args()
    if args.action == 'check':
        check()
        print('Offline scorer OK')
    elif re.fullmatch('[a-zA-Z0-9_-]+', args.name):
        run(RUNS / args.name)
    else:
        parser.error('Use a fresh run name with letters, digits, underscores or dashes')
