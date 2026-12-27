'Static trace, no GPU. Predict demand at layer l using only earlier layers and steps.'
from collections import Counter
from pathlib import Path
import csv, sys


def ordered(cands, score):
    return sorted(cands, key=lambda x: (-score(x), x * 2654435761 & 4294967295))[:128]


def add(name, guesses, counts, resident, missing):
    chosen = set(guesses)
    assert len(chosen) <= 128 and (not chosen & resident)
    counts[name, 'calls'] += 1
    counts[name, 'reads'] += len(chosen)
    counts[name, 'hits'] += len(chosen & missing)
    counts[name, 'miss'] += len(missing)


def main():
    """Reproduce the fixed CACHE131 trace comparison. Never modify the cache."""
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 tools/page_forecast.py CACHE131_TRACE')
    f = Path(sys.argv[1])
    counts = Counter()
    history = {}
    calls = miss = 0
    for line in f.open():
        if not line.startswith('cache131 '):
            continue
        layer, ep, m, hand, ns, n, *r = map(int, line.split()[1:])
        a = r[3 * n + 1:]
        before, after, flags = (a[::3], a[1::3], a[2::3])
        assert len(after) == 8704 and layer == calls % 10
        resident = set(before)
        if not layer:
            votes = Counter()
            prev = set()
        old = history.get(layer)
        valid = old and old[0] + 1 == ep and (old[1] == before)
        if valid:
            fast, slow = old[2:]
        else:
            fast, slow = ({}, {})
        # Rank before reading current demand. Only prior layer and earlier step scores are available.
        cands = prev - resident
        proposed = {}
        if layer:
            proposed['previous-only'] = ordered(cands, lambda x: 0)
            proposed['layer-vote'] = ordered(cands, lambda x: votes[x])
            proposed['vote+decay'] = ordered(cands, lambda x: votes[x] + fast.get(x, 0) + slow.get(x, 0))
            proposed['agreement>=2'] = ordered((x for x in cands if votes[x] >= 2), lambda x: votes[x] + fast.get(x, 0) + slow.get(x, 0))
            proposed['agreement>=3'] = ordered((x for x in cands if votes[x] >= 3), lambda x: votes[x] + fast.get(x, 0) + slow.get(x, 0))
        need = {p for p, b in zip(after, flags) if b & 2}
        missing = need - resident
        assert len(missing) == m
        for name, g in proposed.items():
            add(name, g, counts, resident, missing)
        votes.update(need)
        prev = need
        fast = {x: w * 0.4 for x, w in fast.items() if w > 0.015}
        slow = {x: w * 0.85 for x, w in slow.items() if w > 0.015}
        for x in need:
            fast[x] = fast.get(x, 0) + 0.6
            slow[x] = slow.get(x, 0) + 0.15
        history[layer] = (ep, after, fast, slow)
        calls += 1
        miss += m
    assert calls == 1050 and miss == 919905
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('policy calls guesses hits eligible_misses precision_pct covered_pct extra_MB ideal_hidden_ms'.split())
    for name in sorted(set((k[0] for k in counts))):
        a, b, c, d = (counts[name, k] for k in ['calls', 'reads', 'hits', 'miss'])
        assert a == 945
        out.writerow([name, a, b, c, d, round(100 * c / b, 2), round(100 * c / d, 2), round((b - c) * 17408 / 1000000.0, 2), round(c / miss * 605.72, 2)])


if __name__ == "__main__":
    main()
