"""Read the original eight-client score files. Print phase timings, never answers."""
import argparse
import json
import math
from pathlib import Path
import statistics


def timings(records):
    warm = [g for g in records if g.get("task") in ("cached","correct","edit","repeat")]
    if [g["task"] for g in warm] != ["cached","correct","edit","repeat"]:
        raise ValueError("missing or reordered warm groups")
    duration = tokens = first_delay = 0
    response = []
    for g in warm:
        rows = g["rows"]
        if len(rows)!=8 or {r['i'] for r in rows} != set(range(8)):
            raise ValueError("missing worker")
        if any(not r['ok'] or r['foreign'] or r['finish']!='stop' or
               not (r['start']<=r['first']<=r['last']<=r['end']) for r in rows):
            raise ValueError("ineligible warm group")
        start = min(r['start'] for r in rows)
        if not (max(r['first'] for r in rows)<min(r['last'] for r in rows)
                and max(r['end'] for r in rows)-start <= g['seconds']+1e-6):
            raise ValueError("inconsistent timing")
        duration += g['seconds']
        tokens += sum(r['nt'] for r in rows)
        first_delay += min(r['first'] for r in rows) - start
        response.extend(r['first']-r['start'] for r in rows)
    return dict(generated=tokens,wall_s=duration,aggregate=tokens/duration,
                first_s=first_delay,remaining_s=duration-first_delay,
                p50_ms=1000*statistics.median(response),
                p95_ms=1000*sorted(response)[math.ceil(.95*len(response))-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rates",type=Path)
    print(json.dumps(timings(list(map(json.loads,parser.parse_args().rates.read_text().splitlines())))))
