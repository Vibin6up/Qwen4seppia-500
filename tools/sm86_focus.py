"""Deterministic selection control for the 256K exact-evidence failures."""
import json
import time

import lane_bench as b
from sm86_evidence import example
from sm86_diagnose import CLARIFY, classify
from sm86_probes import SEED, call
from sm86_reason import select


def excerpts(prompt):
    """Preserve the original request on ambiguous, missing or unsupported evidence."""
    try:
        out=select(prompt)
    except (ValueError,IndexError,TypeError):
        return prompt,True
    lines=[line for line in out.splitlines() if line.startswith("[")]
    if (not any(' APPROVED ' in line for line in lines)
            or sum(' deployment ' in line for line in lines)!=1):
        return prompt,True
    return out,False


def run(log,send=call):
    refs=[example(SEED,i,0)[1] for i in range(8)]
    for i in range(3):
        prompt,want=example(SEED,i,262144)
        source_sha=b.sha(prompt+CLARIFY)
        start=time.monotonic()
        chosen,expanded=excerpts(prompt)
        prep_ms=(time.monotonic()-start)*1000
        text,row=send(chosen+CLARIFY,256,seed=SEED+i)
        other=[s for r in refs if r!=want for s in (r['path'],*r['evidence'])]
        info=classify(text,want,row['finish'],other)
        print(json.dumps(dict(row,worker=i,source_sha=source_sha,prep_ms=prep_ms,
                              expanded=expanded,**info)),file=log,flush=True)
        if info['strict']['foreign'] or not 0<row['nt']<=258:
            raise RuntimeError('worker marker or length')
        time.sleep(4)
