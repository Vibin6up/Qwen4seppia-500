"""Keep the strict score first. Report a separate fenced-JSON diagnostic, never credit it."""
import json
import re
import time

from sm86_evidence import example, grade
from sm86_probes import call, SEED

CLARIFY=('\nStart immediately with { and end with }. Return raw JSON without Markdown fences, '
         'explanations or text outside the object.')


def classify(text,want,stop,foreign):
    strict=grade(text,want,stop,foreign)
    wrapped=re.fullmatch(r'\s*`{3}(?:json)?\s*(\{.*\})\s*`{3}\s*',text,re.S|re.I)
    return dict(strict=strict,fenced=bool(wrapped),wrapped_ok=bool(wrapped and
                grade(wrapped[1],want,stop,foreign)['ok']),
                first_class='object' if text.strip().startswith('{') else 'fence' if wrapped else 'other')


def run(log,budget=0,clarify=False):
    refs=[example(SEED,i,0)[1] for i in range(8)]
    for focus in ([False] if budget else [False,True]):
        for i in range(3):
            prompt,want=example(SEED,i,budget,focus=focus)
            if clarify:
                prompt+=CLARIFY
            other=[token for r in refs if r!=want for token in (r['path'],*r['evidence'])]
            text,row=call(prompt,256,seed=SEED+i)
            info=classify(text,want,row['finish'],other)
            print(json.dumps(dict(row,worker=i,focus=focus,budget=budget,
                                  clarify=clarify,**info)),file=log,flush=True)
            if info['strict']['foreign']:
                raise RuntimeError('foreign evidence')
            if budget and not budget-2048 <= row['prompt'] <= budget-192:
                raise RuntimeError('length outside requested range')
            time.sleep(4)
