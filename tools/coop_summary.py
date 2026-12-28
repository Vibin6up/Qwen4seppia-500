"""Summarize local cooperative-trial JSONL without writing prompts or model outputs."""
import json
from collections import defaultdict
from statistics import median
from math import ceil, isfinite
from pathlib import Path
import argparse


def summarize(data):
    groups = defaultdict(list)
    for record in data:
        key = tuple(record[k] for k in ("kind","n","quota","policy"))
        groups[key].append(record)
    for (kind,n,q,p), episodes in groups.items():
        seeds = [e["seed"] for e in episodes]
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate episode")
        unique = 0
        for ep in episodes:
            a = ep["rows"]
            if (len(a)!=q or {r['agent'] for r in a}!=set(range(n))
                    or not isfinite(ep["wall"]) or ep["wall"]<=0):
                raise ValueError("incomplete episode")
            if any(r["foreign"] or not 0<r["nt"]<=32 for r in a):
                raise ValueError("scope or length violation")
            if kind=="route":
                good = [{r["job"] for r in a if r["stage"]==s and r["ok"]} for s in [0,1]]
                count = len(good[0]&good[1])
            else:
                good = {r["job"] for r in a if r["ok"]}
                count = len(good) if kind=="tree" else sum(k%2==0 and k+1 in good for k in good)
            if count!=ep["unique"]:
                raise ValueError("inconsistent score")
            unique += count
        rows = [r for ep in episodes for r in ep["rows"]]
        durations = sorted(r["end"]-r["t"] for r in rows)
        wall = sum(e["wall"] for e in episodes)
        rate = sum(r["nt"] for r in rows)/wall
        yield dict(kind=kind,workers=n,policy=p,quota=q,seeds=seeds,seconds=wall,
                   exact=sum(r["ok"] for r in rows),calls=len(rows),unique=unique,
                   results_per_minute=60*unique/wall,aggregate=rate,mean_per_worker=rate/n,
                   median_first_ms=1000*median(r["first"]-r["t"] for r in rows),
                   p95_ms=1000*durations[ceil(.95*len(rows))-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    with parser.parse_args().file.open() as f:
        for result in summarize(map(json.loads,f)):
            print(json.dumps(result,allow_nan=False))
