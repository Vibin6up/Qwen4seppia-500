"""Compare client records only. Supply the reference file first."""
import argparse
import json
from pathlib import Path
from statistics import mean,median

def rows(path):
    data=[json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(data)!=17 or len({r["name"] for r in data})!=17:
        raise ValueError("Expected one complete screen of 17 distinct prompts")
    return data

def summary(files):
    reference=rows(files[0])
    for filename in files:
        data=rows(filename)
        if any((a["request_sha"],a["name"])!=(b["request_sha"],b["name"]) for a,b in zip(data,reference)):
            raise ValueError("Requests differ: "+filename)
        print(filename)
        print("  output differences", [a["name"] for a,b in zip(data,reference) if a["sha"]!=b["sha"]])
        print("  check failures", [r["name"] for r in data if r["check"] is False])
        for prefix in ("code","prose","talk","4k","prime","follow","edit","late","early"):
            g=[r for r in data if r["name"].startswith(prefix)]
            if not g: raise ValueError("Missing group "+prefix)
            decode=[r["decode"] for r in g if r["decode"] and r["n"]>=128]
            print(f'  {prefix:7} n={len(g)} mean_decode={round(mean(decode),2) if decode else "-"} '
                  f'median_first_ms={median(r["first_ms"] for r in g):.2f} '
                  f'sum_s={sum(r["elapsed"] for r in g):.3f} '
                  f'over500={sum(x>500 for x in decode)}/{len(decode)}')
        print(f'  Long sequence (prime through early) {sum(r["elapsed"] for r in data[-6:]):.3f} s')
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",nargs="+")
    summary(p.parse_args().file)
