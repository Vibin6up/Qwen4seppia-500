"""Exact-ID, greedy legacy completion boundary check. No re-encoding of text."""
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import threading
from time import perf_counter as now
from urllib.request import Request
from cooperate import digest


def ranks(path):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315":
        raise ValueError("unmatched token table")
    pairs = [s.split() for s in blob.splitlines()]
    table = {base64.b64decode(k):int(v) for k,v in pairs}
    if len(table) != len(pairs) or len(set(table.values())) != len(table):
        raise ValueError("not one-to-one")
    return table


def encode_tokens(table, tokens):
    if any('�' in x or not x for x in tokens):
        raise ValueError("ambiguous or missing token bytes")
    return [table[x.encode()] for x in tokens]


def post(ids, cap, reuse):
    import lane_bench as b
    obj = dict(prompt=ids, model=b.MODEL, temperature=0, max_tokens=cap, logprobs=1,
               stream=False, cache_prompt=reuse)
    req = Request(b.url + "completions", json.dumps(obj).encode(), {"Content-Type":"application/json"})
    with b.local.open(req, timeout=150) as r:
        data = json.load(r)
    u = data["usage"]
    c = data["choices"][0]
    tokens = c["logprobs"]["tokens"]
    if (len(ids)!=u["prompt_tokens"] or len(tokens)!=u["completion_tokens"]
            or ''.join(tokens)!=c["text"] or len(tokens)!=cap or c["finish_reason"]!="length"):
        raise ValueError(f"partial, ambiguous or early stop at {len(tokens)} of {cap}")
    return tokens, u["prompt_tokens_details"]["cached_tokens"], data.get("timings",{})


def check_slices(table, n, check, log, send=post, total=1280):
    # Use an unfinished repeating data sequence. Greedy only, no tool parsing.
    patterns = [[" red", " blue", " gold", " green"], [" west", " east", " north", " south"]]
    assert n==2
    baseline = {}
    for width in (total,1024,512,256):
        all_ids = [encode_tokens(table, p*32) for p in patterns]
        wall = now()
        for start in range(0,total,width):
            cap = min(width, total-start)
            b = threading.Barrier(n)
            def worker(i):
                b.wait(timeout=10)
                t=now()
                tokens, cached, timings = send(all_ids[i],cap,start>0)
                ids = encode_tokens(table,tokens)
                if len(ids)!=cap:
                    raise ValueError("wrong slice size")
                return ids, dict(agent=i, width=width, offset=start, count=cap,
                                 elapsed=now()-t, cached=cached, prompt=len(all_ids[i]),
                                 timing=timings, sha=digest(str(ids)))
            with ThreadPoolExecutor(max_workers=n) as pool:
                rows = list(pool.map(worker, range(n)))
            good = True
            for i,(ids, row) in enumerate(rows):
                if width==total:
                    baseline[i]=ids
                ref=baseline[i][start:start+cap]
                row["equal"]=ids==ref
                row["first_diff"]=next((start+k for k,(a,b) in enumerate(zip(ref,ids)) if a!=b),None)
                good &= row['equal']
                all_ids[i].extend(ids)
                print(json.dumps(row),file=log,flush=True)
            check()
            if not good:
                print("diverged",width,start,flush=True)
                return False
        print("width",width,"wall",round(now()-wall,3),flush=True)
    return True
