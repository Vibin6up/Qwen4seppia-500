"""Check the released metrics and request manifests without network, models or a GPU."""
import collections
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import bench

ROOT = Path(__file__).resolve().parents[1]


def check(value, message):
    if not value:
        raise ValueError(message)


def records(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def inputs(suite):
    return [bench.digest(json.dumps(t[2]).encode()) for t in bench.schedule(suite)]


def verify():
    for line in (ROOT / "results/manifest.sha256").read_text().splitlines():
        wanted, name = line.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == wanted, name)
    requests = inputs("full")
    check(len(requests) == 193 and requests[:187] == inputs("core"), "core schedule")
    check(bench.digest("".join(requests).encode()) ==
          "dcc72976b51793c10e77fe1f56e073e8b68b72cd691e62bcc3d204175958eeca", "full schedule")
    core = bench.digest("".join(requests[:187]).encode())
    blocks = collections.defaultdict(list)
    print("Study     Configuration        Chat   Python  Overall chat   Code  Tools")
    public = records("public55.csv")
    check([r["variant"] for r in public] == ["target", "hybrid", "daily"], "public profiles")
    for r in public:
        check(r["inputs"] == bench.digest("".join(requests).encode()), "public schedule")
        for group, count in (("chat", 60), ("python", 6)):
            n = int(r[group+"_tokens_after_first"])
            speed = n / float(r[group+"_seconds"])
            overall = (n + count) / float(r[group+"_wall_seconds"])
            check(abs(speed-float(r[group+"_tps"])) < .001, "public decode")
            check(abs(overall-float(r[group+"_overall"])) < .001, "public overall")
        print(f"PUBLIC55  {r['variant']:18} {float(r['chat_tps']):7.2f} {float(r['python_tps']):7.2f}"
              f" {float(r['chat_overall']):12.2f}    {r['python_ok']}/6    {r['tool_ok']}/3")
    for r in public[:2]:
        for label in ("chat", "python"):
            gain = float(public[-1][label+"_tps"]) / float(r[label+"_tps"]) - 1
            print(f"daily vs {r['variant']} {label}: {gain:+.1%}")
    rows = records("launches.csv")
    check(len(rows) == 24, "launch count")
    for r in rows:
        check(core == r["inputs"], "request order")
        for group in ("chat", "python"):
            speed = int(r[group+"_tokens_after_first"]) / float(r[group+"_seconds"])
            check(abs(speed-float(r[group+"_tps"])) < .001, "speed")
        blocks[r["study"], r["variant"]].append(r)
    rates = {}
    for key, group in blocks.items():
        def total(k):
            return sum(float(x[k]) for x in group)
        chat = total("chat_tokens_after_first") / total("chat_seconds")
        code = total("python_tokens_after_first") / total("python_seconds")
        n = len(group)
        wall = (total("chat_tokens_after_first") + 60*n) / total("chat_wall_seconds")
        print(f"{key[0]:9} {key[1]:18} {chat:7.2f} {code:7.2f} {wall:12.2f}"
              f"  {total('python_ok'):3.0f}/{6*n:<2}  {total('tools_ok'):2.0f}/{3*n}")
        rates[key] = chat, code
    check({r["chat_hash"] for r in blocks["SEPPIA54", "Tune28+"]} == {public[-1]["chat_hash"]},
          "Tune28+ chat reproduction")
    for study, base in [("SEPPIA54", "int8 hybrid"), ("STRATA48", "Strata 0.2.37")]:
        a, b = rates[study, "Tune28+"], rates[study, base]
        print(f"{study} vs {base}: chat {100*(a[0]/b[0]-1):+.1f}%, Python {100*(a[1]/b[1]-1):+.1f}%")
    check([round(x, 2) for x in rates["SEPPIA54", "Tune28+"]] == [261.98, 651.41], "headline")
    prefix = records("prefix.csv")
    check(len(prefix) == 88, "prefix count")
    for profile in ("Tune28+", "PREFIX43"):
        for run in ("0", "1"):
            part = [r for r in prefix if r["variant"] == profile and r["run"] == run]
            check([r["request_sha"] for r in part] == inputs("prefix"), "prefix schedule")
            check(sum(r["check"] == "True" for r in part) == 18, "prefix answers")
    for r in prefix:
        peers = [p for p in prefix if p["run"] == r["run"] and p["name"] == r["name"]]
        check(len(peers) == 2 and len({(p["sha"], p["n"], p["finish"]) for p in peers}) == 1,
              "prefix output mismatch")
    for names in [("edit16","late16","late16b","after-early"),
                  ("late28","late28b","return28"), ("branch-revised","branch-revised2")]:
        a, b = [median(float(x["first_ms"]) for x in prefix
                       if x["name"] in names and x["variant"] == profile)
                for profile in ("Tune28+", "PREFIX43")]
        print(f"{names[0]}: {a:.2f} -> {b:.2f} ms ({100*(1-b/a):.1f}% less wait)")


if __name__ == "__main__":
    verify()
