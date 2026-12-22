"""Summarize replay output. Each file is one process run, so p50 spread across files is run-to-run spread."""
import argparse
import collections
import json
import statistics

STAGES = ("normalize_ns", "template_ns", "lookup_ns", "encode_ns", "insert_ns")


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def total(row):
    return row["json_ns"] + row["request_ns"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--classes", nargs="*", help="only these request classes")
    a = p.parse_args()
    groups, runs = collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list))
    bad = 0
    for path in a.files:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                bad += not (row["ids_match"] and row["boundary_ok"])
                if a.classes and row["class"] not in a.classes:
                    continue
                key = row["class"], row["arm"]
                groups[key].append(row)
                runs[key][path].append(total(row))
    print("| Class | Arm | n | Tokens | Text B | Reused B | Encoded B | Total ms p50 / p95 | Run p50 range | "
          "CPU ms p50 | JSON | Normalize | Template | Lookup | Encode p50 / p95 | Hit | Repl | Evict |")
    print("|---|---|" + "---:|" * 16)
    for (name, arm), rows in groups.items():
        mid = lambda k: statistics.median(r.get(k, 0) for r in rows)
        ms = lambda k: f"{mid(k) / 1e6:.3f}"
        spread = [statistics.median(v) / 1e6 for v in runs[name, arm].values()]
        times, encode = [total(r) / 1e6 for r in rows], [r.get("encode_ns", 0) / 1e6 for r in rows]
        share = lambda k: f"{sum(bool(r.get(k)) for r in rows) / len(rows):.0%}"
        print(f"| {name} | {arm} | {len(rows)} | {mid('tokens'):.0f} | {mid('text_bytes'):.0f} | {mid('reused_bytes'):.0f} | "
              f"{mid('encoded_bytes'):.0f} | {quantile(times, .5):.2f} / {quantile(times, .95):.2f} | "
              f"{min(spread):.2f}–{max(spread):.2f} | {ms('cpu_ns')} | {ms('json_ns')} | {ms('normalize_ns')} | "
              f"{ms('template_ns')} | {ms('lookup_ns')} | {quantile(encode, .5):.3f} / {quantile(encode, .95):.3f} | "
              f"{share('exact_hit')} | {share('replaced')} | {share('evicted')} |")
    rss = max(r["peak_rss_kib"] for rows in groups.values() for r in rows) / 1024
    kept = max(r.get("retained_bytes", 0) for rows in groups.values() for r in rows) / 1e6
    print(f"\nPeak process RSS {rss:.0f} MiB. Largest cache {kept:.1f} MB. Mismatches {bad}.")


if __name__ == "__main__":
    main()
