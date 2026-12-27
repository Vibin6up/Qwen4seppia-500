"""Check public aggregate scores against the replay recipes without a GPU."""
import argparse
import csv
import json

from lane134 import PROFILES, ROOT
from lane_bench import LONG, SHORT, WARM, fixture, sha


def fingerprints(name, p):
    ids = []
    for kind in SHORT + LONG:
        for i in range(p.workers):
            messages, target, _, _ = fixture(name, kind, i)
            ids.append(sha(json.dumps(messages)) + sha(target))
    return sha("".join(ids))


def verify(row):
    name = row["profile"]
    p = PROFILES[name]
    n = p.workers
    expected = dict(trial=p.run.upper(), workers=n, context_each=p.budget,
                    pool_tokens=p.pool, warm_tokens=190*n, long_pass=5*n, long_total=5*n,
                    short_pass=3*n-int(name in ("four", "quad512")), short_total=3*n,
                    fixture_sha256=fingerprints(name, p))
    for field, value in expected.items():
        if row[field] != str(value):
            raise ValueError(f"{name} mismatch in {field}")
    if not p.budget-1024 <= int(row["initial_input_each"]) <= p.budget-192:
        raise ValueError(f"{name} initial input outside recorded budget")
    if round(190*n/float(row["warm_s"]), 2) != float(row["warm_tps"]):
        raise ValueError(f"{name} group wall rate mismatch")
    # Each task rate in the CSV is rounded to 0.01 tok/s. Bound the implied time.
    def seconds(offset):
        return sum(n*tokens/(float(row[k+"_tps"])+offset)
                   for k, tokens in zip(WARM, (24, 24, 71, 71)))
    if not seconds(.005) <= float(row["warm_s"]) <= seconds(-.005):
        raise ValueError(f"{name} task rates inconsistent with total wall time")


def render(rows):
    lines = ["""# Lane134 scorecard

December 26–27, 2026 · One ASUS Turbo RTX 3090 · 275 W · PCIe 4.0 ×16 · Ryzen 9 9950X · DDR5

[Rebuild and replay](LANE134.md) · [Download aggregate CSV](scorecard.csv) · [Trial notes and failed controls](LONG-CONTEXT.md)

## Completed long-context trials

Cold wall includes initial generation for the group. Warm rates include first text and exclude cold fill and cooldowns. Each worker generated 190 tokens over four warm requests. The worker column averages individual request rates pooled per worker. Aggregate divides all output tokens by the sum of group wall times. First text is the median request latency to the first nonempty content chunk in each phase.

| Profile | Trial | Agents × budget | Cold wall (s) | Cold first text (s) | Worker tok/s | Aggregate tok/s | Warm first text (ms) | Long exact | Short |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"""]
    for r in rows:
        lines.append("| `{profile}` | {trial} | {workers} × {budget:,} | {cold:,.2f} | {first:,.2f} | {mean_worker_tps} | **{rate:.2f}** | {p50_first_ms} | {long_pass}/{long_total} | {short_pass}/{short_total} |".format(
            **r, budget=int(r["context_each"]), cold=float(r["cold_s"]), first=float(r["cold_p50_first_s"]), rate=float(r["warm_tps"])))
    lines.append("""
All nine completed profiles passed exact long recall, correction and edits. FOUR145 and QUAD151 each failed one short Python syntax check. The short checks cover JSON, an AST edit and function structure. No generated code was executed. SOLO148 failed the numbered 1M edit and stopped early. LABEL149 used revised instructions and the same strict grader. SOLO153 stopped at planning. SOLO153B used fewer draft slots. [Original results](LONG-CONTEXT.md#original-numbered-instruction)

## Warm aggregate output by task (tok/s)

| Profile | Recall | Correction | New edit | Repeated edit |
|---|---:|---:|---:|---:|""")
    for r in rows:
        lines.append("| `{profile}` | {cached_tps} | {correct_tps} | {edit_tps} | {repeat_tps} |".format(**r))
    lines.append("""
## Sampled resources

Minima are remaining capacity on the whole machine. Temperatures are observed peaks in °C. Sampling can miss short excursions.

| Profile | Free VRAM (MiB) | Available RAM (MiB) | Core | Hotspot | Hottest memory chip |
|---|---:|---:|---:|---:|---:|""")
    for r in rows:
        lines.append("| `{profile}` | {min_free_vram_mib} | {min_available_ram_mib} | {max_core_c} | {max_hotspot_c} | {max_chip_c} |".format(**r))
    lines.append("""
## How to interpret these numbers

The inputs are repetitive synthetic logs and the outputs are short. Only solo2m and solo3m exceed the model’s declared 1,048,576 positions per sequence. Treat those as extrapolation experiments. The 3M cold fill took about 49 minutes and left only 349 MiB of VRAM at the lowest sample. These tests do not establish general coding or long-document accuracy.

The [310 W short-prompt comparison](SWARM.md) used stock Seppia. It reached 1,117.12 tok/s with 43/48 checks at eight clients and 1,348.81 tok/s for four-client edits alone. [Tune28+](BENCHMARKS.md) covers earlier single-stream measurements. Keep these workloads separate.

Generated from [scorecard.csv](scorecard.csv) with `python3 tools/verify_lane.py --write`. The default command checks recipe fingerprints, counts, throughput arithmetic and this page. It cannot independently authenticate timings or regrade private responses.
""")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the Markdown from the CSV")
    args = parser.parse_args()
    with (ROOT / "scorecard.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [r["profile"] for r in rows] != list(PROFILES):
        raise ValueError("Missing, reordered or duplicate profile")
    for row in rows:
        verify(row)
    page = render(rows)
    md = ROOT / "SCORECARD.md"
    if args.write:
        md.write_text(page, encoding="utf-8")
    if md.read_text(encoding="utf-8") != page:
        raise ValueError("SCORECARD.md differs from scorecard.csv")
    print(f"Verified {len(rows)} profiles and {sum(8*p.workers for p in PROFILES.values())} fixture pairs")


if __name__ == "__main__":
    main()
