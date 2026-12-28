# Eight-worker verification with a page-count check

One isolated run, December 28, 2026. Compare with the earlier [NAME160A2 control](SM86.md) at 310 W. No deployment. This experiment measures a combined change to verification width and attention grouping. It does not separate the costs of those two changes.

## Design

The reference bounds restored verification at 16 rows. Each of eight workers needs one target row. A 24-row batch has room for 16 additional draft rows. That is an upper limit, not a guarantee of draft acceptance. Previous fixed tiling broke wider batches into multiple attention launches even when the workers needed overlapping pages.

For eight active restored slots only, allow up to 24 actual rows inside the existing 32-row planner. Keep graph capture off. On batches above 16 rows, after each sparse selection, count distinct logical pages per worker on the GPU. Reuse selection scratch and copy eight counts to the host. The host waits on the compute stream before choosing the grouping. This adds up to ten synchronization points per wide step. Keep the same attention selections, target verifier, KV precision and model weights.

Each 16-token page contains four selected four-token blocks. Count duplicates once within a worker and never collapse them across workers. Charge each occurrence beyond the bitmap separately. At most three remainder tokens plus a chain of at most 16 can span at most three pages, so add three per worker. Include all eight only if the sum is at most 8,224. Otherwise reuse the sequential slot-group method with at most 16 rows in a group. The latter needs at most 16 × 512 + 8 × 3 = 8,216 pages. Require at least 8,704 resident pages and capacity for 8,224 misses. Abort on unexpected geometry or an overflow. The summary reports a conservative bound, not actual PCIe bytes.

## Reproduction

Start with the original [SM86](SM86.md) FE build and 32-row pool, including the pinned Lane134 sources, original dense archive and the 1,536-token prefill chunk. Build the research patch into a fresh directory. The example assumes the CUDA 13.5 installation is under /usr/local/cuda.

```bash
CPLUS_INCLUDE_PATH=/usr/local/cuda/include python3 -B tools/sm86_trace.py --union24 "$b" "$r/names" "$r/pool" "$r/union24"
g++ -O2 -std=c++20 -Ipatches -I"$b/../source/src" -I"$b/../source/include" tools/union24_check.cpp -o "$r/check24"
"$r/check24"
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

Use the generated `$r/union24/trace` with the FE eight-worker launcher, the unchanged eight-worker synthetic panel and external safety monitor. The name comes from the link helper. No CUDA event profiling was applied. The client uses four-second pauses and scores 64 replies after one unscored warmup. Keep the first eight 130,558-token requests separate from the four warm waves. Count warm throughput across all workers divided by the sum of the four group durations, including first-token waits. The strict target is 64/64 with no new output differences and a repeatable speed gain. Use the following offline checks with local logs.

```bash
python3 -B tools/union24_summary.py engine.log
python3 -B tools/splice_metrics.py rates.jsonl
```

CPU validation used 65,536 slot layouts with negative checks and 512 synthetic page sets. The independent count check admitted 235 sets and routed 277 to fallback. It does not execute the CUDA kernel. Clean same-path recompilation reproduced the SM86 disassembly for the changed CUDA object and the entire stripped executable. Unstripped files differed in an NVCC temporary source name.

## Results

**Keep the reference decoder.** UNION8 averaged 299.67 warm tok/s, 3.37% above NAME160A2 in one unpaired screen. This falls below the earlier 302.74 tok/s preview-off screen. Both short coding failures remain. Every scored input and answer fingerprint matched NAME160A2. The candidate passed 8/8 tools, 8/8 short edits, 6/8 short coding tasks and 40/40 long tasks. All 32 warm replies reused their prefixes with overlapping streams. No worker marker leaked. The unchanged 62/64 is a failed promotion gate.

| Metric | NAME160A2 | UNION8 |
|---|---:|---:|
| Cold group seconds | 154.634 | 154.122 |
| Warm group seconds | 5.243 | 5.072 |
| Warm aggregate tok/s | 289.90 | 299.67 |
| Mean worker tok/s | 37.31 | 38.36 |
| Warm first content p50 / p95 ms | 497.88 / 869.94 | 497.96 / 873.83 |
| Cached recall tok/s | 278.31 | 261.40 |
| Correction tok/s | 175.76 | 178.01 |
| Edit tok/s | 279.34 | 293.06 |
| Repeated edit tok/s | 397.88 | 429.97 |
| Restored target steps | 107 | 83 |
| Restored rows | 1,630 | 1,720 |

Per-worker warm rates, in worker order, were 38.37, 38.31, 38.49, 38.41, 38.32, 38.54, 38.14 and 38.33 tok/s. Average worker rate uses individual timing. Aggregate uses wall time through the last reply.

All eight workers were active on 80 of 83 restored steps. Of these, 66 ran at 24 rows. All 660 wide sparse layer calls used one group. The largest observed page bound was 7,249 against the 8,224 threshold. The fallback was checked offline but never triggered live. The trial reduced step count while increasing total verified rows. Cached recall regressed. The two edit waves accounted for the net time saving. Summed intervals from earliest worker request to first content across the four warm waves changed from 2.129 s to 2.131 s. For 1,520 warm tokens, 1,000 tok/s would require 1.520 s for everything. Improving generation alone cannot reach that target with the current startup times.

The 310 W Founders Edition peaked at 63°C core, 74°C hotspot and 92°C memory. Minimum free memory was 808 MiB GPU and 33,772 MiB host. No sampled NVIDIA thermal flag or GPU error. No other hardware was tested.

A useful follow-up would keep the first verification steps narrow, widen only sustained generation and measure the synchronization cost of the ten host decisions separately. Compare with a contemporaneous alternating control before attributing gains to the design. Do not remove the capacity fallback or infer 32-row safety from these data.
