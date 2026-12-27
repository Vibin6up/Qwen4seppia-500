# RTX 3090 measurements · December 21, 2026

For the **275 W Lane134 experiments**, use the [build and replay guide](LANE134.md) and [nine-profile scorecard](SCORECARD.md).

For the **310 W concurrent benchmark**, use [the separate Seppia v0.8.5 release and swarm recipe](SWARM.md).

**December 26 follow-up.** See [four long histories on one 310 W card](FOUR-CLIENTS.md) for the host-cache comparison and [six and eight clients](AGENT-LAYOUTS.md) for per-client rates, queue times and aggregate throughput. The December 21 single-stream measurements below are unchanged.

We wanted the fastest *usable* single stream for conversation, code and tools. We kept sampled chat separate from greedy Python, checked answers alongside timing and measured the cost of reading a changed prompt separately. Each speed is for **one card serving one request at a time**. The numbers are local observations. Different prompts, power budgets and software stacks can change the ranking.

## PUBLIC55 · Rebuild from this repository

**GPU power limit.** We ran all three builds on the same 24 GiB RTX 3090 with a **250 W power limit**. The `peak_w` column in the [results CSV](results/public55.csv) records the highest sampled power draw. When comparing runs, report the configured limit separately from those readings.

**Context setting.** All three PUBLIC55 servers used `--ctx 262144` (256K tokens) with FP8 KV cache. Each of the 60 timed chat prompts contained 69–88 input tokens. The longest PUBLIC55 input was 16,193 tokens. The separate PREFIX43 study reached 28,205 input tokens. We did not benchmark a full 256K prompt.

| Profile | Chat tok/s | Overall chat | Median / p95 first content, ms | Python tok/s | Python passed | Tools passed | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Target alone | 176.74 | 169.47 | 44.34 / 45.19 | 176.02 | 5/6 | 3/3 | 19,491 |
| Stock hybrid | 226.85 | 214.93 | 47.40 / 48.58 | 623.42 | 6/6 | 2/3 | 20,021 |
| Daily | **257.87** | **242.73** | 47.11 / 48.21 | **642.44** | **6/6** | **3/3** | 21,025 |

All three passed 10/12 format checks, 6/6 short answers, 4/4 extra retrieval and image checks and 2/2 prefix stability sets. No timed chat or Python reply hit the output cap. The target alone failed the interval exercise. The public daily build reproduced all 184 core streamed answer hashes from each of the four earlier Tune28+ controls. It peaked at 349.30 chat tok/s on a single reply and 728.04 on a single Python exercise. Two of 60 chats reached 300. The target alone had the lowest median time to first content.

The public installer compiled both executables from the same archive using CUDA 13.5 and SM 86. We ran the generated command lines in an isolated launcher, with local files verified against the installer hashes, one server at a time. Port and absolute file locations were local to the test. Each profile started fresh. The daily build includes serving changes, Tune28+, PREFIX43 and the constant policy. The hybrid-to-daily difference measures that bundle. There was one pass in fixed order. Treat small differences as provisional.

[Per-build metrics](results/public55.csv) include answer-set hashes, elapsed times, truncations, p95 first content, GPU memory, temperature, power and the median SM clock for samples above 90% GPU utilization. Hardware counters were sampled every 500 ms across the whole launch. Peaks can miss transients. Compare your own complete full or core runs without executing their answers.

```bash
python3 tools/compare_local.py runs/target.jsonl runs/hybrid.jsonl runs/tuned.jsonl
```

## SEPPIA54 · Tune28+ against Seppia v0.8.0

In this earlier panel two 3090s ran independent servers, with controls at both ends on both cards. The eight comparison configurations ran in opposing orders. Across 20 launches that gave 1,200 timed chats on 60 distinct prompts. All used the same target, drafter and projector files. The research control used the adaptive verifier and serving flags. [Upstream v0.8.0](https://github.com/sfumato-ai/seppia/tree/a4aa6c6e2093d0012d283d9e98e9f1bd9d126727) used dynamic vision and its own graph and quantization paths. The FP8, INT8 and Seal3 labels below refer to KV cache settings. All used INT8 draft quantization. The engines reported different effective dense formats despite the matched request for INT8.

| Effective configuration | Chat tok/s | vs Tune28+ | ≥300 | Python tok/s | Python passed | Tools passed | Format passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tune28+ | 261.98 | +0.0% | 10/240 | 651.41 | 24/24 | 12/12 | 40/48 |
| FP8 hybrid | 213.96 | -18.3% | 0/120 | 626.39 | 12/12 | 4/6 | 20/24 |
| FP8 plain | 212.23 | -19.0% | 0/120 | 622.22 | 12/12 | 4/6 | 20/24 |
| INT8 hybrid | 214.45 | -18.1% | 0/120 | 600.72 | 12/12 | 6/6 | 20/24 |
| INT8 plain | 214.06 | -18.3% | 0/120 | 599.74 | 12/12 | 6/6 | 20/24 |
| Seal3 hybrid | 213.96 | -18.3% | 0/120 | 606.72 | 10/12 | 6/6 | 22/24 |
| Seal3 plain | 213.83 | -18.4% | 0/120 | 606.60 | 10/12 | 6/6 | 22/24 |
| Seal3 auto + host embeddings | 213.68 | -18.4% | 0/120 | 606.00 | 10/12 | 6/6 | 22/24 |
| FP8 hybrid + Distill22 | 214.09 | -18.3% | 0/120 | 621.98 | 12/12 | 4/6 | 20/24 |

- **Throughput.** Tune28+ reached 246.57 chat tok/s including request overhead versus 202.70 for INT8 hybrid. The four controls ran at 265.11 and 266.05 at the start, 257.16 and 259.80 at the end. Clocks declined over time. The additional 12 prompts pooled at 263.47. Only 10 of the 240 control replies reached 300. None of the other 960 did.
- **Round cost.** Tune28+ delivered 2.084 tokens every 7.956 ms on average. Stock v0.8 produced about 2.27–2.31 per speculative graph replay at roughly 10.6–10.8 ms. Replays are a proxy for rounds. To average 300 at current timing would take 2.387 tokens per round, or 6.947 ms at current yield.
- **Quality.** All 120 short checks and 40 prefix stability sets passed. Seal3 merged adjacent non-overlapping intervals in Python. FP8 missed a tool call. The scoring transplant in the last row was experimental and omitted the richer context features. It changed most chat answers with little speed benefit. We excluded that transplant from the recommended build.
- **Suffix.** Hybrid is DFlash2 plus suffix. Plain in this panel means DFlash2 alone. The first three stock pairs resolved to hybrid even when DFlash2 was requested. We explicitly disabled suffix for pairs 06–08 with `SEPPIA_DFLASH2_SUFFIX=0`. Results use observed modes. Suffix is confounded with launch order.
- **Capacity.** Seal3 auto used host embeddings, 2 GiB host KV parking, dynamic vision and no expert offload. It reported a 512,000-token ceiling. The retrieval probes were at 16K. We did not validate a 512K sequence. All 40 lookups and 38 completed image tests passed. The opening controls exhausted a 192-request policy on the final image. The closing controls had 193 identical entries. All 187 core requests completed in every launch. The public daily build removes the counter.
- **Longer input.** Tune28+ reached 309.02 and 283.66 tok/s on two additional prompts of 541 and 2,205 tokens. Seal3 auto reached 284.26 and 230.93. Outputs across setups were 306–580 tokens despite caps of 1,200 and 5,000. The initial 16K lookup favored FP8 hybrid at 2.189 s versus 2.528 s. Median short-chat first content favored Tune28+ at 46.19 ms versus 50.80 ms. Across this panel peak observed temperature was 73.34 °C.

## STRATA48 · Engine comparison

Two launches per configuration, Tune28+ → [Strata 0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) → Strata → Tune28+. Same UD-IQ4_XS target and 187-request core. This compares two complete setups. It says nothing about Strata-specific GSQ formats or multi-user capacity.

| Metric | Strata | Tune28+ |
|---|---:|---:|
| Chat decode tok/s | 176.80 | 259.34 |
| Python decode tok/s | 391.98 | 645.83 |
| Overall chat tok/s | 149.86 | 244.03 |
| Chat first content median / p95, ms | 187.5 / 193.1 | 47.0 / 48.4 |
| Total chat tokens / wall seconds | 21,678 / 144.65 | 21,742 / 89.10 |
| Peak MiB | 21,363 | 21,005 |
| Python / tools per launch | 5/6 · 3/3 | 6/6 · 3/3 |
| Format / stability per launch | 11/12 · 0/2 | 10/12 · 2/2 |

[Download the 24 launch summaries](results/launches.csv) for SEPPIA54 and STRATA48. Columns include first 48 and additional 12 rates, peak single reply, first-content median and p95 in ms, GPU peaks, request and output-set hashes. Timing for these two panels was reconstructed from per-request rates logged to two decimals.

## PREFIX43 · Faster first content after late edits

Same Tune28+ verifier, with and without the [extra checkpoint](patches/03-prefix43.patch), two passes in opposite orders. Each pass used the same 22 synthetic requests. Times are medians.

| Request type | Pairs | Tune28+ | PREFIX43 | Saved |
|---|---:|---:|---:|---:|
| Late edits at 16K | 8 | 2,474 ms | 646 ms | 73.9% |
| Late edits and return at 28K | 6 | 4,411 ms | 633 ms | 85.6% |
| Changed tool-like text at 10K | 4 | 1,624 ms | 405 ms | 75.1% |
| Append at 16K | 2 | 42 ms | 42 ms | negligible |
| Early edit at 16K | 2 | 2,475 ms | 2,512 ms | slower |
| Cold visit at 28K | 2 | 4,381 ms | 4,444 ms | slower |

The edit-heavy sequence excluding warmups took 89.55 → 45.50 seconds across passes. Fresh long prompts cost 1.5% more in aggregate. All 44 paired answer hashes, lengths and finish reasons matched, with 36/36 exact checks per build. [All 88 measurements](results/prefix.csv) include prompt and cached tokens. The [original WSL screen](checkpoint-benchmark.md) had its own 266 W setup and a different suite.

## How to read the numbers

- The [client](tools/bench.py) sends two warmups, 48 sampled chats, six greedy Python tasks, 12 exact-format and six short-answer checks, three mock tool requests, two interleaved prefix sets and 12 additional sampled chats, with resets. The [prompts and test assertions](tools/prompts.py) are synthetic. The full suite adds six longer, retrieval and image probes. The transfer rate covers just the named workload.
- Chat uses temperatures 0.6, 0.8 and 1.0, top-k 20, top-p 0.95, cap 512, no reasoning. Seeds start at 90214, 98749, 231217 and 446701 plus prompt index within each group. Python uses temperature zero and a 512-token cap. The client records the serialized request SHA-256 and answer SHA-256.
- **Decode** is the sum of completion tokens after the first per request divided by total time from first to last content delta. **Overall** uses all completion tokens over total HTTP time. **First content** starts before the loopback request. These exclude model startup. Event batching affects client timing. We pool by time across launches, never average peak speeds.
- The client checks exact strings and tool arguments without invoking a tool. Stability compares two 96-token outputs and three shorter prefixes with unrelated turns between requests. Python speed includes unsuccessful answers. We graded Python separately in a disposable, network-isolated CPU sandbox with resource limits against the supplied assertions. Local comparison only compares complete answer-set hashes. Different text needs fresh grading.
- Repeated prompts are repeated measurements. No blind human preference evaluation or general quality equivalence is claimed. A passing short test cannot establish correctness on your application. Run `python3 tools/verify_results.py` to verify the manifest, request schedules, pooled rates and paired prefix results offline.
