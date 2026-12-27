# Active agents on a 275 W RTX 3090

For the **275 W Lane134 experiments**, use the [build and replay guide](LANE134.md) and [nine-profile scorecard](SCORECARD.md).

December 27, 2026 · ASUS Turbo RTX 3090 24 GiB · PCIe 4.0 ×16 · Ryzen 9 9950X · DDR5

We measured the time to work with an existing conversation and the cost of reading it for the first time. Each active client used a separate synthetic audit log. The four- and eight-agent measurements include simultaneous generation by every worker on each warm request. The initial histories loaded in staggered order.

## Direct edit instructions and a larger shared pool

We repeated the 1M test with one change to the edit request. The original wording included numbered line labels that the model sometimes copied. The revised request names the assignment, specifies the tuple and JSON field order and asks for exactly one newline without headings. We kept the same expected bytes and grader. No postprocessing. The new instruction was 14 tokens shorter. That change and run-to-run variability limit what we can infer about the cause.

| Trial | Agents × budget | Initial tokens each | Cold wall (s) | Warm tokens | Warm wall (s) | Mean worker tok/s | Aggregate tok/s | Median first text | Exact long | Short checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LABEL149 | 1 × 1M | 1,048,076 | 387.50 | 190 | 1.105748 | 176.95 | 171.83 | 90.19 ms | 5/5 | 3/3 |
| PAIR150 | 2 × 1M | 1,048,076 | 760.46 | 380 | 1.733675 | 115.15 | 219.19 | 142.01 ms | 10/10 | 6/6 |
| QUAD151 | 4 × 512K | 523,788 | 489.12 | 760 | 2.538026 | 77.31 | 299.45 | 220.50 ms | 20/20 | 11/12 |

| Warm aggregate tok/s | Recall | Correction | New edit | Repeated edit |
|---|---:|---:|---:|---:|
| LABEL149 | 110.43 | 91.91 | 198.32 | 263.66 |
| PAIR150 | 161.86 | 140.50 | 223.61 | 308.38 |
| QUAD151 | 232.24 | 197.11 | 306.76 | 398.98 |

The first six measured prompts and responses matched SOLO148 byte for byte. LABEL149 then produced the two requested lines and repeated the edit correctly. The original failed run is preserved below. In PAIR150, the first agent matched all eight LABEL149 responses. Both streams overlapped on all four warm tasks and all eight follow-ups reused their prefixes. Initial loading remained staggered.

The solo trial retained a shared 1,048,576-token pool. For the larger trials we set `--ctx 2097152` and a separate API limit of `--max-model-len 1048576` for two agents or `--max-model-len 524288` for four. Four server slots remained available. Each history stayed within the model's declared limit. The INT8 host mirror requires 21.25 GiB at full capacity and the device index about 640 MiB. All experts stayed in VRAM. The inputs remain highly repetitive and the checks cover short responses. These results do not measure general long-context coding accuracy.

QUAD151 restored 16/16 warm checkpoints. All four clients streamed together on each warm task. All 12 short responses matched FOUR145 byte for byte, including worker 3’s invalid Python. Measured warm rates were 113.13 and 117.16 tok/s for the pair and 76.92, 76.36, 77.70 and 78.26 tok/s for the quartet. Minimum sampled free VRAM was 903 MiB in both larger runs. The lowest sampled available system RAM was 15.02 GiB. No disk KV was used.

## Original numbered instruction

| Run | Active × budget | Initial tokens each | Cold group (s) | Warm output tokens | Warm group time (s) | Aggregate tok/s | Long exact | Short checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SOLO146 | 1 × 256K | 261,644 | 39.50 | 190 | 0.760616 | 249.80 | 5/5 | 3/3 |
| SOLO147 | 1 × 512K | 523,788 | 120.82 | 190 | 0.824209 | 230.52 | 5/5 | 3/3 |
| SOLO148 | 1 × 1M | 1,048,076 | 388.90 | — | — | — | 3/4 attempted | 3/3 |
| FOUR145 | 4 × 256K | 261,644 | 162.49 | 760 | 2.125079 | 357.63 | 20/20 | 11/12 |
| CACHE134 | 8 × 128K | 130,558 | 137.58 | 1,520 | 3.543875 | 428.91 | 40/40 | 24/24 |

Cold time includes the initial recall response for every client and excludes server startup. Warm time sums four group durations and excludes cooling pauses. Rates use unrounded times. Group timing starts before the client threads launch and ends after they finish. Mean worker speed in the [README](README.md) averages individual output tokens divided by each worker’s own total request time, including the wait for first text.

## Warm throughput by task

| Active × budget | Cached recall | Correction | New edit | Repeated edit | Median first text across all warm requests |
|---|---:|---:|---:|---:|---:|
| 1 × 256K | 178.84 | 149.88 | 267.09 | 354.19 | 56.53 ms |
| 1 × 512K | 168.87 | 114.19 | 257.95 | 361.01 | 69.28 ms |
| 1 × 1M | 107.59 | 91.12 | 200.68 (failed) | — | — |
| 4 × 256K | 269.15 | 219.12 | 371.49 | 501.95 | 183.24 ms |
| 8 × 128K | 376.82 | 271.24 | 423.87 | 575.80 | 318.02 ms |

**Why the 1M row is incomplete.** The agent passed cold recall, cached recall and correction. Cached recall reused 1,048,064 tokens and delivered first text in 59 ms. The edit reused 1,048,128 tokens. It emitted 81 tokens, adding “Line 1:” and “Line 2:” on separate lines with a blank line between sections. We reconstructed this variant from the expected tuple and JSON and matched the recorded SHA-256 digest exactly. All values were present, but the five-line output failed the two-line requirement. The runner stopped there. We kept the failed rate for diagnostics and excluded this run from the four-task comparison.

Values are aggregate output tok/s. In complete runs each worker produced 24, 24, 71 and 71 tokens in order. We required at most 256 uncached input tokens on each follow-up and exact final text. Recall tests three codes placed near the beginning, middle and end. The correction changes one code and reorders the response. The edit uses the new values in a Python tuple and mock JSON. The repeated edit uses the same input again. Prior turns contain an acknowledgement in place of the earlier answers.

These are narrow synthetic checks with repetitive input and short outputs. Success does not establish general coding accuracy, retrieval quality across arbitrary documents or sustained throughput on long answers. Worker 3’s short Python output in FOUR145 failed parsing. Short tasks also included mock tool arguments and a short edit. No generated code or tool action ran. The eight-agent build repeated at 427.83 aggregate tok/s with all 64 checks passing. Small differences between runs can reflect timing variation. The eight-agent comparison changes both client count and input length.

## Build and retrieval

We built on [Sfumato AI’s Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5). Thanks to [Ash’s HorizonKV](https://github.com/ashhart/HKV) for the research direction. These runs use Seppia’s resident KV path and our experimental changes. They contain no HKV code. See [model and drafter credits](README.md#upstream-credits-and-our-changes) and [the earlier builds](PCIE.md).

- Qwen4-35B-A3B UD-IQ4_XS with hybrid DFlash2, seven draft positions, multi-slot speculation, CUDA graphs off, vision off, INT8 KV, dense and drafter settings, host embeddings and 2,048-token prefill chunks. All model experts fit in VRAM.
- The original pool holds 1,048,576 logical positions. It uses 139,264 resident positions, a host RAM mirror and no disk KV. The solo measurements used one active client on the same four-slot server configuration as FOUR145. CACHE134 used eight slots. One device checkpoint was reserved with one host endpoint per slot.
- The experimental build restores target and draft state, verifies up to 16 rows on the restored path and prefetches pages using the first verification row. Executable SHA-256 `94f831e392cc8250e0c22ec33d07cccf86f84d7da29a2fd30532d77c7c3474fc`. Use the [Lane134 launcher](tools/lane134.py) with the [source patch](patches/lane134.patch) for these measurements. The [310 W launchers](SWARM.md) cover different builds.

## What fits in RAM?

During SOLO148 the lowest sampled host memory available was 27.05 GiB and at least 1,343 MiB of VRAM was free at the sampled times. The model metadata and the SOLO148 server specify **1,048,576 positions**. PAIR150 and QUAD151 use independent histories in a larger shared pool. Our INT8 mirror uses ten attention layers with two KV heads each. Per head it stores 256 key bytes, 256 value bytes and 32 bytes of scales. That gives 10,880 bytes per token, or **10.625 GiB per 1,048,576 positions**. The GPU also keeps a growing index, about 320 MiB at that size, in addition to its resident window.

On this host, Linux exposed 58.71 GiB. Seppia’s default Linux pinned-memory ceiling was about 44.03 GiB. The per-layer embedding table and drafter account for about 10.73 and 0.125 GiB respectively. Even if every remaining pinned byte were available to the mirror, that would buy at most about **3.27 million total positions** in 8,192-token slabs. Allowing 2 GiB for other pinned allocations gives about 3.07 million. These are storage estimates across all agents. They assume sufficient VRAM, unchanged cache layout and available host memory. The later single-agent trials below test positions beyond this declared length.

For the calculation see Seppia v0.8.5’s [host pin limit](https://github.com/sfumato-ai/seppia/blob/v0.8.5/include/seppia/types.h), [planning rules](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/gpu/memory_plan.cpp), [INT8 storage](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/kernels/attn/gqa_qsa.h) and [Qwen4 index layout](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/models/qwen4/arch.h).

## Regenerate the inputs offline

For the direct instruction trials use the following commands. Omit `--direct-edit` for the original numbered wording. This switch affects only the final user message of the edit task. Use A for the solo trial, A–B for the pair and A–D for the four-client run.

```bash
python3 tools/four_clients.py A edit --layout solo1m --direct-edit
python3 tools/four_clients.py B edit --layout pair1m --direct-edit
python3 tools/four_clients.py D edit --layout quad512 --direct-edit
```

Use Python 3. The default output contains hashes. Add `--body` for the complete request JSON. The commands do not send requests.

```bash
python3 tools/four_clients.py A read --layout solo256
python3 tools/four_clients.py A correct --layout solo512
python3 tools/four_clients.py A edit --layout solo1m
python3 -m unittest discover -s tools -p test_four_clients.py
```

Use the tasks `read`, `read`, `correct`, `edit`, `edit` in order. Solo layouts use 17,039, 33,423 and 66,191 filler rows. Client A in the four-agent layout supplies the 256K control. For multiple agents use `four` with A–D or `eight` with A–H. These older layouts retain their original request defaults. The active-agent tests used reasoning effort `off`, temperature zero, seed 8110 plus zero-based worker index and up to 192 output tokens. One mock tool warmup and three short tasks preceded the cold load. All short requests were unseeded.

## Single-agent extrapolation

SOLO152 and SOLO153B used one active stream and the direct edit wording from LABEL149. The model, seed, targets and byte comparisons stayed fixed. We increased filler to 129,860 and 191,541 rows and set both `--ctx` and `--max-model-len` to 2,097,152 or 3,145,728. No position scaling or model edits. Keep 139,264 resident KV positions, one device checkpoint, four pool slots, hybrid DFlash2 cap 7, 2,048-token prefill chunks and the INT8 host mirror. All experts stayed on the GPU.

| Trial | Cold wall (s) | Warm wall (s) | Worker tok/s | Wall tok/s | Median first text | Recall | Correction | Edit | Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SOLO152 | 1207.23 | 1.210413 | 166.16 | 156.97 | 140.01 ms | 118.00 | 70.97 | 180.42 | 257.89 |
| SOLO153B | 2954.59 | 1.959859 | 105.86 | 96.95 | 216.45 ms | 55.89 | 52.32 | 110.42 | 165.58 |

The last four columns are wall tok/s. The worker clock starts after constructing the request. The wall clock includes request construction and streaming. Each run returned 190 tokens across the four warm tasks and matched all five long targets and three short controls. A single run on a repetitive log is a narrow check. Real coding, long output and diverse documents remain untested at these lengths.

SOLO153 stopped before loading when the planner chose two neural slots and 112 verification rows instead of four and 128. SOLO153B checked the exact new layout and allowed 55 minutes for the cold reply. This layout change complicates comparisons by length. The 3M mirror requires 31.875 GiB of host memory plus an estimated 960 MiB device index. Minimum available system RAM was 17,560 MiB at 2M and 8,508 MiB at 3M. VRAM minima were 903 and 349 MiB. Across both runs, core, hotspot and hottest memory chip peaked at 68, 82 and 78 °C. One software thermal flag was sampled at 2M. NVIDIA reported zero accumulated thermal slowdown at each handback.

Generate the synthetic messages or add `--body` for an offline request body. The generator sends nothing.

```bash
python3 tools/four_clients.py A edit --layout solo2m --direct-edit
python3 tools/four_clients.py A edit --layout solo3m --direct-edit
```

## Forecasting KV pages

[grdi1’s expert forecasting work](https://github.com/grdi1/moe-expert-forecast) inspired an offline cache experiment. Their [measurements](https://github.com/grdi1/moe-expert-forecast/blob/main/docs/RESULTS.md) concern expert weights moving from host memory. Our experts already fit on device, so we tried predicting KV demand instead. We used no pretrained forecaster or upstream engine changes.

Across 945 eligible eight-agent layer calls, we ranked up to 128 absent pages requested by the preceding layer. The baseline used a fixed hash order. We added votes from earlier layers of the same step and two decayed scores from prior calls to the same layer. The [CPU replay](tools/page_forecast.py) takes a local numeric CACHE131 engine trace. Raw traces are excluded. See [aggregate results](page-forecast.csv).

| Policy | Useful / staged | Precision | Eligible misses covered |
|---|---:|---:|---:|
| Previous layer only | 19,971 / 120,933 | 16.51% | 2.61% |
| Layer votes and two decays | 32,452 / 120,933 | 26.83% | 4.25% |
| Require three agreeing layers | 28,068 / 86,549 | 32.43% | 3.67% |

Recorded cache maps remain fixed. The replay cannot measure feedback from evictions or actual overlap. At average traced copy cost the 12,481 extra correct predictions could hide about 8 ms before ranking costs. Reaching 1,000 tok/s on the eight-agent warm test requires saving about 2,024 ms. Prioritize the prompt tail and batched generation alongside traffic reduction.

### Untested layouts

A shared 3,145,728-position pool could be split into four 786,432-position histories or eight 393,216-position histories. A power curve between neighboring single-client cold measurements multiplied by worker count gives roughly 16 and 10 minutes to fill them respectively. These are planning estimates. Check slot capacity and checkpoint reuse before drawing any concurrency conclusions.
