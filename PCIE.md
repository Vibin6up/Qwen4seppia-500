# Eight concurrent 128K histories across two RTX 3090 systems

December 26, 2026. We asked whether a faster host connection would make larger speculative batches worthwhile on one 24 GiB card. The 32-row variant came within 0.74% of the 16-row build on the faster system. Each cell represents one run. This is too close to rank reliably.

| Warm aggregate output tok/s | Founders Edition, 310 W | ASUS Turbo, 275 W | Change |
|---|---:|---:|---:|
| 16 rows, adaptive allocation | 286.02 | 425.09 | +48.6% |
| 16 rows with profiling | 278.35 | 417.30 | +49.9% |
| 32 rows, attention groups ≤16 | 259.36 | 421.94 | +62.7% |

## Measurements

We used byte-identical executables for each pair, with identical model and drafter files. The Threadripper 1950X system used PCIe 3.0 ×16 and DDR4. The Ryzen 9 9950X used PCIe 4.0 ×16 and DDR5. Card variants, power limits, hardware configuration, OS builds and local request transport also differed. The archived short coding counters also show different expert placement. The 16-row Founders Edition run held 224,919,552 bytes of experts outside VRAM, while the ASUS 275 W run held all experts on the GPU. The percentage changes compare complete systems. We did not isolate the effect of RAM, PCIe or power.

The profiled builds sampled every fourth restored target step. For 16-row samples (19 and 23 respectively), the estimated logical KV payload per step averaged 169 and 167 MB. Mapped copy time fell from 12.93 to 6.30 ms, equivalent to 13.07 and 26.48 GB/s. This estimate uses page counts × 17,408 bytes divided by measured copy time. A hardware bus counter would measure different traffic. Target time averaged 29.79 and 21.46 ms, including the copy. The expert stage also changed from 6.65 to 4.40 ms. Intervals can overlap.

| 16-row workload | FE first text | ASUS first text | FE tok/s | ASUS tok/s |
|---|---:|---:|---:|---:|
| Initial load, median | 90.22 s | 78.29 s | — | — |
| Cached recall | 329 ms | 210 ms | 259.45 | 381.22 |
| Corrected fact | 751 ms | 421 ms | 169.38 | 280.64 |
| New edit | 886 ms | 516 ms | 280.17 | 417.16 |
| Repeated edit | 275 ms | 181 ms | 401.85 | 553.41 |

The four warm waves produced 1,520 tokens in 5.31437 and 3.57575 seconds. Group wall time includes prompt processing and first text, excluding the initial fill and cooldowns. The per-worker mean uses each client's elapsed time. Equal shares of aggregate throughput are 35.75 and 53.14 tok/s. The eight output intervals overlapped in every warm wave, with at least 252 ms of simultaneous streaming in the ASUS 16-row run. All 32 warm requests reused their prefixes. Two hosts each ran one card independently.

Each configuration passed 40/40 exact long checks. Short mock calls and edits passed 16/16. Short code structure checks fell from 7/8 to 6/8. All three ASUS builds returned identical answers to each other, with three code outputs differing from the FE reference. One changed and passed, one failed on both, and one newly failed. The original runs retained hashes only. A later test reproduced the FE failure below. We cannot claim equal general quality. Short edits alone exceeded 1,000 tok/s on the ASUS at roughly 288 input tokens per client.

## What changed at 300 W on the ASUS

We ran the same eight histories again on December 26, 2026. Only the first row uses the earlier 275 W limit. Each row is one trial. All passed 40/40 long-history checks, including 32/32 restored warm requests in four waves with eight clients overlapping in each. The mean worker rate uses individual request clocks.

| Trial | Resident positions | Warm aggregate tok/s | Mean worker tok/s | Initial median first text | Short code |
|---|---:|---:|---:|---:|---:|
| 275 W reference | 139,264 | 425.09 | 54.13 | 78.29 s | 6/8 |
| 300 W control | 139,264 | 426.91 | 54.76 | 73.40 s | 8/8 |
| Larger cache, some experts in RAM | 167,936 | 407.24 | 51.39 | 78.33 s | 7/8 |
| Reverse short prompt slices | 139,264 | 396.36 | 50.37 | 74.85 s | 8/8 |
| 24 rows, attention groups ≤16 | 139,264 | 428.36 | 54.19 | 74.37 s | 8/8 |
| Larger cache, all experts on GPU | 145,408 | 410.92 | 52.22 | 74.52 s | 8/8 |

The control gained 0.43% in warm throughput over 275 W. With 24 rows the model made 98 restored target calls versus 107 for the control. It split attention on 56 calls and never exceeded 16 rows per group. The difference across all four waves was only 12 ms. Individual tasks moved in opposite directions.

| Warm task | 16 rows at 300 W, tok/s | 24 rows at 300 W, tok/s |
|---|---:|---:|
| Cached recall | 383.04 | 346.84 |
| Corrected fact | 280.19 | 251.28 |
| New edit | 419.16 | 443.11 |
| Repeated edit | 557.48 | 598.57 |

The 300 W control reached 1,125.58 tok/s on the separate **short** edit wave. None of these trials sustained 1,000 tok/s across long-history follow-ups.

### Why short code scores moved

All runs passed the other 16 short checks. The 167,936-position run moved 264,110,080 bytes of expert weights off GPU. Despite the different host, all eight short code response hashes and per-worker speculative round counts matched the Founders Edition reference. The failing response at zero-based index 2 stopped normally, but the Python parser reported a syntax error on line 14 after removing Markdown fences. The two 275 W failures at indices 2 and 6 have different hashes and no saved parse diagnostics.

All four runs with GPU-resident experts at 300 W matched each other on all eight code hashes and speculative round counts. All short code requests started with zero cached tokens. Expert placement affects the draft policy. The 275 W and 300 W controls produced different code with all experts on the GPU, so placement alone cannot explain all observations. We cannot attribute the improvement to wattage. The code grader checks the function structure, name, docstring and presence of a return. It does not execute the function. These results do not establish general quality parity.

The matched 145,408-position cache raised the final reported resident hit rate from 89.60% to 90.17%, yet warm throughput fell 3.75%. Its trace had 64 steps with batch speculation disabled, compared with zero for the control. This complicates attributing the speed difference to cache size alone.

The 300 W cache trials used the 16-row binary. Additional experimental executable SHA-256 values follow.

| Build | SHA-256 |
|---|---|
| Reverse short slices | `0b9633ea9c92f4f6095441f397ce78f32ba9c0c32b0ec7512cae68ff5d6f372f` |
| 24 rows | `9e0bc88f25bf59db19346fd35379480d665274ada6cd5794ea9bc0b0c85d9d14` |

## Scheduling at 300 W

We compared two scheduling changes on the ASUS with the same 139,264-position resident window, GPU-resident experts and a maximum of 16 rows per attention group. The two fixed-width controls come from the prior batch. Each configuration ran once, so small differences need a repeat.

| Verification policy | Warm aggregate tok/s | Mean worker tok/s | Recall | Correction | New edit | Repeated edit |
|---|---:|---:|---:|---:|---:|---:|
| 16 rows | 426.91 | 54.76 | 383.04 | 280.19 | 419.16 | 557.48 |
| 24 rows | 428.36 | 54.19 | 346.84 | 251.28 | 443.11 | 598.57 |
| 16 to 24 rows | 428.59 | 54.61 | 368.89 | 270.23 | 426.32 | 577.72 |

Dynamic width kept the 16-row cap until every active worker had generated at least 24 tokens. It then allowed 24 rows, while keeping each attention group at 16 or fewer. It used the higher cap on 34 of 93 steps, all during edits, and filled all 24 rows on 30 of those steps. Its four warm waves took 3.5465 seconds versus 3.5484 for fixed 24 rows. **That 1.9 ms gap is effectively a tie.** Fixed 16 rows remained fastest on recall and corrections. Fixed 24 rows led on both edit tasks.

**Excluded attempt.** A separate 24-row build shortened the pause before retrying speculative decoding from 32 to four steps. It passed 24/24 short checks and 31/32 attempted long checks. One new edit failed exact matching and stopped the test before the repeated edit. Across 41 measured speculative rounds, six fell below the speed threshold. None were consecutive. The policy requires four in a row. We verified the trigger offline with synthetic timing. Its effect on live speed remains unknown, and we cannot attribute the edit failure to the shorter pause.

All rates in the table are output tokens per second including first text. All three completed configurations passed 40/40 long and 24/24 short checks. The long workload uses eight distinct synthetic histories. It tests recall, corrections and structured edits. The short coding checks only evaluate structure.

Experimental executable SHA-256 values follow.

| Build | SHA-256 |
|---|---|
| 24 rows, shorter pause | `ac0e6666ff9892ed18b2645f492afd1a612567d289bf912e837c8ce03599b895` |
| 16 to 24 rows | `c11897b4bca08d1ebbb29ab471b1f6cdef14e4709c8efe89fcb653eaeba0cda2` |

## Research configuration and credit

Built on [Sfumato AI's Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) with Qwen4-35B-A3B UD-IQ4_XS and hybrid DFlash2. See [model, drafter and upstream credits](README.md#upstream-credits-and-our-changes). [HorizonKV](https://github.com/ashhart/HKV) informed the investigation. These measurements use a modified Seppia resident cache backed by host RAM with disk KV disabled. They do not benchmark HorizonKV itself.

Our experimental changes include host checkpoints for target and draft state, packed restored prompt work, adaptive row allocation and bounded attention groups. CUDA 13.2, SM86, graphs disabled, INT8 KV, dense and drafter settings, host embeddings, 2,048-token prefill chunks, seven draft positions, eight slots, 1,048,576 logical positions, 139,264 resident positions unless specified, eight host endpoints and one reserved device checkpoint. Each synthetic history used 130,558 initial tokens within a 131,072 budget. Greedy long requests used seed 8110 plus worker index. Short requests were unseeded. No generated code or mock actions ran.

Research binary SHA-256 values are listed below for matching archived runs. These experimental patches are outside the [stock and queued launchers](SWARM.md). The launchers alone cannot reproduce these rows.

| Build | SHA-256 |
|---|---|
| 16 | `8d458e69c0b2a6bd6c0bddf5da6031d9f17450378e166528d07428ded3569088` |
| Profile | `40ef3228ac94567b5d92d621f77c2bdd65f21ff1318a9e897007389708cc0a66` |
| 32 | `03dce9c702ba35b129fedffd6e8c94aad1038f4571824725d97d79e5afe50ad3` |
