# Eight concurrent 128K histories across two RTX 3090 systems

December 26, 2026. We asked whether a faster host connection would make larger speculative batches worthwhile on one 24 GiB card. The 32-row variant came within 0.74% of the 16-row build on the faster system. Each cell represents one run. This is too close to rank reliably.

| Warm aggregate output tok/s | Founders Edition, 310 W | ASUS Turbo, 275 W | Change |
|---|---:|---:|---:|
| 16 rows, adaptive allocation | 286.02 | 425.09 | +48.6% |
| 16 rows with profiling | 278.35 | 417.30 | +49.9% |
| 32 rows, attention groups ≤16 | 259.36 | 421.94 | +62.7% |

## Measurements

We used byte-identical executables for each pair, with identical model and drafter files. The Threadripper 1950X system used PCIe 3.0 ×16 and DDR4. The Ryzen 9 9950X used PCIe 4.0 ×16 and DDR5. Card variants, power limits, hardware configuration, OS builds and local request transport also differed. The percentage changes compare complete systems. We did not isolate the effect of RAM, PCIe or power.

The profiled builds sampled every fourth restored target step. For 16-row samples (19 and 23 respectively), the estimated logical KV payload per step averaged 169 and 167 MB. Mapped copy time fell from 12.93 to 6.30 ms, equivalent to 13.07 and 26.48 GB/s. This estimate uses page counts × 17,408 bytes divided by measured copy time. A hardware bus counter would measure different traffic. Target time averaged 29.79 and 21.46 ms, including the copy. The expert stage also changed from 6.65 to 4.40 ms. Intervals can overlap.

| 16-row workload | FE first text | ASUS first text | FE tok/s | ASUS tok/s |
|---|---:|---:|---:|---:|
| Initial load, median | 90.22 s | 78.29 s | — | — |
| Cached recall | 329 ms | 210 ms | 259.45 | 381.22 |
| Corrected fact | 751 ms | 421 ms | 169.38 | 280.64 |
| New edit | 886 ms | 516 ms | 280.17 | 417.16 |
| Repeated edit | 275 ms | 181 ms | 401.85 | 553.41 |

The four warm waves produced 1,520 tokens in 5.31437 and 3.57575 seconds. Group wall time includes prompt processing and first text, excluding the initial fill and cooldowns. The per-worker mean uses each client's elapsed time. Equal shares of aggregate throughput are 35.75 and 53.14 tok/s. The eight output intervals overlapped in every warm wave, with at least 252 ms of simultaneous streaming in the ASUS 16-row run. All 32 warm requests reused their prefixes. Two hosts each ran one card independently.

Each configuration passed 40/40 exact long checks. Short mock calls and edits passed 16/16. Short code structure checks fell from 7/8 to 6/8. All three ASUS builds returned identical answers to each other, with three code outputs differing from the FE reference. One changed and passed, one failed on both, and one newly failed. The tests retained hashes, so the specific coding error remains undiagnosed. We cannot claim equal general quality. Short edits alone exceeded 1,000 tok/s on the ASUS at roughly 288 input tokens per client.

## Research configuration and credit

Built on [Sfumato AI's Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) with Qwen4-35B-A3B UD-IQ4_XS and hybrid DFlash2. See [model, drafter and upstream credits](README.md#upstream-credits-and-our-changes). [HorizonKV](https://github.com/ashhart/HKV) informed the investigation. These measurements use a modified Seppia resident cache backed by host RAM with disk KV disabled. They do not benchmark HorizonKV itself.

Our experimental changes include host checkpoints for target and draft state, packed restored prompt work, adaptive row allocation and bounded attention groups. CUDA 13.2, SM86, graphs disabled, INT8 KV, dense and drafter settings, host embeddings, 2,048-token prefill chunks, seven draft positions, eight slots, 1,048,576 logical positions, 139,264 resident positions, eight host endpoints and one reserved device checkpoint. Each synthetic history used 130,558 initial tokens within a 131,072 budget. Greedy long requests used seed 8110 plus worker index. Short requests were unseeded. No generated code or mock actions ran.

Research binary SHA-256 values are listed below for matching archived runs. These experimental patches are outside the [stock and queued launchers](SWARM.md). The launchers alone cannot reproduce these rows.

| Build | SHA-256 |
|---|---|
| 16 | `8d458e69c0b2a6bd6c0bddf5da6031d9f17450378e166528d07428ded3569088` |
| Profile | `40ef3228ac94567b5d92d621f77c2bdd65f21ff1318a9e897007389708cc0a66` |
| 32 | `03dce9c702ba35b129fedffd6e8c94aad1038f4571824725d97d79e5afe50ad3` |
