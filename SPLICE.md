# Eight workers on one RTX 3090 · December 28, 2026

Experimental, unmerged. These tests run on synthetic inputs with a 310 W RTX 3090 Founders Edition. No model training, model service changes or execution of generated text. The ideas came from [NeuralSplice](https://github.com/joshuaswarren/neuralsplice/releases/tag/v1.1.0), including its [speculative prefix scheduler](https://github.com/joshuaswarren/neuralsplice/blob/3cf35b7526cbc43489611965587bf49a8ccef7da/layer-splice/native/splice-core/src/prefix_scheduler.zig). The implementation uses Seppia's own verifier and RAM checkpoints.

## Two independent decoder tests

Use [SM86](SM86.md) at base 32b432eefcb8eef9e13f6a284d8eedb5e0653107. From its 32-row pool and name-control artifacts, build a disposable executable with CUDA 13.5 on Linux. This replaces one host object for the experiment. The production executable and weights are unchanged.

```bash
python3 -B tools/splice_schedule.py "$b" "$r/names" "$r/pool" "$r/splice"
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

Point the isolated FE launcher at `$r/splice/controls` for each of the first two fresh servers. Follow the FE plan validation and safety requirements in SM86. Keep the eight-worker profile, IQ4_XS, DFlash2 hybrid, 8,704 resident pages, all experts on device and graphs off. Run the original FE eight-worker panel with four-second pauses. Require all 64 scored responses to pass. The single warmup is excluded. For total time and first-content timing, run `python3 -B tools/splice_metrics.py path/to/rates.jsonl` on each complete result. This checks only the four overlapping warm waves. Keep the separate full score, including errors on short tasks.

- **COST8** leaves `SPLICE_HISTORY` unset. On restored histories of at least 65,536 tokens, Lane134 limits verification to 16 rows even with a 32-row planner. Compare the original plan with the lane redistribution using the sum of expected output tokens divided by the policy estimate of padded batch cost. Retain the original when redistribution lowers this estimate. The original minimum row rule still applies.
- **ADAPT8** sets `SPLICE_HISTORY=1` for this server only. Disable the cost veto. After five effective trials in the request's decaying counter, weight observed acceptance at 70% on the first draft step and 25% on deeper steps. Keep the existing 50% before this. These are pilot settings. Preserve the target verifier, fairness term and original minimum row rule.

Use the earlier NAME160A2 run as a historical reference, with BASE174 as another observation of ordinary variation. Neither is a contemporaneous randomized control. One pass cannot resolve small gains. A first-content interval starts at the first worker request and ends when any worker receives text. It includes queueing, restoration, residual prefill, first generation and streaming. Subtracting those intervals from total wall time does not isolate GPU kernel time.

## Two independent client tests

Use a fresh **unmodified** FE pool/base server per test. Check stats and hardware throughout. From the tools directory call `splice_sessions.run(arm,8,check)` with a callback that validates the live FE stats. Use an empty writable evidence directory as the working directory. Keep the exact synthetic fixtures, seeds and 22-second pauses in the script. The comparison order is ABBA. Distinct seeds avoid reusing the preceding test's identical cached inputs, but make this a comparison across similar inputs rather than a paired identical-input trial.

- **auto8** groups only current synthetic requests with identical first messages and scope under a fixed model, adapter, template, tokenizer and engine. Prime once with the known OK boundary, wait for the reply, then submit the exact original messages in parallel. Time includes priming. A singleton never waits for future arrivals. Changed files need new snapshots. Compare against ordinary concurrent caching. Check the answer and the corrected private value for each branch and stop on a foreign marker or a missed primed prefix. For a manual check, compare seed 6912 with [HIST8](COOPERATION.md).
- **park8** uses eight distinct shorter documents, interrupts them with four one-off requests and then corrects all eight. The existing host bank has eight endpoints. Compare caching all requests with declining cache admission for one-offs when the client has eight parked histories. Reopen admission at four. Only the high threshold is exercised live. Check the lower threshold offline. Count a nearly full hit at 95% of input tokens. Cache counts do not identify which memory tier served a hit. This tests a client policy with known one-off requests, not automatic prediction of future reuse.

## Decoder results

| Eight independent 128K windows | Cold group s | Warm aggregate tok/s | Mean worker tok/s | Warm first content p50 / p95 ms | Full score |
|---|---:|---:|---:|---:|---:|
| NAME160A2 reference | 154.634 | 289.90 | 37.31 | 497.9 / 869.9 | 62/64 |
| COST8 | 154.407 | 288.45 | 37.03 | 508.2 / 889.6 | 62/64 |
| ADAPT8 | 154.540 | 288.02 | 37.08 | 493.2 / 869.8 | 62/64 |

Both trials reproduced all baseline answer hashes including two Python syntax failures. Tools and short edits passed 8/8 each. Coding passed 6/8. All 40 long checks passed for each run. Neither trial qualifies. COST8 peaked at 62°C core, 73°C hotspot and 92°C on the hottest memory chip. ADAPT8 reached 64°C, 75°C and 94°C respectively.

COST8 rejected 31 redistributions in 94 decisions. No proposed redistribution crossed into a larger padded verification bucket. The suspected source of extra work did not occur in this run. ADAPT8 applied the adaptive weighting to 629 candidate selections in 98 decisions. That count includes provisional selections before fallback. No upward bucket crossing occurred there either.

The four warm groups generated 1,520 total tokens. COST8 spent 2.171 of 5.269 s between the first worker request and first content in each group, summed over the four groups. Even subtracting that entire interval leaves 3.099 s, versus a total budget of 1.520 s for 1,000 tok/s. This arithmetic holds the rest of the timeline fixed. It is not a forecast. Further experiments should time both pre-first-content and post-first-content work separately.

## Shared 32K reference results

| Method | First eight replies, seconds | Subsequent corrections, seconds | First wave cache hits | Verified answers |
|---|---|---|---:|---:|
| Ordinary | 35.160, 33.283 | 0.718, 24.973 | 0/16 | 32/32 |
| Automatic shared turn included | 5.751, 4.974 | 0.741, 0.711 | 16/16 | 32/32 |

The mean first wave took **5.362 s versus 34.222 s**, a 6.38× ratio for this shared workload. Both comparisons favored priming. A separate miss on six ordinary corrections inflated the overall time for that arm. Exclude that anomaly from the first-wave comparison and retain it in the table. All 16 automatic corrections reused their prefix. Seed 6912 reproduced the prompt and reply fingerprints of all 16 manually primed HIST8 branches and corrections. The gain comes from sharing a reference before fan-out. It cannot be applied to generation speed or to eight unrelated histories. Auto grouping here requires a batch already in hand and an explicitly shareable first exchange. The missing production work includes real authorization checks, cache lifecycle management and safe fallback for arbitrary prompts.

Audit each client run offline with `python3 -B tools/splice_replay.py ARM path/to/sessions.jsonl`. It checks ordered trial coverage, worker identity, synthetic prompt hashes, independently calculated answers, first-turn and correction boundaries, timing and cache hits. Keep all raw records local.

## Checkpoint pressure results

| Admission policy | Correction wall seconds | Corrections with ≥95% of prompt reused | Total timed seconds over two trials | Verified answers |
|---|---|---|---:|---:|
| Cache all | 4.934, 4.956 | 8/16 | 37.517 | 40/40 |
| Skip known one-offs under pressure | 1.779, 1.773 | 14/16 | 30.686 | 40/40 |

Mean time to complete the eight corrections fell from 4.945 s to 1.776 s, a **2.78× speedup** for that phase. Total timed work including initial loads and the interruptions fell 18.2%. One returning worker still missed per protected trial. Its identity differed across runs. The data does not attribute those misses to any specific replacement mechanism. The ordinary and protected conditions had different synthetic seeds and no forced flush between trials. Treat these as two observations per condition. AUTO8 and PARK8 peaked at 90°C and 84°C respectively on the hottest chip.

## Recommendation

Keep the reference decoder. For a future pilot prioritize automatic priming for explicitly shared documents, then bypass admission for known throwaway requests under pressure. Recheck both with an identical-input crossover on fresh processes and trace checkpoint saves, victim IDs and reuse reasons before considering deployment. The session pilots used about 32K and 8K per conversation respectively. Their speedups describe different tasks and should not be multiplied together or applied to the independent 128K decode rates.
