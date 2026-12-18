# Reproducing the comparison

All arms used one RTX 3090 at its existing 266 W limit, WSL, local loopback, Qwen4-35B-A3B UD-IQ4_XS, a 262144-token configured context, 2048-token prefill chunks, FP8 KV, INT8 dense, draft and vision, and a seven-token hybrid DFlash2 plus suffix drafter. Vision stayed loaded. The six final prompts have approximately 16K input tokens each. The code and prose requests were greedy. The sampled story used temperature 0.6 and seed 417. An arithmetic warmup preceded scoring.

| Record | Experimental condition |
|---|---|
| ref1 | Current patched Seppia 0.6.4, CUDA 13.2 |
| off1 | Same source revision with CUDA 13.5 compiled objects and runtime, linked on the test host with its cuBLASLt, L2 hints disabled |
| on1 | Same executable as off1 with L2 hints enabled |
| cache1 | L2 hints on, one extra text checkpoint and per-request tree counters. The default supersession rule discarded the checkpoint when a longer prompt was parked |
| tree1 | As cache1 with speculative tree temperature 0.85 in place of 1.25 for greedy generation. The target sampler is unchanged. |
| retain1 | Second prototype. Mark the intermediate checkpoint as a warm prefix and retain it in host RAM on strict prefix extension. L2 hints on, original tree temperature. |
| control1 | Same binary as retain1, experimental checkpoint disabled. |

## Algorithm to try independently

For a fresh text-only request with an ordinary end-of-prompt checkpoint split between 8,192 and 65,536 tokens, select the 2,048-token boundary at or below seven eighths of the split. Prefill up to that point, save both model and drafter state, and park the intermediate checkpoint using the existing prefix store. Finish processing the request with its usual checkpoint. Only restore on an exact matching token prefix and compatible state metadata. Preserve normal invalidation. Skip the extra save on resumed requests, images and diagnostic tap dumps. The tested placement was fixed ahead of timing. It favors late edits and costs extra work on cold misses.

Measure the entire six-turn sequence as well as each edit. The early edit must invalidate the intermediate checkpoint. Identical decoded output on a screen is useful evidence only for the tested inputs. Evaluate unrelated histories, interleaving, cancellations, eviction, storage limits, state isolation, concurrency and sampled decoding before deployment. The extra checkpoint and counters share a test binary. Each condition ran once in a fixed order. The control1 and retain1 pair used the same binary in a second window, with retain1 first. The two intentionally short exact-answer prompts should be reported even if the reference itself fails them.

## Why the first attempt missed

An exact prefix match is valuable when the next request edits a suffix. The host cache normally discards an old entry when its entire token list is a prefix of the newly inserted entry. That saves space on strictly append-only conversations. It also caused all intermediate checkpoints to disappear. With the second prototype, the normal capacity limit and least-recently-used eviction still apply, and an identical key can be replaced. Disk caching stayed off. Consider a distinct retention bit for intermediate text checkpoints before generalizing beyond this isolated setup. A warm-prefix flag may have additional meanings in other stores.

## Paired checkpoint test

The second window used a single executable with the checkpoint switch enabled first and disabled second. Both ran with the original draft-tree settings. The two runs shared the same prompt bytes, target settings and binary hash. Timings are single observations on synthetic inputs.

| Workload | Disabled | Enabled | Change |
|---|---:|---:|---:|
| 16K edit, first token | 2.256 s | 0.590 s | 74% less wait |
| 16K edit, complete 256-token response | 2.947 s | 1.278 s | 57% less elapsed |
| Three late edits including that response | 7.560 s | 2.557 s | 66% less elapsed |
| All six 16K requests, including initial load of prompt and early edit | 13.633 s | 8.671 s | 36% less elapsed |
| Four late 28K lookups, each | 4.03–4.05 s | 0.639–0.640 s | about 6.3× as fast |
| Seven-request 28K sequence including cold input, unrelated turn and early edit | 27.579 s | 12.446 s | 55% less elapsed |

The engine reused 12,288 tokens in the first sequence and 24,576 in the second on every tested late edit. An edit before the boundary caused zero reuse, as required. The 16K early edit took 2.303 s disabled and 2.323 s enabled. The 28K early edit took 4.041 and 4.070 s. Initial 28K processing varied by 1.56 s even with zero reuse on both sides. That difference contributes to the sequence total and cannot be attributed to the checkpoint. The repeated late lookups are the cleaner comparison.

All 17 main output hashes and all 9 additional output hashes matched across the final pair. The additional checks strip outer whitespace before hashing. The 17 also matched the original reference. The code and departure-time checks hit their small output caps while explaining the answer on both arms. The longer retries included the correct answers but missed the requested formatting. Both arms also returned the correct 971 in bold. Count these as exact-format failures. The changed-value checks never repeated the old value. All known-answer, tool-call, final-text-after-thinking and picture self-checks passed. No programs generated by the model were executed. These are smoke checks, not a general quality certification.

Short code averaged 433.0 tok/s disabled vs 433.9 enabled. Prose averaged 297.9 vs 299.2. The optimization targets repeated input processing. Same-binary test order, a small sample, warm system caches, board clocks and long-context variance limit extrapolation. Repeat with fresh, varied repository edits before considering a production change.
