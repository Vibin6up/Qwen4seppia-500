# Restoring speculative decoding after a long cache hit

December 26, 2026 · Qwen4-35B-A3B UD-IQ4_XS · Seppia v0.8.5 · RTX 3090 Founders Edition, 24 GiB, 310 W

**Four concurrent clients at 256K averaged 237.913 generated tok/s combined on warm histories.** That is 27.7% above the [direct control](LONG-CONTEXT.md). The best individual group was a repeated edit at 371.037 tok/s. We did not reach 1,000 tok/s on these histories.

| Four clients | Direct tok/s | Patched tok/s | Patched exact |
|---|---:|---:|---:|
| Cached lookup | 162.660 | 192.887 | 4/4 |
| Changed fact | 113.798 | 127.156 | 4/4 |
| Edit and mock arguments | 184.961 | 241.427 | 4/4 |
| Repeat edit | 256.043 | 371.037 | 4/4 |
| Pooled warm | 186.346 | 237.913 | 16/16 |

The four initial prompts contained 261,644 tokens each. All four cold answers passed in 180.55 seconds. All 16 subsequent requests reused the prefix within 256 tokens. Every warm group showed overlapping text from all four clients. The total was 760 tokens in 3.19444 group seconds. Individual rates were 63.14, 61.55, 62.36 and 61.91 tok/s by request duration, averaging **62.24 tok/s**. Equal share of aggregate throughput was 59.48 tok/s.

Both builds scored 20/20 on exact long answers and 11/12 on short checks. The same short coding item failed, once at the output limit and once after a normal stop. Short pooled throughput fell from 711.98 to 692.42 tok/s. No foreign markers appeared. This single synthetic comparison cannot establish quality parity. The larger resident window, different verification algorithm and disabled graphs also prevent attributing the gain solely to the restored draft state.

## Eight concurrent clients at 128K

| Eight clients | Direct tok/s | Patched tok/s | Patched exact |
|---|---:|---:|---:|
| Cached lookup | 199.950 | 218.645 | 8/8 |
| Changed fact | 124.719 | 133.605 | 8/8 |
| Edit and mock arguments | 200.137 | 233.870 | 8/8 |
| Repeat edit | 277.164 | 357.857 | 8/8 |
| Pooled warm | 205.765 | 240.083 | 32/32 |

Initial prompts contained 130,558 tokens per worker. All eight cold checks passed in 152.28 seconds. All 32 follow-ups reused the prefix within 256 tokens, with overlapping text from eight workers in every group. The total was 1,520 tokens in 6.33114 group seconds, a **16.7%** rate improvement. Individual rates were 30.59, 30.60, 30.79, 30.48, 30.60, 30.49, 30.55 and 30.53 tok/s, averaging **30.58 tok/s**. Equal share was 30.01 tok/s.

Long checks held at 40/40. Short checks fell from 24/24 to 23/24, and pooled short throughput fell from 823.25 to 562.63 tok/s. The same unseeded coding case missed in both patched runs, after 176 and 204 tokens respectively for eight and four clients. Both ended normally. No foreign markers were detected. The retained digests cannot explain the coding failure.

### Where the time went

The sum of time to the first visible content from **any** client across the four warm groups was 3.203 seconds with eight agents and 1.561 seconds with four. Measure each from the earliest request start in that group. Even with instantaneous completion after that point, these waits alone exceed the 1.520 and 0.760 second budgets for 1,000 tok/s. This observation applies to these output lengths and timings. Future trials should measure restore, residual prefill and first decode separately before increasing draft depth.

## What changed

1. The original admission path resets the drafter after copying target state. Replaying token IDs with no activation taps rebuilds suffix history but leaves the DFlash2 neural cache empty. The patch saves the DFlash2 ring at the target checkpoint boundary. Both admission paths restore it after the reset and suffix replay, validating ID, size and position. In the four-client trial each ring added 10 MiB in host RAM. This restores KV for proposals, without snapshotting every adaptive drafter heuristic.
2. Tree compaction in `src/kernels/attn/gqa_pack_paged.cu` uses block-table page IDs directly as device offsets. Resident KV has a separate device mapping. The patch excludes trees in that mode and retains linear speculative verification. This avoids a suspect path. The faulting instruction in the earlier CUDA error remains unknown.
3. During an initial eight-client run with the original 73,728-token resident window, all 24 short checks and eight cold reads passed. All eight draft rings restored. Linear verification progressed past the earlier GPU fault, then expanded to 61 rows. Seppia reported dropped resident pages and the monitor aborted. **No valid warm throughput** came from that run. The 1,011 tok/s short edit result used prompts under 300 tokens.
4. The revised trials capped restored batches at 16 verification rows and increased the shared resident window to 139,264 tokens (8,704 pages). For this model, 2,048 indexer tokens at compression ratio 4 give 512 block choices per row. Allowing two more pages per row for the tail gives a conservative 8,224-page bound. This limits work per step while preserving the underlying context and attention selection. The bound is specific to the measured model and layout.

The four-client audit matched all 41 ring transfer events to target checkpoint events. Ten of the 16 long restores changed slots. All restored batches respected the row cap. The trace counted 65 verification steps and 16 plain steps. The server reported 447 accepted draft tokens. The monitor detected no resident overflow or new NVIDIA Xid.

The eight-client retry matched all 81 transfer events, with 28 of 32 warm loads moving to a different slot. There were 93 verification steps and 16 plain steps, with 649 accepted tokens. All restored batches stayed within the limit. No dropped pages or new Xid appeared. Each ring used 10 MiB, or 80 MiB total for eight host snapshots.

## Reproducing the candidate

Use an isolated build and the [long-context procedure](LONG-CONTEXT.md#reproduction) with all three patches in order. Apply [host-direct](patches/long/host-direct.patch), [matrix](patches/long/matrix.patch), then [draft-restore](patches/long/draft-restore.patch) before a clean rebuild. The last patch changes the drafter interface, so rebuild every dependent component. The patches are subject to the [upstream license](patches/LICENSE).

Before building, run `python3 tools/check_draft_restore.py /path/to/patched/seppia` from the kit. It compiles the transfer method with simulated copies, tests shuffled slots and interrupted saves, and checks both admission paths. It cannot test CUDA synchronization.

Set `N=4` or `N=8`, `COMBINE_RESTORE=spec`, `SEPPIA_CUDA_GRAPHS=0` and replace the resident setting with `--kv-resident 139264` in **both** the plan and the server arguments. Verify that the plan retains the full 1,048,576-token pool, N neural slots and one device checkpoint. Keep the same synthetic inputs, short warm-up, long seeds and scoring. Use the same monitoring and abort on dropped pages, CUDA errors or a new Xid. Earlier patch combinations have faulted. This candidate is for research and has not passed an independent review.

Verify the log shows matching target and ring IDs, positions and slot numbers. Check that every long restore references the latest saved generation, `tree=0`, `graph=0`, rows at most 16, and that at least one verification step ran with accepted drafts. Retain the full long-answer and isolation checks. A faster run with dropped pages is invalid.

The cap applies when a host-checkpoint batch includes a request that reused at least 65,536 tokens. The ring table supports at most eight endpoints. Other models, smaller windows, shorter hits, mixed workloads and restarts have not been validated. The log audit checks event pairing and generations. The runtime ring itself uses endpoint ID, position and size and depends on the target checkpoint lifecycle for invalidation.
