# Four long Qwen4 histories on one RTX 3090

December 26, 2026 · HKV81B, HKV82 and HKV83

**One 24 GiB Founders Edition served four separate histories with 261,644 input tokens each.** Keeping 20 GiB of system RAM for Seppia checkpoints avoided a 42-second wait seen with 16 GiB. Each client sent its full transcript on every turn. Seppia ran one sequence on the GPU and restored matching state from RAM as needed. All four clients could submit work while another was running.

[Ash’s HorizonKV](https://github.com/ashhart/HKV) prompted the question. Our [Seppia build and credits](README.md#upstream-credits-and-our-changes) explain the implementation. This test uses one model and one 10.73 GiB pinned PLE table, separate from the host checkpoint budget. No disk tier, cross-process PLE patch, new quantization or selective attention was added.

## Throughput

All rates below are **output tokens per second**. A through D identify client histories. Each cell in a task row is one request, measured from submission through the end of the stream, including queue time. The combined column divides all output tokens by the elapsed time for the group. The batch timer starts before launching the clients, including any deliberate stagger. **Do not add individual rates.** Their time windows overlap.

| Overlapping requests | A | B | C | D | Combined | Tokens / group seconds |
|---|---:|---:|---:|---:|---:|---:|
| Cached lookup | 29.90 | 22.80 | 77.12 | 42.73 | 79.26 | 96 / 1.2112 |
| Apply a correction | 29.06 | 15.15 | 7.76 | 10.25 | 29.55 | 96 / 3.2484 |
| Repeat Python tuple + mock JSON | 61.68 | 182.66 | 48.38 | 90.47 | 190.72 | 284 / 1.4891 |
| **Pooled across those three groups** | **42.81** | **39.33** | **24.43** | **32.26** | **80.02** | **476 / 5.9487** |

Each client produced 119 tokens in these three groups. Its pooled rate uses the sum of its own request durations. Over the full shared clock, each contributed **20.00 tok/s**. Client C waited last twice. Queue position explains much of the spread. A continuous workload or a different task mix could give very different rates.

| Controls, one request at a time | A | B | C | D | Combined |
|---|---:|---:|---:|---:|---:|
| Cold lookup with long prefill | 0.61 | 0.60 | 0.60 | 0.60 | 0.60 |
| Cached lookup | 66.91 | 65.50 | 67.04 | 76.17 | 68.66 |
| New Python tuple + mock JSON | 78.56 | 78.81 | 82.21 | 76.58 | 78.58 |
| Repeat Python tuple + mock JSON | 182.52 | 187.34 | 206.28 | 174.36 | 184.80 |

For the two sequential lookup rows the denominator is the sum of the four request durations, excluding cooldown and calibration. The coding controls use group wall time. Each lookup and correction generated 24 tokens, each code reply 71. The cold lookup spent a median **39.28 s** reaching first text. The new Python task was only measured sequentially. Repeats had five fresh input tokens versus 109 for a new edit.

**Engine decode only.** Dividing output count by the summed API `predicted_ms` in seconds gives 364.10 tok/s for overlapping cached lookups, 44.57 for corrections and 540.89 for repeated code. The new sequential code task measured 118.35 tok/s. These omit queue and input processing. A single short assignment and mock argument object cannot establish general coding speed, tool use or accuracy.

## Where the time went

| Measurement | 16 GiB host cache | 20 GiB host cache |
|---|---:|---:|
| Matched prefixes on corrections | 3/4 | 4/4 |
| Last correction, first text | 42.105 s | 2.559 s |
| Last correction, server first text excluding queue | 39.657 s | 0.267 s |
| Entire correction group | 42.644 s | 3.248 s |
| Combined correction throughput | 2.25 tok/s | 29.55 tok/s |
| Entire repeated coding group | 1.504 s | 1.489 s |

The last correction in the smaller pool reused zero tokens. At 20 GiB it reused 261,639. The 16 GiB engine reported LRU evictions. A CPU replay of Seppia’s allocator reproduced the loss of C when D needed a larger contiguous block, even though the live snapshots totaled less than 16 GiB. At 20 GiB, the replay predicted the final five entries and 12,138,942,720 bytes observed including the 64K control. No eviction appeared in the 20 GiB log.

This was one matched sequence per budget. In HKV83 we spaced the overlapping reads and corrections 50 ms apart to recreate the earlier service order. Queue times therefore differ. The much smaller time **after** queueing and the prefix counts are the strongest evidence for avoiding a rebuild. Simultaneous coding repeats had no deliberate stagger. Their queue waits were 0, 359, 743 and 1,113 ms. The tiny difference between the coding groups does not establish a speedup.

## Reconstruct the workload

Use a dedicated, isolated test process. This was a local PREFIX43 experimental executable based on Seppia v0.6.4, with the [same fork and tuning lineage](PATCHES.md) as the public build. We have not repeated this test with a clean build of the public daily profile. The [250 W single-stream results](BENCHMARKS.md) are a separate benchmark.

- One RTX 3090 FE at its existing 310 W limit. Qwen4-35B-A3B UD-IQ4_XS, FP8 KV, INT8 dense and draft, hybrid DFlash2 + suffix, seven draft tokens, text only, 2,048-token prefill chunks. Reasoning off, temperature zero, seeds 8110–8113, output limit 192. The 262,144-token limit includes output.
- Use `--ctx 262144 --vision off --kv-host-budget 20GiB --kv-disk off` on the engine. For the control use `16GiB` instead. The public [launcher](tools/serve.py) can show its engine command with `--dry-run`. The host budget is an engine flag. Check the server actually allocated the requested bytes.
- [four_clients.py](tools/four_clients.py) reconstructs the synthetic transcripts and expected answers offline. Run `python3 tools/four_clients.py A edit` for hashes. Add `--body` for the streaming request JSON. It makes no network calls. Use the exact messages and compare the collected answer bytes without executing generated code.
- Start with A `ramp` at 65,560 tokens. Send `read` for A, B, C, D sequentially twice, then overlap C, D, A, B. Overlap `correct` in order A, B, D, C at 261,700 tokens. These edits override the middle value and change the output order. Neutral acknowledgements keep the answers out of recent history.
- Send `edit` at 261,804 tokens sequentially A through D twice. Finally submit those same four edits together. HKV83 observed B, D, A, C. Use an independent monotonic timer for each request and each group. Record prefix counts, first nonempty content, output length and completion status.

All 29 input and answer hashes matched the earlier trials, including the ramp and 12 structured replies. No answer hit the cap. This checks exact retrieval on repetitive synthetic logs and a narrow edit. It leaves long, diverse agent workflows and sustained concurrent generation untested. Peak temperatures measured 61°C core, 73°C hotspot and 90°C hottest memory chip. Minimum free VRAM was **480 MiB** and minimum available system RAM was 24,226 MiB. Recheck headroom on your machine.

Run `python3 tools/test_four_clients.py` offline to check the generator against the recorded aggregate digest of 13 unique input and expected answer pairs. This verifies the fixtures only. Timing requires a live rerun.
