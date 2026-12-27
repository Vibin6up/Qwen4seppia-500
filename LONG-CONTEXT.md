# Concurrent long histories on one RTX 3090

December 26, 2026 · RTX 3090 Founders Edition · 24 GiB · 310 W · Qwen4-35B-A3B UD-IQ4_XS

This page records the **direct decoding controls**. The [bounded draft restoration experiment](DRAFT-RESTORE.md) adds a third patch and uses a larger resident window. The CUDA fault below occurred with the earlier build.

**All clients streamed together during each of four follow-up tasks in both layouts.** The first fill was much slower and peaked at one text stream. Eight workers provided 10.4% more aggregate throughput than four in these configurations. Four gave a faster response stream per worker and twice the context budget. The 1,000 tok/s long-context goal remains open.

| Measurement | Four clients | Eight clients |
|---|---:|---:|
| Token budget per client, including output | 262,144 | 131,072 |
| Actual initial tokens per client | 261,644 | 130,558 |
| Initial tokens across clients | 1,046,576 | 1,044,464 |
| Longest prompt per client | 261,804 | 130,718 |
| Shared resident window, tokens | 98,304 | 73,728 |
| Cold group time | 247.078 s | 194.866 s |
| Short checks | 11/12 | 24/24 |
| Exact long answers including cold | 20/20 | 40/40 |
| Warm prefix hits | 16/16 | 32/32 |
| Warm output / group seconds | 760 / 4.07844 | 1,520 / 7.38707 |
| **Warm aggregate tok/s** | **186.346** | **205.765** |
| Mean individual tok/s | 47.877 | 26.123 |
| Aggregate divided by clients | 46.586 | 25.721 |

The four-client short run missed one coding check at the 256-token ceiling. All mock tool arguments and short edits passed. The eight-client control passed all 64 checks. No cross-worker markers were detected. The histories and follow-ups are synthetic. These measurements do not establish general quality parity.

## Warm throughput by task

Rates are generated tokens per second. Overlap is the number of seconds when every worker was streaming content in that group. Median time to first text includes waiting for other clients and processing the input.

| Task | 4 mean worker | 4 combined | 4 median first text / overlap (s) | 8 mean worker | 8 combined | 8 median first text / overlap (s) |
|---|---:|---:|---:|---:|---:|---:|
| Cached lookup | 42.68 | 162.66 | 0.262 / 0.279 | 25.76 | 199.95 | 0.428 / 0.473 |
| Changed fact | 29.41 | 113.80 | 0.519 / 0.278 | 15.87 | 124.72 | 0.998 / 0.483 |
| Edit plus mock arguments | 47.08 | 184.96 | 0.619 / 0.870 | 25.27 | 200.14 | 1.181 / 1.596 |
| Repeat edit | 65.61 | 256.04 | 0.201 / 0.863 | 35.15 | 277.16 | 0.402 / 1.585 |

| Pooled individual tok/s | A | B | C | D | E | F | G | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Four | 47.883 | 47.842 | 48.019 | 47.764 | — | — | — | — |
| Eight | 26.204 | 26.125 | 26.091 | 26.169 | 26.124 | 26.129 | 26.075 | 26.066 |

## CUDA graphs and speculative decoding

| Eight clients | Short checks | Initial reads | Warm checks | Warm aggregate tok/s |
|---|---:|---:|---:|---:|
| Direct on restored prefixes | 24/24 | 8/8 | 32/32 | 205.765 |
| Graph replay on restored prefixes | 22/24 | 8/8 | 32/32 | 207.952 |
| Speculation with graphs off | 23/24 | 8/8 | Aborted | — |

Graph replay logged one capture and 185 hits on the restored path, with zero speculative verifications. The measured difference was **+1.06%** in one run. Both short misses occurred in coding before the restored path ran. The short groups were unseeded and the candidate included diagnostic tracing, so the misses cannot be attributed to graph replay. The candidate missed the all-checks requirement.

**Do not enable speculative verification on restored histories in this build.** With graphs disabled globally, all eight endpoint loads reported completion. The first restored batch reported eight active slots and 32 verification rows, then a CUDA illegal address and NVIDIA Xid 31. The failure reproduced without graph replay. An asynchronous error can surface later than the responsible operation, so the exact kernel is unknown. Earlier experimental variants also faulted. We skipped the combined trial and the conditional four-client optimization. Neither candidate qualified.

To reach 1,000 tok/s, the eight-client workload would have to produce 1,520 output tokens in 1.520 seconds. **The common streaming intervals alone totaled 4.138 seconds** under direct decoding. Eliminating all waiting and prefill while keeping those intervals fixed would still miss the goal. The next useful test would check draft state and position mapping across restore against an uninterrupted control before trying to optimize speculative verification.

## How the histories fit

We built on [Sfumato AI’s Seppia v0.8.5](https://github.com/sfumato-ai/seppia/tree/v0.8.5). [Ash’s HorizonKV](https://github.com/ashhart/HKV/tree/d710a7c) inspired the question about many long sessions. This experiment uses Seppia’s native resident INT8 KV path. We did not integrate HorizonKV, its block selector or its NVMe backend.

The changes store one aligned recurrent checkpoint per client in system RAM, reserve one checkpoint slot on the device, and skip intermediate checkpoint splits. The host bank holds state and metadata. It does not contain all the attention KV. Each recorded state payload was 66,179,072 bytes, excluding metadata. The resident setting is a shared window. A 1,048,576-token logical pool does not imply that many KV entries simultaneously resident on the GPU.

The patch routes resident prefill through individual slots and synchronizes short prefill tails at long positions. When any decoding request has reused at least 65,536 tokens, the control uses direct target decoding across that batch. The hybrid drafter remains loaded and eligible elsewhere. That distinction matters when comparing short requests with restored histories.

## What we tested

- On a fresh server, run one unscored tool warm-up for worker 0, then one group each of mock tool arguments, short edits and code. Report misses even if a later group passes. These checks test structure. No generated commands or code run.
- Submit one full synthetic history per client, then four groups in order. First reread the same facts, then update one, produce a Python assignment and mock JSON using the correction, and repeat that edit. The client constructs a fixed transcript each time. The repeated edit tests cache reuse on identical input.
- Every long response must match exactly and finish normally. The marker check rejects another worker’s known codes. Each warm request must report reuse within 256 tokens of its prompt length. Stop on a miss, foreign marker, failed long answer, missing stream completion, capacity error or hardware error. Keep partial groups out of throughput.
- Prepare a barrier for each wave. Start the group clock before creating client threads and stop after all streams close. Record each worker’s start immediately after the barrier, then first and last nonempty content and completion. Use one monotonic clock. Measure overlap as earliest last content minus latest first content. A positive value verifies simultaneous streaming, without implying lockstep GPU execution.
- Divide total generated tokens by summed group seconds, including client setup, queue, prefill and streaming. Exclude cooldown and initial loading from warm rates. Each worker’s rate uses its own summed request time. Averaging these rates differs from dividing the aggregate by client count.

One trial per condition, low-entropy synthetic histories, short answers and known markers limit generalization. Neither exact answers on these prompts nor the absence of known marker leaks establishes unrestricted quality or isolation. The four- and eight-client trials differ in history length, resident window, workload and tracing. This is a comparison of working configurations, not a controlled estimate of the effect of client count.

## Reproduction

These are unreviewed research patches under the [Seppia license](patches/LICENSE). Keep them separate from the daily build and from the short-prompt release binary. The diagnostic patch exposes options that have faulted. Use only the control settings described below on an isolated test machine. Stop on a CUDA error or NVIDIA Xid.

1. Use the [v0.8.5 source archive](https://github.com/sfumato-ai/seppia/archive/refs/tags/v0.8.5.tar.gz), SHA-256 `fff597062d34b0af2c3de3c4564fc2ca8049f21c4245137abc1899d2719f7b05`. Start in a clean extracted tree. Set `KIT` to the absolute path of this repository. Verify the two Unsloth UD-IQ4_XS shards and the RadixArk DFlash2 config and weights against [the pinned inputs](tools/assets.py).
2. Apply [host-direct.patch](patches/long/host-direct.patch) alone for the eight-client direct baseline. For the four-client control also apply [matrix.patch](patches/long/matrix.patch) to match the measured diagnostics. Do not apply the numbered daily patches. Use separate clean builds. Our toolchain was Linux, CUDA 13.2, GCC 13.3, SM86 Release.

```bash
git apply --check "$KIT/patches/long/host-direct.patch" &&
git apply "$KIT/patches/long/host-direct.patch"
# Four-client control only, after the first patch succeeds
# git apply --check "$KIT/patches/long/matrix.patch" && git apply "$KIT/patches/long/matrix.patch"
cmake -S . -B out -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86-real -DSEPPIA_BUILD_TESTS=OFF
cmake --build out --target seppia
```

3. Use the following arguments for both the memory plan and server. Set `BIN` to the built executable, `WEIGHTS` to the first GGUF shard, `DRAFT` to the DFlash2 directory and `N` to 4 or 8. The example only prints a plan.

```bash
case "$N" in
  4) resident=98304 ;;
  8) resident=73728 ;;
  *) exit 2 ;;
esac
export COMBINE_RESTORE=control SEPPIA_CUDA_GRAPHS=1
args=("$WEIGHTS" --ctx 1048576 --quant kv=int8,dense=int8,drafter=int8
      --prefill-chunk 2048 --draft-tokens 7 --drafter hybrid --drafter-path "$DRAFT"
      --vision off --embed-host on --kv-host-budget off --kv-resident "$resident"
      --kv-disk off --checkpoint-slots 1 --max-batch "$N" --multi-slot-spec on)
"$BIN" plan "${args[@]}" --json
```

Require a feasible full pool, N pool and neural slots, one device checkpoint, the requested resident window and at least 512 MiB estimated free VRAM. After confirming availability and arranging independent monitoring, the measured invocation was `"$BIN" serve "${args[@]}" --model-id qwen4-35b-a3b --host 127.0.0.1 --port 18781`. Check the startup message for N host endpoints and one device reservation. Monitor temperatures, capacity and errors throughout. The benchmark paused between groups for cooldown.

4. From this repo, run `python3 tools/long_context.py 8` or substitute 4 to verify the workload digest. Add `--request cached 0` to emit a request body for worker 0. Use the same method for each worker and phase in [the fixture module](tools/long_context.py). POST to `/v1/chat/completions` in concurrent groups. The long requests use temperature zero, reasoning off, seed 8110 plus worker index and a 192-token ceiling. Short requests are unseeded. Keep streams private.
5. [The offline scorer](tools/long_results.py) accepts a JSON array of the five long groups in order. Each group has `phase`, wall `seconds` and a `rows` array. Each row needs zero-based `worker`, `answer`, `finish`, `prompt`, `cached`, `tokens` (completion count), and monotonic `start`, `first`, `last`, `end` in seconds. Run `python3 tools/long_results.py 8 events.json` or substitute 4. The scorer rejects incomplete trials. Use `python3 -m unittest discover -s tools` for CPU-only tests. The kit supplies inputs, grading and timing checks. Operators supply their own streaming harness and hardware supervision.
