# Eight simultaneous 128K histories on the RTX 3090 Founders Edition

**WIDE-B generated 1,520 tokens in 4.947 seconds across four follow-up waves, or 307.24 aggregate tok/s.** All eight clients streamed together on every wave. The run passed all 40 long checks and 22 of 24 short checks. Keep the existing default. Two short Python failures remain, and the result needs alternating repeats.

December 29, 2026 · One 24 GiB RTX 3090 FE at 310 W · Qwen4-35B-A3B UD-IQ4_XS · [Aggregate CSV](results/demand86.csv)

| Run | Page transfer | Verification row cap | Cold group (s) | Warm tok/s | Mean per worker | First text p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| [NAME160A2](SM86.md#first-complete-fe-control) | Preview | 16 | 154.634 | 289.90 | 37.31 | 497.88 / 869.94 |
| [UNION8](UNION24.md) | Preview | 24 | 154.122 | 299.67 | 38.36 | 497.96 / 873.83 |
| RESOLVE-B | Demand, 32 threads per block | 16 | 154.976 | 295.30 | 37.79 | 495.02 / 870.47 |
| WIDE-B | Demand, 256 threads per block | 24 | 154.377 | **307.24** | **39.35** | 500.83 / 872.79 |

Each client started with 130,558 tokens in a 131,072-token slot. The shared logical pool held 1,048,576 positions. An INT8 mirror in system RAM backed 139,264 GPU positions. All experts stayed on the card. All 32 follow-ups reused their prefixes. Each worker generated 190 tokens. Aggregate speed includes time to first content and excludes the cold group and deliberate pauses. The worker mean uses each client's own elapsed time.

All four completed runs matched the same 64 inputs, targets and output fingerprints. WIDE-B improved 5.98% over NAME160A2 and 1.49% over the [earlier 302.74 preview-off screen](SM86.md). These single runs cannot establish a repeatable improvement. WIDE-B averaged **272.72** tok/s on recall, **181.08** on correction, **299.73** on editing and **441.04** on repeated editing. Its separate **938.56 tok/s** short edit wave used short prompts.

At 1,000 tok/s the four waves would have 1.520 seconds in total. Waiting for the earliest visible output in each wave already consumed 2.133 seconds in sum. Another 2.814 seconds elapsed outside those waits. Both phases need work.

## Failures and limits

- RESOLVE stopped before inference. A stale planner module requested 7,680 pages and expected 128 verification rows. RESOLVE-B used the pinned 8,704-page, 32-row allocation.
- WIDE stopped at 7/8 cold reads. One response wrapped the correct ordered codes in Markdown bold. That response remains a strict failure. The WIDE-B diagnostic could continue after that exact wrapper while retaining a failing score. No exception was needed on the completed run. Its two short Python misses match the control.
- RESOLVE-B and WIDE-B reached 64°C core, 75°C hotspot and 94°C memory. Minimum free VRAM was 802 and 800 MiB respectively. The memory stop was 95°C. Neither run changed power settings or the installed server.

## Reproduce the Seppia comparison

Start with the [SM86 build and isolated FE client](SM86.md#reproduction) based on [Sfumato AI Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) under the [upstream license](patches/LICENSE). The new patch applies after UNION24 in a fresh build directory. Keep the existing verification limit, capacity fallback and exact grader.

```bash
b=runs/lane134/build
r=runs/fe
CPLUS_INCLUDE_PATH=/usr/local/cuda/include python3 -B tools/sm86_trace.py \
  --demand86 "$b" "$r/names" "$r/pool" "$r/demand86"
```

The offline rebuild reproduced the patched source exactly. The two executables differed at the byte level. Disassembly of the KV copy object matched after normalizing compiler-generated namespace names.

Use the generated FE controller modules with the new executable. In a fresh process per arm, set the following before planning and serving. Keep the same reserved GPU, external safety monitor and client as in SM86. The switches test for presence, so unset the unused one.

```python
from pathlib import Path
import os
import fe_lane134 as lane

lane.EXE = Path("runs/fe/demand86/trace").resolve()
for key in ("ESE_WIDE", "ESE_WARP"):
    os.environ.pop(key, None)
env = {**os.environ, **lane.ENV, "ESE_WIDE": "1"}  # WIDE-B
# For RESOLVE-B use "ESE_WARP" instead of "ESE_WIDE".
plan_command = lane.command("eight", "plan")
serve_command = lane.command("eight", "serve")
```

Pass env to both commands. Validate the JSON plan with lane.check_plan("eight", plan) before serving. The 32 allocated rows leave headroom for up to 24 actual verification rows in WIDE-B. A GPU page count bounds each wide sparse layer and retains the 16-row fallback. WIDE-B emitted 66 wide-step records and the marker "demand86 active warp=0 preview=0". RESOLVE-B used warp=1. No combination of both switches was tested.

Run the original FE client with a four-second pause between waves. Stop on any invalid long answer and preserve incomplete runs separately. The strict default reproduces scoring for every completed row. To compare four complete local client logs and check overlap, prefix reuse, inputs and output agreement, run

```bash
python3 -B tools/demand86_scores.py name160a2.jsonl union8.jsonl resolveb.jsonl wideb.jsonl
python3 -B tools/union24_summary.py wideb-engine.log
```

## Separate ESE screen at 8K per worker

[Expert Streaming Engine v2.14.0](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.14.0) inspired the physical indexing and compression investigation. The Seppia build above uses Seppia's own page resolver. ESE ran separately on the same IQ4_XS weights with eight 8,192-token slots, 500 synthetic log rows per worker, Q8 index, BF16 recurrent state, RAM PLE, batch 512, microbatch 256, flash attention and zero reasoning budget.

| ESE cache | Peak GPU process MiB | Tool / edit / code, each of 8 | History checks | Follow-up tok/s including replay |
|---|---:|---|---:|---:|
| Q8 keys and values | 20,370 | 7 / 8 / 7 | 40/40 | 16.27 |
| Q8 keys, BC5 values | 20,196 | 8 / 8 / 6 | 40/40 | 13.02 |

The initial Q8 control stopped after one of two mock tools failed. The full diagnostic retained misses. The two complete screens shared 64 prompt fingerprints and 53 output fingerprints. Compressing values saved 174 MiB but introduced new code failures. We skipped compressing keys.

All 32 follow-ups in each screen reported zero prefix reuse. ESE [excludes Qwen4Exp from partial reuse](https://github.com/xero00000/expert-streaming-engine/blob/e1a0e3630f25989e8255b45ed4f35d14b1cedc22/src/llama-model.cpp#L3365-L3367) and [resets on divergence](https://github.com/xero00000/expert-streaming-engine/blob/e1a0e3630f25989e8255b45ed4f35d14b1cedc22/examples/server/server-context.cpp#L6930-L6939). These prompts replace prior answers to avoid leaking the target. An append-only chat may behave differently. The ESE timings include full replay and cannot be compared directly with the warm 128K Seppia results.
