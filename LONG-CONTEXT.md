# Active agents on a 275 W RTX 3090

December 27, 2026 · ASUS Turbo RTX 3090 24 GiB · PCIe 4.0 ×16 · Ryzen 9 9950X · DDR5

We measured the time to work with an existing conversation and the cost of reading it for the first time. Each active client used a separate synthetic audit log. The four- and eight-agent measurements include simultaneous generation by every worker on each warm request. The initial histories loaded in staggered order.

## Initial load and follow-ups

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
- The pool holds 1,048,576 logical positions. It uses 139,264 resident positions, a host RAM mirror and no disk KV. The solo measurements used one active client on the same four-slot server configuration as FOUR145. CACHE134 used eight slots. One device checkpoint was reserved with one host endpoint per slot.
- The experimental build restores target and draft state, verifies up to 16 rows on the restored path and prefetches pages using the first verification row. Executable SHA-256 `94f831e392cc8250e0c22ec33d07cccf86f84d7da29a2fd30532d77c7c3474fc`. The public [launchers](SWARM.md) cover different builds. The input generator below reproduces the synthetic inputs. The experimental engine is outside this release.

## What fits in RAM?

During SOLO148 the lowest sampled host memory available was 27.05 GiB and at least 1,343 MiB of VRAM was free at the sampled times. The model metadata and this server configuration specify **1,048,576 positions**. Our INT8 mirror uses ten attention layers with two KV heads each. Per head it stores 256 key bytes, 256 value bytes and 32 bytes of scales. That gives 10,880 bytes per token, or **10.625 GiB per 1,048,576 positions**. The GPU also keeps a growing index, about 320 MiB at that size, in addition to its resident window.

On this host, Linux exposed 58.71 GiB. Seppia’s default Linux pinned-memory ceiling was about 44.03 GiB. The per-layer embedding table and drafter account for about 10.73 and 0.125 GiB respectively. Even if every remaining pinned byte were available to the mirror, that would buy at most about **3.27 million total positions** in 8,192-token slabs. Allowing 2 GiB for other pinned allocations gives about 3.07 million. These are storage estimates across all agents. They assume sufficient VRAM, unchanged cache layout and available host memory. We did not test longer positions than the model declares.

For the calculation see Seppia v0.8.5’s [host pin limit](https://github.com/sfumato-ai/seppia/blob/v0.8.5/include/seppia/types.h), [planning rules](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/gpu/memory_plan.cpp), [INT8 storage](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/kernels/attn/gqa_qsa.h) and [Qwen4 index layout](https://github.com/sfumato-ai/seppia/blob/v0.8.5/src/models/qwen4/arch.h).

## Regenerate the inputs offline

Use Python 3. The default output contains hashes. Add `--body` for the complete request JSON. The commands do not send requests.

```bash
python3 tools/four_clients.py A read --layout solo256
python3 tools/four_clients.py A correct --layout solo512
python3 tools/four_clients.py A edit --layout solo1m
python3 -m unittest discover -s tools -p test_four_clients.py
```

Use the tasks `read`, `read`, `correct`, `edit`, `edit` in order. Solo layouts use 17,039, 33,423 and 66,191 filler rows. Client A in the four-agent layout supplies the 256K control. For multiple agents use `four` with A–D or `eight` with A–H. These older layouts retain their original request defaults. The active-agent tests used reasoning effort `off`, temperature zero, seed 8110 plus zero-based worker index and up to 192 output tokens. One mock tool warmup and three short tasks preceded the cold load. All short requests were unseeded.
