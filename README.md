# Qwen4 × Seppia on one RTX 3090

**Reproduce the 275 W long-context runs** · [Lane134 build and replay](LANE134.md) · [Scorecard for nine profiles](SCORECARD.md) · [CSV](scorecard.csv) · [Checksums](LANE134.sha256)

Lane134 includes a source patch for [Sfumato AI’s Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) under the [Business Source License 1.1](patches/LICENSE), a launcher and a synthetic benchmark client. Choose `eight` for eight concurrent 128K histories or `solo3m` for the single-agent extrapolation. The [earlier Tune28+ release](https://github.com/Vibin6up/Qwen4seppia-500/releases/tag/tune28-v1) supplies the single-stream scorers only.

We assembled the single-stream experiment on top of [Sfumato AI’s Seppia](https://github.com/sfumato-ai/seppia), using [Zeng Jiajun’s fork](https://github.com/zengjiajun0623/seppia). Our additions focus on RTX 3090 tuning, checkpoint retention, serving and measurement. [Upstream credits and our changes](#upstream-credits-and-our-changes)

## Best measured rates by workload

| Workload | Agents | Aggregate tok/s | Checks | One RTX 3090 |
|---|---:|---:|---:|---|
| [Warm follow-ups with 128K per agent](LONG-CONTEXT.md) | 8 | **428.91** | 32/32 | ASUS Turbo · 275 W |
| [Short prompts, mixed tasks](SWARM.md) | 8 | **1,117.12** | 43/48 | Founders Edition · 310 W |
| [Short Python edits only](results/swarm.csv) | 4 | **1,348.81** | 16/16 | Founders Edition · 310 W |

All three rates include the wait for first text. The short tests used stock Seppia and a shared 128K pool. The long test used an experimental build and a 1,048,576-token pool with checkpoints in system RAM. The workloads have different scoring rules.

[New 310 W Founders Edition comparison](DEMAND86.md) · 8 × 128K · **307.24 aggregate tok/s** · 62/64 checks

## Single-agent 2M and 3M experiments at 275 W

One ASUS Turbo RTX 3090 processed **3,145,217 input tokens in a single request** using an INT8 KV mirror in host RAM. These synthetic probes exceed Qwen4's declared 1,048,576 positions. Each run checked three embedded records, a correction and exact edits. They do not establish general accuracy beyond the declared range.

| Single-agent budget | Initial input | Cold group wall | Warm tok/s | Warm first text p50 | Checks |
|---|---:|---:|---:|---:|---:|
| 1M | 1,048,076 | 6m 27.5s | 171.83 | 90 ms | 8/8 |
| 2M | 2,096,640 | 20m 07s | **156.97** | 140 ms | 8/8 |
| 3M | 3,145,217 | 49m 15s | **96.95** | 216 ms | 8/8 |

Each warm rate includes dispatch and first text across four follow-ups. All eight new follow-ups reused their checkpoints. The 3M run had 349 MiB free VRAM at its lowest sample and a smaller speculative decoding layout. [Timing details and forecast replay](LONG-CONTEXT.md#single-agent-extrapolation)

## Two million tokens across active agents at 275 W

One 24 GiB ASUS Turbo RTX 3090 ran **two 1M histories** or **four 512K histories** with Qwen4-35B-A3B UD-IQ4_XS. We used a shared 2,097,152-token pool and kept all experts on the GPU. Each agent stayed inside the model's declared context. Initial loading was staggered. Every active agent streamed at the same time on each warm task.

| Active × budget | Initial tokens each | Initial group time | Mean tok/s per agent | Aggregate tok/s | Warm first text p50 | Long checks | Short checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 1M control | 1,048,076 | 387.50 s | 176.95 | 171.83 | 90 ms | 5/5 | 3/3 |
| 2 × 1M | 1,048,076 | 760.46 s | 115.15 | **219.19** | 142 ms | 10/10 | 6/6 |
| 4 × 512K | 523,788 | 489.12 s | 77.31 | **299.45** | 221 ms | 20/20 | 11/12 |

All 24 warm requests across the two larger runs reused their checkpoints. The four-agent run repeated an earlier short Python syntax error. The original single-agent 1M test failed a two-line edit by adding headings. We removed the numbered cues in the request and asked for the assignment first. The replay passed the unchanged exact checks. No output was cleaned up.

Rates include first text and exclude initial loading. The long checks cover synthetic recall, correction and two edits. [Task timings, memory use, original failure and revised prompts](LONG-CONTEXT.md#direct-edit-instructions-and-a-larger-shared-pool)

## Earlier comparison with a 1M shared pool

**One agent completed the four 256K follow-ups in 0.76 seconds. Eight agents completed 32 follow-ups in 3.54 seconds.** We used the same experimental Seppia executable, Qwen4-35B-A3B UD-IQ4_XS weights and hybrid DFlash2 on a single ASUS Turbo RTX 3090. All clients streamed together on every multi-agent follow-up.

| Active agents | Budget each | Initial tokens each | Mean tok/s per agent | Aggregate tok/s | Median first text | Warm checks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256K | 261,644 | 252.74 | **249.80** | 57 ms | 4/4 |
| 1 | 512K | 523,788 | 235.46 | **230.52** | 69 ms | 4/4 |
| 4 | 256K | 261,644 | 91.29 | **357.63** | 183 ms | 16/16 |
| 8 | 128K | 130,558 | 54.25 | **428.91** | 318 ms | 32/32 |

In each completed run above, every agent returned 190 tokens across recall, a correction, a new edit and a repeated edit. Per-agent rates use each request's own elapsed time. Aggregate includes the time to start and finish each group, even for one agent. Both include first text and exclude initial loading. The eight-agent run used shorter histories. The runs in the table passed all long checks. One of four short Python responses failed to parse in the four-agent run.

The eight-agent result repeated at **427.83 tok/s**. An earlier [300 W scheduling trial](PCIE.md#scheduling-at-300-w) reached 428.59 tok/s with a different build. These small differences do not establish a power or speed advantage.

[Cold loads, task results, memory use and test inputs](LONG-CONTEXT.md) · [Earlier PCIe comparison](PCIE.md)

## Long histories at 310 W

**Eight simultaneous 128K agents reached 307.24 aggregate tok/s on one RTX 3090 Founders Edition.** WIDE-B averaged 39.35 tok/s per worker with 501 ms median time to first text on warm requests. All 32 follow-ups overlapped in groups of eight. It passed 40/40 long checks and 22/24 short checks, matching all 64 control answers. The two short Python failures remain.

[310 W experiment and build instructions](DEMAND86.md) · [Four-run scorecard](results/demand86.csv)

### Earlier queued histories at 310 W

**We did it! Eight 128K agents on a single RTX 3090!** 🚀❤️

One 24 GiB RTX 3090 Founders Edition ran Qwen4-35B-A3B with a 20 GiB checkpoint cache in system RAM. Seppia PREFIX43 processed one sequence at a time. These are **measured near-full histories**. The server restored the relevant history as each client took its turn.

| Agents | Context budget each | Initial tokens each | Cached lookup | Correction | New edit | Repeat edit |
|---|---:|---:|---:|---:|---:|---:|
| 1 active, sequential controls | 256K | 261,644 | 68.66 | — | 78.58 | 184.80 |
| 4 queued | 256K | 261,644 | 79.26 | 29.55 | — | 190.72 |
| 8 queued | 128K | 130,558 | 126.47 | 52.17 | 132.56 | 281.65 |

Rates are aggregate output tok/s including queue and input processing. A dash means the condition was unmeasured. The solo controls cycle through the four histories individually. Edits produce a Python tuple and mock JSON. **Eight histories totaled 1,044,464 initial tokens**, passed 40/40 checks and reused all 32 follow-up prefixes. Across the four warm groups each contributed 16.52 tok/s to 132.18 combined. The four-client trial measured three queued groups with 20.00 tok/s per client and 80.02 combined. Different task mixes limit comparisons.

[Individual rates for four agents](FOUR-CLIENTS.md#throughput) · [Individual rates for eight agents](AGENT-LAYOUTS.md#eight-clients-with-128k-each) · [Launch the long-history profile](SWARM.md#long-history-profile)

## Concurrent generation at 310 W

**We did it! 🚀 Seppia broke 1,100 aggregate tok/s on a single RTX 3090**

On December 26, 2026, one **24 GiB RTX 3090 Founders Edition with a 310 W limit** generated 6,785 output tokens in 6.07365 measured seconds at eight clients. This was **stock [Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5)** with Qwen4-35B-A3B UD-IQ4_XS, hybrid DFlash2 and multi-slot speculation. Our contribution was the configuration, matched workload and measurement. This run used no Tune28+ patches.

| Active clients | Shared pool (tokens) | Mean request tok/s | Aggregate tok/s | Passing tok/s | First text p50 / p95 (ms) | Checks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 131,072 | 517.21 | 518.15 | 474.19 | 47 / 167 | 43/48 |
| 2 | 131,072 | 381.90 | 770.67 | 705.11 | 67 / 72 | 43/48 |
| 4 | 131,072 | 260.48 | **1,050.27** | 962.05 | 112 / 116 | 43/48 |
| 8 | 131,072 | 141.47 | **1,117.12** | 1,037.60 | 199 / 546 | 43/48 |

**How much context can each agent use?** The speed test used short synthetic prompts in a shared 128K pool. Actual per-client limits and performance at those lengths remain unmeasured. The separate [eight-agent history test](AGENT-LAYOUTS.md) used **130,558 input tokens each**, a 20 GiB system RAM cache and one active sequence at a time. It passed 40/40 and delivered 132.18 tok/s across four warm groups. The later [128K concurrency test](LANE134.md) uses Lane134 and a larger shared pool.

Four active clients led on edits at **1,348.81 tok/s**. Eight led across the mixed workload, with two checks lost and two gained versus solo. Passing tok/s counts only tokens from passing answers and includes all measured time. The checks cover format and structure. They cannot establish equivalent quality.

[Run this exact configuration](SWARM.md) · [Compare all five engines](SWARM.md#five-engines) · [Aggregate CSV](results/swarm.csv)

## Single-stream builds at 250 W

**+45.9% chat throughput · 3.65× Python throughput** versus Qwen4-35B-A3B without a drafter. All three builds ran on the same **24 GiB RTX 3090 with a 250 W power limit**. The tuned build delivered **13.7% more chat throughput** than stock hybrid DFlash2.

**Context window · 262,144 tokens (256K)** with `--ctx 262144` and FP8 KV cache on all three builds. The chat speeds below use 69–88 input tokens per prompt. The separate [long-edit benchmark](BENCHMARKS.md#prefix43--faster-first-content-after-late-edits) reached 28,205 input tokens.

[Run it locally](REPRODUCE.md) · [Inspect the CUDA changes](PATCHES.md) · [All measurements](BENCHMARKS.md) · [Instructions for your agent](AGENTS.md)

| Public build · 250 W limit | Chat tok/s | Python tok/s | First content in chat¹ | Peak VRAM |
|---|---:|---:|---:|---:|
| Qwen4 alone | 176.74 | 176.02 | **44.34 ms** | 19,491 MiB |
| + stock DFlash2 and suffix | 226.85 | 623.42 | 47.40 ms | 20,021 MiB |
| **+ Tune28+ and prefix checkpoint** | **257.87** | **642.44** | 47.11 ms | 21,025 MiB |

¹ Median on short chats. Rates measure decode after first content. Including prompt and HTTP time, tuned chat reached **242.73 tok/s**. PUBLIC55 ran 193 synthetic requests per build, including 60 sampled conversations and six greedy Python tasks. One pass per setup, one stream, no reasoning. [Download the comparison CSV](results/public55.csv).

The tuned build passed **6/6 Python exercises, 3/3 tool calls and 10/12 exact-format checks**. Its 184 streamed core answers matched our earlier Tune28+ controls by hash. Adaptive verification can change sampled replies relative to stock. These checks cover a small workload. Test your own prompts before switching.

## Four, six or eight histories on one card

[Eight 128K clients and a mixed six-client layout](AGENT-LAYOUTS.md) passed 70/70 synthetic checks in separate trials on one 310 W RTX 3090 Founders Edition. The eight-client run delivered **132.56 tok/s combined** on new Python tuple edits with mock JSON arguments. Two 256K plus four 128K clients delivered **110.70 tok/s combined**. These rates include queue and input processing. The server generates one answer at a time.

In a [separate 310 W experiment](FOUR-CLIENTS.md), one server handled four independent histories of 261,644 input tokens each. With a 20 GiB **system RAM** cache, all four corrections reused their prefixes. The last correction reached first text in 2.56 s, down from 42.11 s in the 16 GiB trial. Seppia processed one request at a time. [Per-client and combined rates](FOUR-CLIENTS.md#throughput) include time spent waiting.

## Upstream credits and our changes

| Contribution | Credit |
|---|---|
| Inference engine, CUDA runtime integration, hybrid decoding and host KV caching | [Seppia](https://github.com/sfumato-ai/seppia) by Sfumato AI (ScrapeGraphAI Inc.) and contributors. [Business Source License 1.1](patches/LICENSE) |
| Source for the single-stream builds | [Zeng Jiajun](https://github.com/zengjiajun0623) and the [Seppia fork at `f49050c`](https://github.com/zengjiajun0623/seppia/tree/f49050c08155100b75aa36db20d98ace8dd0c985). [build.sh](tools/build.sh) pins the archive and its checksum. |
| Eight-stream release | [Sfumato AI’s upstream v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) and [our launch and measurement recipe](SWARM.md) |
| Model and quantization | The Qwen team’s [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Unsloth’s UD-IQ4_XS GGUF and vision projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146). The four-client test disables vision. |
| Speculative decoding | [RadixArk’s Qwen4 DFlash2 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8), [Z Lab’s DFlash](https://github.com/z-lab/dflash) by [Jian Chen, Yesheng Liang and Zhijian Liu](https://arxiv.org/abs/2602.06036), and [SuffixDecoding](https://arxiv.org/abs/2411.04975) by Gabriele Oliaro, Zhihao Jia, Daniel Campos and Aurick Qiao |
| Four-session research inspiration | Thanks to [Ash (@ashhart)](https://github.com/ashhart) for [HorizonKV](https://github.com/ashhart/HKV). Its [four-session experiment](https://github.com/ashhart/HKV/blob/main/reports/phase8_qwen4_35b_mem_receipt.json) motivated our test. The queued tests used Seppia’s FP8 snapshots. The [active-agent tests](LONG-CONTEXT.md) used modified Seppia resident INT8 KV backed by RAM. No HKV code was incorporated. |

**Our work here** includes the [serving changes, Tune28+ adaptive verification and CUDA specializations, PREFIX43 checkpoint policy and fixed policy selection](PATCHES.md), the [scorers](https://github.com/Vibin6up/Qwen4seppia-500/releases/tag/tune28-v1), build recipes, synthetic workloads and comparisons. [Strata](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) provided a separate comparison engine. [SharedPLE](https://github.com/Vibin6up/Qwen4-SharedPLE) is a related project for multiple processes. The four-client run used a single model process.

<details>
<summary>Libraries and further acknowledgments</summary>

The [pinned engine’s third-party notices](https://github.com/zengjiajun0623/seppia/blob/f49050c08155100b75aa36db20d98ace8dd0c985/THIRD_PARTY_NOTICES.txt) cover [cpp-httplib](https://github.com/yhirose/cpp-httplib), [libwebp](https://github.com/webmproject/libwebp), the [llama.cpp](https://github.com/ggml-org/llama.cpp) Jinja runtime, [nlohmann/json](https://github.com/nlohmann/json), [spdlog](https://github.com/gabime/spdlog) with [fmt](https://github.com/fmtlib/fmt), [stb_image](https://github.com/nothings/stb), [utf8proc](https://github.com/JuliaStrings/utf8proc), [XGrammar](https://github.com/mlc-ai/xgrammar) and runtime libraries. See [Seppia’s research references](https://github.com/sfumato-ai/seppia#references--credits) for the wider lineage. Our [setup](REPRODUCE.md) also uses [NumPy](https://github.com/numpy/numpy), [CMake](https://github.com/Kitware/CMake), [Ninja](https://github.com/ninja-build/ninja) and [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit).

</details>

## Where the speed comes from

DFlash2 proposes a tree of next tokens. We score early branches using two tiny learned models and choose four or eight rows to verify based on how much the extra branches could add. Custom CUDA kernels reduce the cost of that pass. For long prompts, a second checkpoint lets the engine reuse text before a late edit.

| Earlier matched experiment | Reference | Tuned | Result |
|---|---:|---:|---:|
| Chat vs fastest stock Seppia v0.8.0 configuration tested | 214.45 tok/s | **261.98 tok/s** | +22.2% |
| Chat vs Strata v0.2.37 on the same GGUF | 176.80 tok/s | **259.34 tok/s** | +46.7% |
| First content after late changes at 28K | 4.411 s | **0.633 s** | 85.6% less waiting |

Each row comes from its own comparison. The four Tune28+ launches in the Seppia panel averaged **651.41 tok/s on Python**. Our public build peaked at **349.30 tok/s on one chat**, with two of 60 chats at or above 300. Sustained 300 in conversation remains open. The 500 in the repo name is our longer-term goal.

## Try the earlier 250 W single-stream build

Tested on native Linux, CUDA 13.5, Ryzen 9 9950X, 64 GB RAM. You need a CUDA C++20 toolchain, CMake 3.28+, Ninja, Python 3.11+ with NumPy and about 50 GB free for inputs and builds. [Setup and troubleshooting](REPRODUCE.md) covers prerequisites, lighter settings and how to compare against both baselines.

**License** · The modified Seppia code is subject to [Business Source License 1.1, ScrapeGraphAI Inc. (Sfumato AI)](patches/LICENSE). Review its production conditions and the [model terms](REPRODUCE.md) before use.

```bash
git clone https://github.com/Vibin6up/Qwen4seppia-500.git
cd Qwen4seppia-500
python3 tools/verify_results.py     # offline, no GPU or model required
SM=86 JOBS=4 bash tools/build.sh daily
python3 tools/assets.py fetch       # large, checksum-verified downloads
nvidia-smi -L
python3 tools/serve.py daily --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx --ctx 262144
```

Replace the placeholder with a full **idle GPU UUID**. The server listens on `http://127.0.0.1:18500/v1`. In a second terminal, from the repo root, run `python3 tools/bench.py full runs/first.jsonl`. Use the [reproduction guide](REPRODUCE.md) for a fair test.

**Using a coding agent?** Give it this request.

> Read AGENTS.md and REPRODUCE.md. Check my hardware, verify the published numbers offline, then run the target-only, stock hybrid and daily profiles on one available GPU with the same settings. Show chat, code, latency, memory and correctness side by side. Keep existing services running.

The recipe pins **UD-IQ4_XS**, seven draft positions, FP8 KV, INT8 dense/draft/vision settings, 2,048-token prefill chunks and a 262,144-token configured ceiling. Context capacity is separate from tested prompt length. Some kernels specialize for the 3090. We welcome repeat measurements from other cards.

[Patch-by-patch results](PATCHES.md) · [24 earlier launches](results/launches.csv) · [88 checkpoint measurements](results/prefix.csv) · [Original WSL benchmark](checkpoint-benchmark.md)
