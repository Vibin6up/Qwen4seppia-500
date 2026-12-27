# Qwen4 × Seppia on one RTX 3090

We assembled the single-stream experiment on top of [Sfumato AI’s Seppia](https://github.com/sfumato-ai/seppia), using [Zeng Jiajun’s fork](https://github.com/zengjiajun0623/seppia). Our additions focus on RTX 3090 tuning, checkpoint retention, serving and measurement. [Upstream credits and our changes](#upstream-credits-and-our-changes)

## Concurrent long histories at 310 W

**Four 256K or eight 128K agents streamed together on one RTX 3090 Founders Edition.** Both layouts used a shared 1,048,576-token pool with Qwen4-35B-A3B UD-IQ4_XS and an experimental Seppia v0.8.5 build. Every follow-up group showed overlapping output from all clients.

### Bounded speculative decoding after restoration

| Agents × budget each | Mean worker tok/s | Warm aggregate tok/s | Change vs direct | Exact long | Prefix hits | Short checks |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 256K | 62.241 | **237.913** | +27.7% | 20/20 | 16/16 | 11/12 |
| 8 × 128K | 30.579 | **240.083** | +16.7% | 40/40 | 32/32 | 23/24 |

The [draft restoration patch and reproduction notes](DRAFT-RESTORE.md) cover saving DFlash2 state with the target checkpoint, linear verification and a larger shared resident window. Both layouts missed the same short coding case. The eight-client control passed that case. Short throughput also fell. These are single synthetic trials, and quality parity remains unproven.

### Direct decoding controls

| Concurrent agents | Budget each | Initial tokens each | Mean worker tok/s | Aggregate tok/s | Long checks | Warm prefix hits | Short checks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 256K | 261,644 | 47.877 | **186.346** | 20/20 | 16/16 | 11/12 |
| 8 | 128K | 130,558 | 26.123 | **205.765** | 40/40 | 32/32 | 24/24 |

Warm rates include waiting and input processing across four follow-ups. Initial fills took 247.08 s and 194.87 s respectively. One short coding answer hit the length cap. **The 1,117.12 tok/s result below used short prompts.** We have yet to reach 1,000 tok/s on these near-full histories. The two controls used direct decoding after long cache hits. Earlier speculative builds faulted.

[See per-task and per-worker speeds, failures, patches and reproduction steps](LONG-CONTEXT.md)

## Long histories at 310 W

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

**Short prompts only.** The following results use a different executable and workload.

**We did it! 🚀 Seppia broke 1,100 aggregate tok/s on a single RTX 3090**

On December 26, 2026, one **24 GiB RTX 3090 Founders Edition with a 310 W limit** generated 6,785 output tokens in 6.07365 measured seconds at eight clients. This was **stock [Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5)** with Qwen4-35B-A3B UD-IQ4_XS, hybrid DFlash2 and multi-slot speculation. Our contribution was the configuration, matched workload and measurement. This run used no Tune28+ patches.

| Active clients | Shared pool (tokens) | Mean request tok/s | Aggregate tok/s | Passing tok/s | First text p50 / p95 (ms) | Checks |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 131,072 | 517.21 | 518.15 | 474.19 | 47 / 167 | 43/48 |
| 2 | 131,072 | 381.90 | 770.67 | 705.11 | 67 / 72 | 43/48 |
| 4 | 131,072 | 260.48 | **1,050.27** | 962.05 | 112 / 116 | 43/48 |
| 8 | 131,072 | 141.47 | **1,117.12** | 1,037.60 | 199 / 546 | 43/48 |

**How much context can each agent use?** The speed test used short synthetic prompts in a shared 128K pool. Actual per-client limits and performance at those lengths remain unmeasured. The separate [eight-agent history test](AGENT-LAYOUTS.md) used **130,558 input tokens each**, a 20 GiB system RAM cache and one active sequence at a time. It passed 40/40 and delivered 132.18 tok/s across four warm groups. For simultaneous streaming on near-full histories, see [the separate million-token experiment](LONG-CONTEXT.md).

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
| Concurrent long histories | [Seppia v0.8.5](https://github.com/sfumato-ai/seppia/tree/v0.8.5) with our [host checkpoints and restored-decode controls](LONG-CONTEXT.md). [HorizonKV](https://github.com/ashhart/HKV) inspired the experiment. |
| Model and quantization | The Qwen team’s [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Unsloth’s UD-IQ4_XS GGUF and vision projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146). The four-client test disables vision. |
| Speculative decoding | [RadixArk’s Qwen4 DFlash2 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8), [Z Lab’s DFlash](https://github.com/z-lab/dflash) by [Jian Chen, Yesheng Liang and Zhijian Liu](https://arxiv.org/abs/2602.06036), and [SuffixDecoding](https://arxiv.org/abs/2411.04975) by Gabriele Oliaro, Zhihao Jia, Daniel Campos and Aurick Qiao |
| Four-session research inspiration | Thanks to [Ash (@ashhart)](https://github.com/ashhart) for [HorizonKV](https://github.com/ashhart/HKV). Its [four-session experiment](https://github.com/ashhart/HKV/blob/main/reports/phase8_qwen4_35b_mem_receipt.json) motivated our test. We used Seppia’s own FP8 snapshots in host RAM. No HKV code was incorporated. |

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

## Try it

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
