# Qwen4 × Seppia on one RTX 3090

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
