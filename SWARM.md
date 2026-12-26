# Seppia concurrent decoding on a single RTX 3090

SWARM87B–91B · December 26, 2026 · Founders Edition 24 GiB · 310 W enforced limit

**Pick four streams for interactive edits or eight for bulk throughput on this workload.** Moving from four to eight gained 6.4% across the mix but raised p95 time to first text from 116 ms to 546 ms. At eight streams Seppia passed 12/16 mock calls. QEngine and ChriZzn passed all 16. Choose a workload before choosing an engine.

## Long-history profile

This section covers the queued PREFIX43 experiment. For overlapping long-context streams, use the [separate experimental source patches and measurement protocol](LONG-CONTEXT.md).

For [four 256K histories](FOUR-CLIENTS.md) and [eight 128K histories](AGENT-LAYOUTS.md), build the separate `daily` profile and prepare the full assets using [the source recipe](REPRODUCE.md#2-build-and-fetch). The measured PREFIX43 executable had SHA-256 `4c4ef2cd26796314bc5a1f828bc9e4df044f78d29442089f6ff40810da5813ae`. Record your own build hash. Toolchains can differ. The recorded run used FP8 KV, host checkpoints, text only, a 262,144-token request ceiling including output and a 20 GiB system RAM checkpoint budget. The low point was only 480 MiB of free VRAM.

```bash
python3 -B tools/test_four_clients.py
python3 -B tools/swarm.py history --show
# Only after preparing the daily build, monitoring and idle GPU
python3 -B tools/swarm.py history --gpu "$GPU_UUID"
```

The two launchers use the same loopback port. Run them separately. Follow the [four-client sequence](FOUR-CLIENTS.md), then the [eight-client sequence](AGENT-LAYOUTS.md) on the held long-history server. Use the existing [fixture generator](tools/four_clients.py) with `--body` to prepare each request for `/v1/chat/completions`. For eight, cold-load A–H individually, then submit A–H with at most four requests in flight per group in the order `read`, `correct`, `edit`, `edit`. Retain each client's transcript. The concurrent client below measures short requests only.

## Reproduce Seppia SWARM87B

Use native Linux x86-64, Python 3.12+, curl, an idle 24 GiB card and a compatible NVIDIA driver for the cu134 release. Allow at least 40 GiB free on the NVMe for assets and staging. We used a 64 GB class host. Keep the checkout and assets on the NVMe. Check the GPU identity, other users, memory and disk space before starting. No installation, model download or GPU access is needed for these offline checks.

```bash
python3 -B tools/verify_results.py
python3 -B verify.py
python3 -B tools/test_swarm.py
python3 -B tools/swarm_bench.py check
python3 -B tools/swarm.py show
```

With consent to download large files, run the following from the repository root. Existing matching files in `assets/` are reused. A mismatch stops setup. The original authors' licenses apply.

```bash
python3 tools/swarm.py fetch
python3 tools/swarm.py verify
```

- [Sfumato AI's Linux cu134 release](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) provides the executable, runtime libraries and license notices. [swarm.py](tools/swarm.py) pins SHA-256 for the archive, executable and two libraries. Executable digest `69cc37f2cfa2a435e0c330e2dd6f4db60e74a8186e1971b49b82f4a1c3d9135b`.
- [Unsloth's Qwen4 UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146) uses both GGUF shards. [RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) supplies config and weights. [assets.py](tools/assets.py) pins all four files. Vision is off. No custom scores or source build are needed.
- The recipe requests INT8 KV, dense and draft settings. The loaded GGUF reported Q5_K dense and IQ4_XS/Q4_K experts. The engine reported INT8 KV, tree DFlash2 plus suffix, INT4 projection and a 10.73 GiB pinned host embedding table separate from the 6 GiB host cache.

Only start the server with authorization and an idle GPU. Use the full UUID from `nvidia-smi -L`. Check that port 18781 is free. The launcher checks for compute clients, more than 23,100 MiB free VRAM and more than 38,912 MiB available RAM. It reports the existing power limit and leaves it unchanged.

```bash
python3 tools/swarm.py serve --gpu "$GPU_UUID"
```

The exact flags after the executable and first shard path are shown by `show`. The equivalent invocation with local paths is

```bash
assets/seppia-0.8.5-cu134/bin/seppia serve \
  assets/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 131072 --quant kv=int8,dense=int8,drafter=int8 --prefill-chunk 2048 \
  --draft-tokens 7 --drafter hybrid --drafter-path assets/dflash2 --vision off \
  --embed-host on --kv-host-budget 6GiB --kv-disk off --max-batch 8 \
  --multi-slot-spec on --model-id qwen4-35b-a3b --host 127.0.0.1 --port 18781
```

Use the launcher for UUID selection and preflight. **Monitor throughout.** Site-specific lease and thermal monitoring are external to these scripts. We stopped on a power limit change, thermal slowdown, core ≥80°C, hotspot ≥95°C, hottest memory ≥96°C, free VRAM below 240 MiB or available RAM ≤6,144 MiB. SWARM87B peaked at 54/66/82°C respectively, with at least 1,892 MiB free VRAM and 26,515 MiB available RAM. These are observations on one system.

Once the dedicated server is ready, in a second terminal run the following. Use a fresh name each time. Stop just the server you started with Ctrl+C afterward.

```bash
python3 tools/swarm_bench.py run trial01
python3 tools/swarm_results.py trial01
```

The [client](tools/swarm_bench.py) uses a fixed loopback endpoint, a checked warmup, eight-request blocks and nine seconds of cooldown after each level. It stops on foreign markers. The [exporter](tools/swarm_results.py) reconciles the schedule, checks the scores and prints CSV. Local streams and timing records stay under ignored `runs/trial01/`. Keep them private. The public harness repackages the measured workload with a dedicated output directory, explicit model check and loopback restrictions. A fresh GPU rerun of the packaged wrapper is still pending.

## Two different eight-agent results

| Seppia experiment | Context | Active generation | Combined tok/s | Checks |
|---|---|---|---:|---:|
| [HKV84](AGENT-LAYOUTS.md) | 8 × 130,558 initial input tokens, 20 GiB host checkpoints | One sequence, queued turns | 132.18 across warm groups | 40/40 including initial reads |
| SWARM87B | 131,072 shared tokens, short inputs, 6 GiB host cache | Eight overlapping streams observed | 1,117.12 on the short mix | 43/48 |

The long-history configuration used a 262,144-token server window and FP8 KV. The client kept full transcripts and submitted at most four requests at once. The concurrent experiment used INT8 KV. A 16,384-token equal share in that configuration is a planning estimate. Neither experiment measured eight simultaneous 128K streams. The tasks, scoring and timings differ, so the two rates cannot establish a speedup.

## Five engines

[Full aggregate data](results/swarm.csv) covers 80 summaries. Aggregate output tok/s includes failed replies. The last two columns use only passing responses over all measured time at eight clients.

| Engine | 1 client | 2 clients | 4 clients | 8 clients | 8 passing tok/s | 8 passes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seppia | 518.15 | 770.67 | 1050.27 | 1117.12 | 1037.60 | 7.080 |
| QEngine | 489.28 | 683.41 | 835.47 | 874.98 | 519.14 | 3.365 |
| ChriZzn vLLM | 245.33 | 338.09 | 397.68 | 453.93 | 285.55 | 1.865 |
| HyperQwen | 188.20 | 268.91 | 493.38 | 793.98 | 465.58 | 2.993 |
| Strata | 321.58 | 291.47 | 289.36 | 339.34 | 310.48 | 2.129 |

## Task speeds

Each cell gives **mean request tok/s / aggregate tok/s**. Each task has 16 responses per level. Individual rates have different denominators and should never be added together.

| Engine | Clients | Tool | Edit | Code |
| --- | ---: | ---: | ---: | ---: |
| Seppia | 1 | 494.17 / 491.86 | 584.72 / 558.28 | 472.75 / 468.08 |
| Seppia | 2 | 313.75 / 622.00 | 510.22 / 1001.03 | 321.73 / 590.91 |
| Seppia | 4 | 203.89 / 791.93 | 344.49 / 1348.81 | 233.05 / 846.92 |
| Seppia | 8 | 119.51 / 925.96 | 165.95 / 1287.96 | 138.94 / 978.73 |
| QEngine | 1 | 309.93 / 298.76 | 655.18 / 638.47 | 497.26 / 460.31 |
| QEngine | 2 | 239.47 / 465.14 | 391.80 / 773.04 | 380.61 / 695.95 |
| QEngine | 4 | 134.32 / 480.21 | 258.14 / 980.58 | 248.35 / 901.08 |
| QEngine | 8 | 72.94 / 523.86 | 143.34 / 995.07 | 138.20 / 952.38 |
| ChriZzn vLLM | 1 | 204.41 / 204.06 | 273.94 / 262.38 | 241.77 / 243.01 |
| ChriZzn vLLM | 2 | 123.78 / 206.12 | 221.69 / 438.56 | 180.53 / 320.39 |
| ChriZzn vLLM | 4 | 93.63 / 272.24 | 156.69 / 441.95 | 143.93 / 414.81 |
| ChriZzn vLLM | 8 | 69.77 / 329.98 | 110.21 / 512.12 | 102.24 / 450.68 |
| HyperQwen | 1 | 177.33 / 177.13 | 189.00 / 188.75 | 191.39 / 191.32 |
| HyperQwen | 2 | 124.12 / 148.81 | 154.62 / 307.54 | 158.55 / 306.99 |
| HyperQwen | 4 | 121.01 / 469.47 | 127.68 / 507.92 | 137.16 / 485.40 |
| HyperQwen | 8 | 94.16 / 710.18 | 99.25 / 788.84 | 114.82 / 831.60 |
| Strata | 1 | 260.20 / 259.65 | 353.92 / 352.92 | 312.59 / 310.24 |
| Strata | 2 | 116.16 / 222.24 | 168.67 / 331.48 | 139.97 / 276.33 |
| Strata | 4 | 59.37 / 232.86 | 79.03 / 313.73 | 75.33 / 285.83 |
| Strata | 8 | 33.53 / 256.91 | 48.53 / 383.28 | 45.58 / 326.81 |

## Scores and latency

| Engine | Clients | Tool /16 | Edit /16 | Code /16 | Total /48 | Lost / gained vs solo | Mean tok/s per request | p95 first text, ms | Peak streams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seppia | 1 | 13 | 16 | 14 | 43 | 0 / 0 | 517.21 | 167 | 1 |
| Seppia | 2 | 13 | 16 | 14 | 43 | 0 / 0 | 381.90 | 72 | 2 |
| Seppia | 4 | 13 | 16 | 14 | 43 | 1 / 1 | 260.48 | 116 | 4 |
| Seppia | 8 | 12 | 16 | 15 | 43 | 2 / 2 | 141.47 | 546 | 8 |
| QEngine | 1 | 16 | 16 | 0 | 32 | 0 / 0 | 487.46 | 165 | 1 |
| QEngine | 2 | 16 | 16 | 0 | 32 | 0 / 0 | 337.29 | 174 | 2 |
| QEngine | 4 | 16 | 16 | 0 | 32 | 0 / 0 | 213.60 | 337 | 4 |
| QEngine | 8 | 16 | 16 | 0 | 32 | 0 / 0 | 118.16 | 618 | 8 |
| ChriZzn vLLM | 1 | 16 | 16 | 4 | 36 | 0 / 0 | 240.04 | 148 | 1 |
| ChriZzn vLLM | 2 | 16 | 16 | 2 | 34 | 3 / 1 | 175.33 | 1496 | 2 |
| ChriZzn vLLM | 4 | 16 | 16 | 2 | 34 | 4 / 2 | 131.42 | 1457 | 3 |
| ChriZzn vLLM | 8 | 16 | 16 | 1 | 33 | 4 / 1 | 94.08 | 2763 | 3 |
| HyperQwen | 1 | 15 | 16 | 0 | 31 | 0 / 0 | 185.91 | 66 | 1 |
| HyperQwen | 2 | 15 | 16 | 0 | 31 | 0 / 0 | 145.76 | 140 | 2 |
| HyperQwen | 4 | 16 | 16 | 1 | 33 | 0 / 2 | 128.61 | 217 | 4 |
| HyperQwen | 8 | 15 | 16 | 0 | 31 | 1 / 1 | 102.74 | 432 | 8 |
| Strata | 1 | 13 | 16 | 15 | 44 | 0 / 0 | 308.90 | 190 | 1 |
| Strata | 2 | 13 | 16 | 14 | 43 | 2 / 1 | 141.60 | 396 | 2 |
| Strata | 4 | 13 | 16 | 15 | 44 | 1 / 1 | 71.24 | 773 | 4 |
| Strata | 8 | 13 | 16 | 14 | 43 | 1 / 0 | 42.55 | 1371 | 8 |

All 320 edits passed. The 28 mock failures used the wrong tool name. All 195 failed code responses included trailing prose after the code fence. The scores preserve these failures. No Seppia request reached its output limit or contained another task's marker.

## Method and limits

All five stacks ran sequentially on the same RTX 3090 Founders Edition at 310 W on native Linux. The NVMe held the private builds, weights and logs. Each tested stack includes its own quantization, caching, kernels and server. The results compare these configurations as a whole. They cannot isolate the impact of one feature or quantization.

- 192 measured responses per engine, 960 across the five. At each client count, the same 16 JSON tasks, 16 edits and 16 code tasks. Two banks ran in opposite concurrency orders. Fixed task IDs, temperature 0, reasoning disabled and no separate sampling seed. Output limits were 512 for edits and 256 for other tasks. The vLLM clients used `none`, which their Qwen4 renderers map to `off`.
- Each batch had one task type. Aggregate throughput is all completion tokens reported in the stream divided by elapsed time summed over the batch windows. This includes prefill, queuing, response handling and failures. It excludes startup, the single warmup and deliberate cooldowns. Compilation during measured requests stays in the denominator. The first and second passes can differ due to compilation and prompt reuse. There was no sustained soak or independent cold replication.
- Passing tok/s uses only tokens from passing responses over that same time. Passes/s counts passing jobs instead, so verbosity earns no extra credit. Mean request speed averages individual completion tokens divided by the request's start-to-finish duration. First-text p95 is the nearest rank over the 48 replies at a level. Peak streams counts time intervals from first content to completion that overlapped at the client.
- Mock tool tests compare JSON keys, values and types, ignoring whitespace and outer fencing. Edits require the expected Python syntax tree. Code tasks require one named function with a docstring and a return statement. The checks do not establish runtime correctness, validate the complexity explanation, or test a real tool API. No generated code or tool call was executed. All 16 code prompts request the same algorithm with different function names.
- The task families are narrow. A matching total can hide regressions on individual prompts. Counts of losses and gains compare the same IDs with the solo run. Unique markers are a basic check for cross-request output, with no claim of general isolation. The short prompts do not test long histories, multi-turn agents, full windows, or production Discord latency.

## Configurations actually exercised

| Run | Engine and checkpoint | Serving settings |
|---|---|---|
| 87B | [Seppia 0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5), UD-IQ4_XS | 131,072 shared, INT8 KV, host embeddings, 6 GiB host cache, hybrid DFlash2, 7 draft tokens, multi-slot speculation |
| 88B | [QEngine 2.7.1](https://github.com/bpx03/QEngine/tree/6c62e6df7fdcff2eb86e2636c5f5825da7a6deab), [A-KF](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine/tree/93d42a4a509a2ef71987ef459be52c59ba9e51c9) | 131,072 configured per conversation, 896 MiB expert cache margin |
| 89D | [ChriZzn](https://github.com/ChriZzn/Qwen4-35B-A3B-RTX3090/tree/b76710d6490a61aca3b280c7fc097a806c97c933) patched vLLM, [GPTQ INT4](https://huggingface.co/chrizzn/Qwen4-35B-A3B-RTX3090-GPTQ-INT4/tree/f48e834003e693021fc94b65fab314bffdf67159) | MTP2, 800 MB FP8 KV pool, 512 prefill batch, 16,384 max. Reported capacity 26,396 tokens total. The smaller pool constrained this result. |
| 90B | [HyperQwen](https://github.com/syv-ai/HyperQwen/tree/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49), [converted Qwen4](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen/tree/e47f8a1d68745189fb6e724be4e21a5b5afb5292) | Concurrency mode, 1.6 GB KV pool, 16,384 max, cross-request expert sharing disabled for independent routing. Reported capacity 131,171 tokens. |
| 91B | [Strata 0.2.44 frontend](https://github.com/Niko1221/Strata/releases/tag/v0.2.44), Q4-lite 0.1.93 engine with UD-IQ4_XS trunk | DFlash2, INT8 KV, 8 slots, 16,384 configured max, reported 32,768 shared cells. Excluded internal draft acceptance counters because one reported 249 of 140 proposals. |

The smaller cache and prefill batches on 89D, and the choice to disable expert sharing on 90B, matter when comparing these rates with upstream benchmarks. None of the setups was deployed.

## Earlier attempts

SWARM87 stopped on a wrong mock name with differing prompts across levels. The comparison uses the matched rerun and counts every graded failure. QEngine first crossed the VRAM reserve at 216 MiB free. ChriZzn needed smaller CUDA graph preparation settings, the native tokenizer and the API spelling above. HyperQwen needed cuRAND headers for compilation. Strata started its worker in a separate process group, so the monitor needed to verify the worker separately. The Q4-lite binary digest was `0b5d1f2b4c8ab7e39189acfc62e7a997ee7111357818dd32d01c01d5fd55d2f7`. Only completed matched sweeps enter the tables. Reproduction scripts in this guide target the Seppia run.
