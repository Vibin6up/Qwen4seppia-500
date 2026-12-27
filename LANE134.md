# Reproduce Lane134 on a single RTX 3090

[Scorecard](SCORECARD.md) · [Aggregate CSV](scorecard.csv) · [Measurement notes](LONG-CONTEXT.md) · [Modified Seppia source patch](patches/lane134.patch) · [Business Source License 1.1](patches/LICENSE)

This is the experimental build used for CACHE134 through the single-agent SOLO153B trial reported in the scorecard. It targets text-only Qwen4-35B-A3B on one ASUS Turbo RTX 3090 with a 275 W limit. Start with `solo256` for the shortest complete replay or `eight` for the 128K concurrency result.

## 1. Get the exact recipe

Use a fresh Linux checkout on local storage. The release also works from GitHub’s source archive. If you extracted the release archive, start inside it at the checksum step.

```bash
git clone --branch lane134-v1 --depth 1 https://github.com/Vibin6up/Qwen4seppia-500.git
cd Qwen4seppia-500
sha256sum -c LANE134.sha256
python3 tools/verify_lane.py
python3 -m unittest discover -s tools -p 'test_*.py'
python3 tools/lane134.py show eight
```

These checks use Python 3.11+ and the standard library. They require no GPU or weights. The verifier regenerates 184 prompt and target pairs across nine completed profiles. The CSV fingerprint hashes the concatenated hexadecimal SHA-256 values for the JSON message list and grading target in task then worker order. For short tasks the target fingerprint represents the unique run key. The checker also verifies the reported warm rates against elapsed time. Timing and accuracy remain observations from the original runs.

## 2. Build the modified engine

Use Bash, curl, tar, GNU patch, coreutils, CMake 3.28+, Ninja, a C++20 compiler and a compatible CUDA toolkit with nvcc. The benchmark executable was built for SM86 with CUDA 13.2 and GCC 13.3. Its SHA-256 was `94f831e392cc8250e0c22ec33d07cccf86f84d7da29a2fd30532d77c7c3474fc`. Toolchains and linker paths can change the binary digest. The release pins source and input bytes. It ships no executable or weights.

```bash
JOBS=3 bash tools/build_lane134.sh
```

The script downloads [Sfumato AI Seppia v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5), checks its archive digest and license, applies a single patch with zero fuzz and verifies the [13 changed files](patches/lane134.sha256) before building `runs/lane134/build/seppia`. Set `NVCC` to an absolute compiler path if needed. Set `SOURCE_ARCHIVE` to a local copy of the exact codeload tarball for an offline build. To inspect just the source, pass `--source-only` in another fresh checkout. Build attempts refuse to overwrite an existing `runs/lane134`.

**Modified Seppia, copyright © 2026 ScrapeGraphAI Inc. (Sfumato AI), under [Business Source License 1.1](patches/LICENSE).** Our changes include host checkpoint restoration for target and drafter, overlapping suffix work, bounded verification on restored histories, first-row page prefetch and timing diagnostics. Seppia provides the resident KV implementation. [Ash’s HorizonKV](https://github.com/ashhart/HKV) inspired this investigation. The patch contains no HKV code. Keep the earlier [Tune28+](PATCHES.md) patches and scorer downloads separate.

## 3. Verify the four model files

Review the [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146) and [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) terms before downloading. Budget about 50 GB of disk space for weights, source and build outputs. The fetch step checks existing files and downloads missing files. For local copies, put both GGUF shards in `assets/UD-IQ4_XS/` and the draft config and safetensors in `assets/dflash2/`. Names, revisions and hashes are in [assets.py](tools/assets.py).

```bash
python3 tools/lane134.py fetch    # large downloads, skip for a populated assets directory
python3 tools/lane134.py verify
```

## 4. Pick a profile and check the hardware

| Profile | Clients × budget | Shared pool | Server slots | Edit request |
|---|---:|---:|---:|---|
| solo256 | 1 × 256K | 1M | 4 | numbered |
| solo512 | 1 × 512K | 1M | 4 | numbered |
| solo1m | 1 × 1M | 1M | 4 | direct |
| solo2m | 1 × 2M | 2M | 4 | direct |
| solo3m | 1 × 3M | 3M | 4 | direct |
| pair1m | 2 × 1M | 2M | 4 | direct |
| quad512 | 4 × 512K | 2M | 4 | direct |
| four | 4 × 256K | 1M | 4 | numbered |
| eight | 8 × 128K | 1M | 8 | numbered |

K = 1,024 and M = 1,048,576 positions. The client reserves output space. In the 1M pool the workload determines the individual lengths. Larger pools also set the server’s per-request cap. The **solo2m and solo3m** probes exceed the model’s declared range. The 3M run left 349 MiB of VRAM at its lowest sample and required a 31.875 GiB host KV mirror. Allow about an hour for that replay. See [memory accounting](LONG-CONTEXT.md#what-fits-in-ram).

Use an idle, dedicated 24 GiB RTX 3090 with an existing 275 W limit, sufficient cooling, 64 GB system RAM or more and an unused loopback port 18781. We used native Linux, PCIe 4.0 ×16 under load, a Ryzen 9 9950X and DDR5. The launcher checks the full UUID, compute processes, power limit, available RAM and VRAM. It requires over 23,100 MiB free VRAM and over 38,912 MiB available RAM (50,176 for solo3m). It makes no power or service changes. Stop if the plan differs. Use a clean environment without custom Seppia overrides.

**Monitor throughout.** The portable launcher checks startup only. It omits our machine-specific process sandbox, service interlocks and external thermal monitor. Run on a trusted, isolated machine with synthetic data. Have an operator monitor memory chips, hotspot, core, GPU errors and free memory from before loading until shutdown. Our experiment stopped at 80 °C core, 98 °C hotspot, any memory reading at 95 °C, below 240 MiB free VRAM, at or below 4,096 MiB available RAM, conflicting workloads or GPU errors. Use stricter hardware limits where applicable. Do not run unattended.

## 5. Replay one profile

In terminal A, replace the UUID and choose the same profile in both terminals. The plan contacts the GPU. Serving rechecks the plan and runs in the foreground.

```bash
nvidia-smi -L
GPU=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
python3 tools/lane134.py plan eight --gpu "$GPU"
python3 tools/lane134.py serve eight --gpu "$GPU"
```

Wait for the server to be ready. In terminal B, from the same checkout, run the following.

```bash
python3 tools/lane_bench.py eight --manual
```

Start cool (core ≤55 °C and hottest chip ≤76 °C). Between groups the original runner waited at least three seconds, then required core ≤55 °C, chip ≤78 °C and hotspot ≤80 °C within two minutes. Use the manual pauses to check those conditions. Stop both client and server if limits are crossed. Stop the foreground server with Ctrl+C after the test and start a fresh one for each profile.

## 6. Compare your run

The client sends one unscored mock tool warm-up, three short groups, cold recall, then four warm groups. It streams locally with temperature zero, reasoning off and long seeds 8110 plus the zero-based worker index. It never executes generated text. All clients start each group together. Initial fills can be staggered by the engine. Four warm groups must show common streaming time across clients, exact answers and no more than 256 uncached tokens per request. Long mismatch, marker crossover, missing prefix, resident overflow or incomplete stream stops the run. Short errors stay in the result and cause a nonzero exit after timing.

The last JSON object under `runs/<profile>-<timestamp>.jsonl` gives the summary for a completed run. Compare `warm_tps`, `mean_worker_tps`, `cold_p50_first_s`, `p50_first_ms` and the separate task grades with [the scorecard](SCORECARD.md). Short checks are structural. Output lengths, timing and exact grades may vary. Keep failed runs. Avoid sharing raw logs.

The [launcher](tools/lane134.py) pins hybrid DFlash2 at seven draft tokens, INT8 KV/dense/drafter, host embeddings, 2,048-token prefill, 139,264 resident positions, one device checkpoint reservation and one host endpoint per slot. CUDA graphs, vision and disk KV are off. All experts stay in VRAM. The planner reserves 128 verification rows (112 with two neural slots for solo3m). The restored path separately bounds attention verification to 16 rows.
