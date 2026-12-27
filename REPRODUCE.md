# Run the same experiment

For the **275 W Lane134 experiments**, use the [build and replay guide](LANE134.md) and [nine-profile scorecard](SCORECARD.md).

For the **310 W concurrent benchmark**, use [the separate Seppia v0.8.5 release and swarm recipe](SWARM.md).

This recipe targets **one user, one stream and one NVIDIA GPU**. It builds Seppia from source. There is no Python framework in the inference loop. Python handles setup, local requests and measurement.

## 1. Check the host and the evidence

Our reference machine ran native Ubuntu 26.04.1 on a Ryzen 9 9950X with 64 GB RAM and 24 GiB RTX 3090 cards. Each card had a **250 W power limit**. PUBLIC55 used one card for all three builds. We compiled for Ampere SM 86 with CUDA 13.5. Record your existing power limit with your results. No power, driver or service changes are part of the recipe.

Use Linux, a working CUDA toolkit and compatible C++20 host compiler, CMake 3.28+, Ninja, Bash, curl, GNU tar, patch, sha256sum and Python 3.11+ with NumPy. Allow roughly 35 GB for model inputs including derived rows, plus build and run space. Start with 50 GB free. On our host the PLE table alone used about 10.7 GiB of pinned system RAM. VRAM is a separate constraint.

```bash
git clone https://github.com/Vibin6up/Qwen4seppia-500.git
cd Qwen4seppia-500
python3 tools/verify_results.py
python3 verify.py
nvidia-smi --query-gpu=name,uuid,memory.free,compute_cap,power.limit --format=csv
nvcc --version
cmake --version
df -h .
free -h
```

Read [Seppia's license](patches/LICENSE) and the model terms for [Unsloth Qwen4](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/d49b0dd682459a960efb39c685a03179c0d7d146) and [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) before downloading. Use an isolated Python environment if necessary.

## 2. Build and fetch

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy
SM=86 JOBS=4 bash tools/build.sh daily
python3 tools/assets.py fetch
python3 tools/assets.py verify
```

Set `NVCC=/absolute/path/to/nvcc` if it is outside PATH. For another supported architecture use its compute capability without the dot as SM. Results on other architectures are unverified. Some fast paths require exactly 82 SMs. The build downloads a [pinned Seppia fork](https://github.com/zengjiajun0623/seppia/tree/f49050c08155100b75aa36db20d98ace8dd0c985), checks the archive digest and applies the patches with zero fuzz. Use `SOURCE_ARCHIVE=/absolute/path/to/archive.tar.gz` for an identical cached archive. Each build requires a fresh `runs/<profile>` folder. Preserve earlier attempts by moving that folder aside.

[assets.py](tools/assets.py) lists every filename, source revision and SHA-256. Reuse local files by putting them under `assets/` at those paths before fetching. Existing mismatches stop the process. The installer downloads two UD-IQ4_XS shards, the F16 projector, the DFlash2 config and weights, and [two small synthetic-trained scorers](https://github.com/Vibin6up/Qwen4seppia-500/releases/tag/tune28-v1). It reconstructs `rows.f16` from the Q6_K output matrix in chunks, then checks all 1,017,118,720 bytes by digest. No training is required. Use `fetch --stock` for a stock-only run without scores or rows.

## 3. Start one server

Choose an idle GPU by its full UUID. Check with whoever owns the machine for reserved cards and on-demand services. The launcher checks for current compute processes. It cannot reserve a shared GPU for you.

```bash
export GPU=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx  # replace with full UUID
python3 tools/serve.py daily --gpu "$GPU" --ctx 262144 --dry-run
python3 tools/serve.py daily --gpu "$GPU" --ctx 262144
```

The default context window is 262,144 tokens (256K). The commands above set it explicitly to match PUBLIC55. The launcher checks the assets on every start. It binds to loopback on port 18500. Wait for the model list, then run this in another terminal from the checkout.

```bash
curl -fsS http://127.0.0.1:18500/v1/models
python3 tools/bench.py full runs/daily-first.jsonl
```

For chat clients use `http://127.0.0.1:18500/v1` and model ID `qwen4-35b-a3b`. Use one client and disable reasoning to match the test. Keep this experimental server local. The patched CUDA code uses process-global state and assumes one sequence. It can abort on unsupported shapes. Do not use as a shared or unattended service.

## 4. Compare on your own card

Stop each foreground server you started with Ctrl-C before starting the next. Keep context, image settings, GPU and client fixed. Start a fresh server for each row. Run the client **once per launch** and give each output a new name. Use the same SM and compiler for both builds.

```bash
SM=86 JOBS=4 bash tools/build.sh stock
```

| Sequence | Server arguments after `python3 tools/serve.py` | Client in second terminal |
|---|---|---|
| Target only | `stock --gpu "$GPU" --no-drafter` | `python3 tools/bench.py full runs/target.jsonl` |
| Add hybrid DFlash2 | `stock --gpu "$GPU"` | `python3 tools/bench.py full runs/hybrid.jsonl` |
| Tuned bundle | `daily --gpu "$GPU"` | `python3 tools/bench.py full runs/tuned.jsonl` |

Repeat in reverse order to check for heat and clock drift. Do not combine different prompt mixes. The stock build here is the unpatched fork at the pinned revision. The separate v0.8.0 comparison used a different upstream revision.

To measure long edits, build `bash tools/build.sh tune28` and compare `tune28` against `daily` using `python3 tools/bench.py prefix runs/edits-A.jsonl` and a fresh output for B. Use at least 32,768 context. The fourth build, `replay`, preserves the research policy exactly for a **single 193-request full suite**. It aborts once its finite policy is exhausted. Never use replay for normal chat.

## Adapting to a different machine

- For less memory try `--ctx 32768 --text-only` on **each** server and use the `core` client. This removes image probes and other extras. Smaller context helps only with cache usage. The weights, host table and drafter still have to fit. If needed try target-only stock. There is no validated low-VRAM substitution for this tuned model.
- For more memory test longer prompts separately. The 262,144 setting is an allocation ceiling. It does not demonstrate quality or speed at that length.
- Keep the seven draft positions, target, projection rows and drafter together. Do not swap quantizations under the recorded hashes. Avoid inherited Seppia environment overrides. For a new port, start at stock and recheck output behavior after each change.
- In case of an error keep the partial file. Check CUDA architecture, compiler, free memory, input hashes, port, and server logs. Preserve the original run and use a fresh path. Never publish raw client logs containing private outputs.

See [measurements](BENCHMARKS.md) for counting rules and [the patches](PATCHES.md) for the changes behind each profile.
