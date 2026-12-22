# Original checkpoint screen

Earlier experiment with its own test suite. See [current results](README.md) for Tune28+ and PREFIX43.

A single-stream benchmark for [Seppia](https://github.com/sfumato-ai/seppia) running Qwen4-35B-A3B on an RTX 3090. Our goal is sustained **500 generated tokens per second** on everyday coding and conversation while preserving answer quality. That goal remains open.

## First result · Faster replies after edits

Keeping one intermediate checkpoint let Seppia reuse the unchanged beginning of a long prompt after a late edit. We ran the same experimental binary with the feature enabled and disabled, using the same weights, prompts and sampling settings.

| Measurement | Disabled | Enabled | Time saved |
|---|---:|---:|---:|
| 16K edited prompt, first token | 2.256 s | 0.590 s | 74% |
| Same edit, full 256-token reply | 2.947 s | 1.278 s | 57% |
| All six requests in the 16K sequence | 13.633 s | 8.671 s | 36% |
| All seven requests in the 28K sequence | 27.579 s | 12.446 s | 55% |

**The gain came from reading fewer input tokens.** Short coding decode averaged 433.0 tok/s with the feature disabled and 433.9 enabled. The four late lookups at 28K took about 0.64 s each with the checkpoint and 4.04 s each without it. Edits before the checkpoint forced a full reread.

All 26 paired output hashes matched. Both runs failed the same five strict checks across the two suites, including truncated replies and extra formatting. These are single observations on synthetic inputs, with one launch per condition in a fixed order. We did not execute generated code or establish general quality equivalence.

[Read the experimental setup, algorithm and limitations](observations.md) · [Inspect the measurements](results/)

## Verify the results offline

Use Python 3.10 or newer. All scripts use the standard library. No GPU or model download is required to inspect the recorded results.

```sh
python3 verify.py
python3 compare.py results/control1.jsonl results/retain1.jsonl
```

The verifier checks the record checksums, prompt alignment, output hash agreement, prefix reuse and paired times. Published records omit generated text. The hashes allow comparison across runs. Recomputing a response hash requires the original response or an identical generation.

## Run the benchmark

Bring a local OpenAI-compatible server exposing `qwen4-35b-a3b` on loopback. It must support chat completions, streaming token usage and at least 29K tokens of usable context for the longer checks. We used a 262,144-token configuration with vision enabled. The experimental cache change is described in the observations and is not bundled with this benchmark.

Start with a fresh server cache for each condition. Run the validation immediately after the main screen on that same server. Use a new output directory for each run. These files contain generated text and are ignored by Git.

```sh
mkdir -p runs/reference
python3 screen.py 18500 runs/reference/main.jsonl
python3 validate.py 18500 > runs/reference/checks.jsonl

# Restart the server with the candidate configuration and a fresh cache.
mkdir -p runs/candidate
python3 screen.py 18500 runs/candidate/main.jsonl
python3 validate.py 18500 > runs/candidate/checks.jsonl
python3 compare.py runs/reference/main.jsonl runs/candidate/main.jsonl
python3 verify.py runs/reference runs/candidate
```

The 17-request screen includes a warmup, code, prose, a sampled story, short-answer checks and long-context edits. The nine additional checks revisit the short answers and test revised values across an unrelated turn. Match weights, context, service flags and prompts. For a stronger result, repeat in alternating orders on fresh workloads.

### Reading the metrics

- **First token** is the time to the first streamed content or reasoning delta. Reasoning was disabled for this screen.
- **Decode** divides completion tokens minus one by the time between the first and last content-bearing events. Server buffering can affect this number. The comparison omits outputs shorter than 128 tokens from speed summaries.
- **Elapsed** includes prompt processing and generation. Sequence totals sum the client request times, excluding model startup and pauses between requests.
- **Output hashes** use the decoded answer in the main screen. Validation strips outer whitespace first. The main screen hashes the serialized request body. Validation hashes the prompt text.
