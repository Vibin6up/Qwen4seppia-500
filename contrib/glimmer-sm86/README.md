# Exact sampled drafting for the Muse-Glimmer 1.5 SM86 runner

A patch for another project, kept here because it was written and measured during the December 2026 Hermes
research pass. It is not part of the Qwen4 build and `tools/build.sh` does not apply it.

| | |
|---|---|
| Applies to | `alesha-pro/Strata`, branch `muse-glimmer15-sm86`, commit `bf172658fe448c9697a03ee63ec41270eeee2924`, folder `engine/src/glimmer15/runner` (MIT licence, kept) |
| Patch | `sampled-draft.patch`, 322 lines, SHA-256 `3e8188bcbd44a8f7cc701e4c60beee9efaddc3a0d4858d0604232366b049d204` |
| Switch | environment variable `GLIMMER_SAMPLED_DRAFT=1`; off by default |
| Scope | one GPU, GGUF weights, DFlash-2 drafter loaded, requests without a grammar |

## What it changes

The runner as published drafts only at temperature 0. Any sampled request runs one target token per step, at about
52 tok/s on an RTX 3090 at 250 W. With the switch on, a sampled request stays in the drafted mode:

1. The graph ends after the 16-row verification. The soft cap that the serial path applies is applied to all 16 rows.
2. The host reads row 0, samples it with the serial sampler and the request's own random generator, and compares the
   result with the draft token. It reads the next row only after a match, and stops at the first mismatch, a stop
   token, row 16 or the token budget.
3. The sampled tokens go to the commit kernel, which is unchanged. The host checks that the device committed exactly
   what it sampled; otherwise the runner exits with `sampled commit mismatch`.

One random draw is used per committed token, in order, so for the same seed the output is the token sequence the
serial sampler produces, provided the scores of a row do not depend on how many rows were computed with it.
`GLIMMER_SAMPLE_TRACE=FILE` appends one hash of the score row per sampled token in both modes, to test that.

## Measured (one RTX 3090 per arm, 250 W, IQ3_XXS target, Q4_K drafter, capacity 131,072)

Stream rate in tok/s, sampled at temperature 0.6, top-k 20, top-p 0.95.

| Workload | Switch off | Switch on |
|---|---|---|
| Chat, effort low | 52.0 / 54.2 | 116.2 / 120.5 |
| Code, effort low | 50.5 / 52.6 | 194.3 / 201.6 |
| Chat, thinking off | 52.5 | 79.4 |
| Code, thinking off | 51.9 | 319.0 |
| Chat, effort high | 50.9 | 171.8 |
| Code, effort high | 51.1 | 131.9 |

- Same-seed output (reasoning text, visible text, token count, finish reason) is identical with the switch off and on
  in 50 of 50 distinct sampled requests: 26,719 tokens, replies up to 2,651 tokens, two short replies after a
  28,400-token prompt, temperatures 0.6 and 1.0. That bounds the chance of a differing token at about 0.011% per
  token (95%); it does not prove that every long reply matches.
- The unmodified binary and the patched binary with the switch off give the same text in every greedy and sampled
  request compared. With the switch off the device code is the same as in the unmodified build.
- Greedy speed with the switch off: no cost shown; differences between runs follow card temperature. A cost well
  under 1% is not excluded.
- The thinking-off and effort-high rows were measured with the switch on only on the faster of the two cards
  (1–3% on equal work), so those ratios are slightly high.

## Not tested

- Bit equality of 1-row and 16-row scores (use the row trace above).
- Sampling without top-k, with top-p 1 or with min-p. Requests with a grammar. More than one GPU.
- Agent workloads with sampling.

## Files

- `sampled-draft.patch`: the change (four files in `runner/`).
- `test_sampled_draft.cpp`: host-side test. It links the runner's request library and compares the new row sampler
  with the original `sample()` for token and generator state, with a plain C++ copy of the commit rule. No GPU.
