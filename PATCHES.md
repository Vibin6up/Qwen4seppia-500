# What changed in Seppia

[Seppia, copyright © 2026 ScrapeGraphAI Inc. (Sfumato AI)](patches/LICENSE) is under Business Source License 1.1. The Seppia patches are modifications to that licensed work. Review the included terms and production use conditions. The upstream model files are distributed separately by their respective publishers.

The [build script](tools/build.sh) verifies and unpacks the same [source archive](https://github.com/zengjiajun0623/seppia/tree/f49050c08155100b75aa36db20d98ace8dd0c985) for each profile. The patches are cumulative in numeric order, with the exclusions below.

| Build | 01 | 02 | 03 | 04 | Purpose |
|---|:-:|:-:|:-:|:-:|---|
| stock | | | | | Pinned base, with or without hybrid drafting |
| replay | ✓ | ✓ | | | Bounded research reproduction only |
| tune28 | ✓ | ✓ | | ✓ | Tune28+ without the extra checkpoint |
| daily | ✓ | ✓ | ✓ | ✓ | Recommended single-user experiment |

### [01 · Serving and tools](patches/01-serving.patch)

Reconstructs the serving changes through `e7d41850f35a56a69224730171f5a476fbb88f5d`. These include automatic tool-call grammar, handling mentions and fenced code, avoiding registration of drafts past an answer, and reserving answer space when thinking. The launcher enables auto tool grammar and sets thinking share to 0.75. Our timed requests disable reasoning.

### [02 · Adaptive verification and CUDA](patches/02-tune28.patch)

This is the performance patch. Earlier benchmarks linked eight modified translation units ahead of the engine libraries. The public build compiles the changes directly into the source tree. Compiler, clock, ordering and sampling differences matter. Use PUBLIC55 for the public source builds.

- **Draft tree.** Keep seven predictions, 16 internal candidates and hidden size 2,048. The early non-suffix positions can use a small neural score with features from the current context and candidate parent. The richer path uses 16 inputs, the fallback uses eight. Each uses a 16-unit hidden layer. The two scorers are 289 and 161 float32 values. [rows.py](tools/rows.py) reconstructs 248,320 × 2,048 FP16 projection values from the model. Changing token IDs or the output matrix breaks this pairing.
- **Verification size.** On eligible sampled rounds the engine adds the scores of nodes 4–7. If their sum exceeds 0.19 times the score of the root plus nodes 1–3 (the whole four-node sum), it verifies eight rows. Otherwise it verifies four. A narrower pass can win even when it emits fewer tokens. The released policy uses mode 2. Other exploratory branches in the source are not benchmark recommendations.
- **Numerics.** The expert down projection and grouped-query attention changes address width-dependent behavior. Speculative choices and numerical changes can alter sampled outputs. Do not assume bitwise equivalence or preservation of the original output distribution.
- **Kernels.** The patch specializes small dense projections, shared SwiGLU and HyperConnection SiLU, changes routed expert gate/up work and convolution, and keeps shape and device checks. Inspect the predicates in `s8tc.cu` and `moe/up.cu` before tuning other GPUs. For example, the four-row expert path checks for 82 SMs.

### [03 · PREFIX43](patches/03-prefix43.patch)

For eligible fresh text prefills with split lengths 8,192–65,536, keep a checkpoint near seven eighths of the split, rounded down to 2,048 tokens. Preserve the shorter warmed prefix when storing the later one. A late edit can restart at this checkpoint. An early edit still requires rereading. Retention costs host space and can evict other entries. The launcher sets `S500_EXTRA_CHECKPOINT=1` only for daily.

### [04 · Remove the experimental request limit](patches/04-fixed-policy.patch)

The replay build consumes one policy character per request. Two historical runs stopped at the final image because their plans contained 192 entries for 193 requests. Replay now supplies 193 copies of the same selection. Daily and tune28 set mode 2 directly, remove the request counter and check for missing scorer paths. This removes the artificial session length limit. Long-running reliability remains untested.

## What each step bought us

These were separate development screens on December 19–20, 2026. Each line compares within a screen. Do not sum percentages across screens or treat the fastest Python row as a chat result.

| Change | Chat tok/s before → after | Python tok/s before → after |
|---|---:|---:|
| Eight rows → adaptive width (Branch19) | 233.15 → 244.63 | 658.62 → 644.54 |
| Context23 → current-tree sizing, 48 chats (Ahead24) | 249.86 → 252.43 | — |
| Parent11 → three specialized projections (Dense27 preview) | 231.47 → 235.06 | 658.37 → 664.57 |
| Add expert mask and convolution to that preview | 235.06 → 238.65 | 664.57 → 674.10 |
| Dense27 → Tune28 kernels, adaptive verifier | 256.56 → 258.66 | 639.16 → 646.01 |
| Same kernel comparison on preview verifier | 233.12 → 236.00 | 661.26 → 669.17 |

On Ahead24's smaller initial screen a conditional second draft dropped chat from 249.20 to 226.65 tok/s. Forecasting the next tree during verification reached 236.30. This is why we size the current tree. The [full measurements](BENCHMARKS.md) use separate repeated comparisons.

## Patches 10 and above (Fable pass, December 2026)

IDs such as WD-06 or KN-04 are rows of the pass ledger, and `gpu/hfNN` names a run folder cited there. Both are kept outside this repository. "Report" means an agent report of the same pass: it is weaker than a ledger row. "Not established" means no source settles the point. All speeds are from RTX 3090 cards on this project's task sets.

CPU tests run with `PREPARE_ONLY=1 bash tools/build.sh <profile>` then `bash tools/cputests.sh <profile>`. The `l0` tests are GPU programs. `tools/build.sh` sets `SEPPIA_BUILD_TESTS=OFF`, so they need a separate CUDA build with tests on.

### [10 · Sparse index in wide and linear verification](patches/10-wide-sparse.patch)

Beyond the dense range (2,048 tokens), attention picks context blocks from an index. A speculative pass that was not a tree selected blocks before writing its own index entries, and a wide round accepted in full never wrote them (WD-01, WD-02). The patch writes completed blocks before the select, always appends the kept rows, and stops an overridden proposal from returning an earlier round's tree (WD-04, FIX-03).

- **Files and functions:** `attn/qsa_indexer.cu`, `attn/gqa_qsa.h` (`qsa_index_append`, `gqa_pack_and_index_append`); `qwen4/forward.cpp` (`run_qsa_layer`, the `commit_*` functions, `run_wide_layers`); `qwen4/internal.h`, `qwen4.cpp`, new `verify_index.h`; `common/dflash2.cpp` (`override_proposal`).
- **Switches:** none. Behaviour is **not** identical to the build without it. Linear rounds beyond 2,048 tokens (grammar or tool-call constraint) change even with wide off (WD-03). With wide off, 41 replies matched the previous build (WD-08), and 190 of 190 chat answers matched the published reference (WD-11).
- **Status:** correctness fix (WD-06). With wide on, on both cards: 5 of 6 copy, 12 of 12 edit, 2 of 2 short-context and 17 of 17 reply-ending replies equal the no-drafter reference. The sixth differs only in the model's own TOTAL line. Speed on copy-heavy greedy output: 1,352 tok/s wide, 708 narrow, 171 without drafter (WD-07; one pair of cards, not a balanced speed design).
- **Test:** CPU `qwen4_verify_index`; `l0` `kernels_gqa_qsa` (extended, 160 of 160 on both cards). GPU check: `tools/copycheck.py`, `gpu/hf08`.
- **Limits:** `tools/serve.py` passes `--draft-tokens 7` unless told otherwise, which turns wide verification off (WIDE-01). A review found a second defect on the wide path while a constraint is active (REV2-01, fixed by patch 15). With wide on, forced tool calls gave the same arguments as no drafter in 20 of 20 calls on both cards (WD-12). Not shown: wide above 32K context, sampled tool calls, a schema-constrained tool call at long context (WD-09). The linear-round defect changed no output in the forced copy tool call built for it (WD-09). Wide adds nothing on chat (WIDE-07).

### [11 · Tool history, argument streaming, TCP_NODELAY](patches/11-robust.patch)

A history tool call whose arguments string is not a JSON object made every later request fail with HTTP 400; it now renders as one parameter named `raw`. String tool arguments stream as they are generated. Accepted sockets get TCP_NODELAY.

- **Files and functions:** `text/chat.cpp` (`normalize_tool_call`, `StreamParser::step_xml`, `emit_param`, `param_prefix`, `stream_param`), `text/chat.h`, `serve/http.cpp`.
- **Switches:** none in this patch (patch 12 adds one for streaming). **Not** identical: the former 400 case, SSE chunk boundaries and the socket option differ. Valid history renders byte for byte as before over 20,000 conversations (RB-A). Joined argument text matched the buffered path in 3.2M fuzz cases (RB-B).
- **Status:** correctness fix (RB-A, RB-B, RB-C).
- **Test:** CPU `text_robust`, `serve_robust`. GPU check: the graded tool screens give the same replies and the same failed checks as the published build, except the malformed-history request, which is now answered (`gpu/hf14`, `gpu/hf16`).
- **Limits:** keeping streaming on by default depends on that suite (RB-B). TCP_NODELAY latency effect unmeasured (RB-C). A client that disconnects mid-argument now holds a partial string (report `robust.md`). Non-string, non-object arguments and nesting deeper than 900 still return 400 (commit 78b8352).

### [12 · Crash inputs and scorer file check](patches/12-robust2.patch)

Rejects two requests that could crash the engine or reach an unchecked GPU read, and checks the scorer files at startup instead of at the first drafted round (RB-01, RB-02, FIX-02).

- **Files and functions:** `serve/chat.cpp` (`nested_deeper_than`, `parse_json_body`), `serve/openai.cpp` (`parse_request`), `serve/chat.h`, `common/dflash2.cpp`, new `common/scorer_files.h` (`check_scorer_files`).
- **Switches:** `HF_STREAM_TOOL_ARGS`. `0` turns incremental tool arguments off. Unset (default) or any other value keeps them on. **Not** identical with it unset: a body nested deeper than 900 levels and an out-of-range `prompt_token_ids` value now get 400, and a missing or wrong-sized scorer file stops startup.
- **Status:** correctness fix (RB-01: a tool schema about 20,000 levels deep segfaulted the server).
- **Test:** CPU `scorer_files`, `serve_robust` (extended). GPU check: not established.
- **Limits:** the 1 GB scorer GPU allocation is still lazy (report `robust.md`). This patch checks files only when DFlash2 is built; patch 14 extends the check to every Qwen4 drafter. The ledger rows RB-01 and RB-02 still read "open".

### [13 · Request and round tracing](patches/13-trace.patch)

Adds per-request and per-round diagnostics, and one line saying why a request left the tree or wide verification path. `tools/roundlog.py` summarises them.

- **Files and functions:** new `core/hftrace.h`; `engine/live.cpp`, `scheduler.{cpp,h}`, `session.cpp`; `serve/chat.cpp`, `openai.cpp`; `qwen4/spec.cpp` (`run_spec_decode`); `head/select.cu` (tree accept), `common/dflash2_kernels.cu` (draft selector), `dflash2.cpp`.
- **Switches:** each is read once; only the exact value `1` turns it on; default off.
  - `HF_TRACE=1`: one `HFTRACE` line per request with lifecycle timestamps.
  - `HF_ROUNDS=1`: one `HFROUNDS` line per request with every speculative round.
  - `HF_ROUND_EVENTS=1`: adds GPU phase times from CUDA events; also turns `HF_ROUNDS` on.
  - With all unset, stderr is **not** identical: an `HFPATH` line is printed at most once per request when the fast path is unavailable. Outputs: 190 of 190 identical (CAND-01, on patches 10–13 with the earlier patch 10, since replaced). Speed: inconclusive at about 0.3% (CAND-02).
- **Status:** diagnostic (TRACE-01; cost at most 0.2–0.3% as restated in CAND-02).
- **Test:** CPU `hftrace`. GPU check: `gpu/hf04` blocks 02–04.
- **Limits:** `HFROUNDS` holds token ids, so use synthetic prompts only. Rejected (4xx, 503) requests get no `HFTRACE` line (report `trace.md`). `HF_ROUND_EVENTS` cost was about −0.2% (TRACE-01).

### [14 · Control text in message content](patches/14-content-modes.patch)

Control-token text inside a message or tool result is encoded as a real control token, so a file an agent reads could close its turn or open a system turn (RB-D). This patch adds optional modes that prevent it. It also runs the scorer file check for every Qwen4 drafter, and a failed lazy load now throws and can be retried.

- **Files and functions:** new `text/content.h`; `text/jinja.{cpp,h}` (content tagging), `tokenizer.{cpp,h}` (`encode_content`, `encode_special`), `chat.{cpp,h}` (`encode_content_prompt`, `render`); `serve/chat.cpp`, `openai.{cpp,h}`; `engine/live.cpp`; `qwen4/spec.cpp`; `common/dflash2_kernels.cu` (`policy19`).
- **Switches:**
  - `HF_CONTENT_MODE`: unset or `legacy` (default, today's token IDs); `block` (control text in data never becomes a control token); `reference` (as `block`, and each segment is tokenized separately).
  - `HF_CONTENT_ASSISTANT`: unset (default, assistant history is not treated as data); `data` (it is). `data` needs `block` or `reference`. Unknown values are rejected.
  - Default token IDs matched the previous build over 20,000 generated conversations (commit 27a26f6; ledger ID not established). The scorer changes apply regardless of the switches, so the build is not identical in failure handling.
- **Status:** measured, mixed, not a default (RB-D2). On the injection screen `block` and `reference` pass 20 of 30 checks against 21 for `legacy`: they stop a fake turn (0 of 3 to 3 of 3 in user text) and a tool-call block in user text, and they make `<|endoftext|>` in user text (3 of 3 to 0 of 3) and think tags worse. json, tools and retain screens are unchanged. A plain instruction inside a tool result is followed in every mode.
- **Test:** CPU `text_content`, `serve_robust` (content group). GPU check: not established.
- **Review fix (REV2-05):** in `block` and `reference` mode a text part whose `text` is a list could not be marked as data and was rendered unmarked. Such a request is now refused with an error; `legacy` is unchanged. CPU test `text_content` covers it.
- **Limits (report `robust.md`):** `reference` changes IDs for ordinary prompts, for example tool results ending in a newline. Inkling tool schemas are not protected. It does not apply cleanly together with patch 30. The ledger rows RB-D and TOK-04 predate this patch and read "not fixed".

### [15 · Linear rounds check the tokens they ran](patches/15-linear-suffix.patch)

With wide verification on and no tree (a grammar or tool-call constraint, logit bias, `top_k` unset or above 64), a suffix lookup of 8 to 14 tokens ran a linear round on the suffix tokens, but the accept step compared the model's picks with the drafter's token buffer, which can hold a DFlash2 draft for the same anchor. A token the model did not choose could then be committed (REV2-01). The branch is in the upstream source. The accept step now checks the tokens that were run, as a point proposal without scores.

- **Files and functions:** `qwen4/spec.cpp` (`run_spec_decode`, linear-round branch).
- **Switches:** none. Not reachable with `--draft-tokens 7`, so the published flags behave as before.
- **Status:** correctness fix by code reading and a CPU demonstration of the state (review 2). On the model the defect was not reproduced: previous build and fixed build both gave 20 of 20 exact tool calls with wide on, equal to no drafter, on both cards (WD-12).
- **Test:** `tools/copycheck.py --stages tool,tooledit` with wide on against a no-drafter run (`gpu/hf13`). No CPU test: the branch needs CUDA.
- **Limits:** sampled tool calls, logit bias and `top_k` unset were not exercised.

### [16 · Prompt tokens are uploaded from the prompt](patches/16-prefill-upload.patch)

A prefill chunk of 128 tokens or fewer copied its token ids into one shared page-locked buffer and queued an asynchronous upload from it. A chat request is prefilled in parts (up to the checkpoint split, then the generation prompt) with no wait in between, and nothing guards the buffer. When the first part ends in such a short chunk after at least one full 2,048-token chunk, its upload can still be queued while the second part rewrites the buffer, so the first ids of that chunk would be replaced by the generation-prompt ids, in the key-value state and in the saved checkpoint. The code is the same in the upstream snapshot and in every profile here. The patch removes the shortcut: short chunks upload from the prompt array, as longer chunks always did.

- **Files and functions:** `qwen4/forward.cpp` (prefill pass, token upload for the PLE lookup and for the embedding).
- **Switches:** none.
- **Status:** hardening. Found by code reading in the audit of upstream fixes (ledger UPF-05). The overwrite was **not observed**: the candidate with and without `CUDA_LAUNCH_BLOCKING=1`, and a build with this patch, gave identical replies on all 180 held-out chats on both cards, 38 of them in the exposed window (`gpu/hf24`). Why it does not occur is unknown; no wait was found in the code. The 38 prompts were cold, with one full chunk queued ahead, in one session: longer prompts, cached appends and concurrent sessions were not tested. In the fable series since this result.
- **Test:** the 180 held-out chats on the same binary with and without `CUDA_LAUNCH_BLOCKING=1`, and on a build with this patch. No CPU test: the path needs CUDA.
- **Limits:** the wide-verification pass uses the same buffers but rewrites them only after a round's download has synchronised.

### [21 · Pinned width readback](patches/21-k-widthpin.patch)

Candidate to shorten the host wait for the chosen tree width.

- **Files and functions:** `common/dflash2_kernels.cu` (`launch24`, `widthpin24`), `qwen4/spec.cpp` (`run_spec_decode`), `qwen4/forward.cpp` (`run_decode_impl`).
- **Switches:** `HF_K_WIDTHPIN`: `1` reads the width through pinned memory; `2` also queues the context upload before the wait. Unset or anything else is off. Unset takes the original branch (report `kernels.md`); ledger ID for identity of the unset build: not established.
- **Status:** measured loss for the early-upload variant, −0.2 to −0.4%, one pair per card, a hint only (KN-03). `=1` alone: +0.37% and +0.26% of round time in one screening block per card, inside the control's drift of 0.4–0.8%, not confirmed (KN-05).
- **Test:** no CPU or kernel test. GPU check: `gpu/hf06`, answers identical (KN-03).
- **Limits:** the report's explanation (the upload sits ahead of the width copy on the same stream) is untested.

### [22 · HyperConnection pair in one launch](patches/22-k-hcpair.patch)

Runs the two HyperConnection kernels as one for 4 and 8 rows, so the second one's weight loads overlap the first one's end.

- **Files and functions:** `dense/s8tc.cu` (`can_hc_pair`, `s8tc_hc_pair`), `s8tc_tiles.cuh`, `gemv.cu` (`gemv_hc_pair`), `dense.h`, `qwen4/forward.cpp` (`hc_pair_on`).
- **Series:** part of the `fable` series since commit 6346b1e, directly after patch 15; the switch still has to be set.
- **Switches:** `HF_K_HCPAIR=1` on; anything else off (default). Unset keeps the two launches. In HF07 all twelve arms, switch on and off, gave 190 of 190 answers identical to the reference (KN-04).
- **Status:** measured win (KN-04): GPU 0 +0.74% mean (−0.060 ms per round), GPU 1 +0.53% (−0.042 ms), three pairs per card.
- **Test:** `l0` `kernels_hcpair` (0 of 50 runs differ, both cards, KN-02). GPU check: `gpu/hf04` blocks 05–06, `gpu/hf06`, `gpu/hf07`.
- **Review fix (REV2-02):** the kernel declared `__restrict__` on its quantised input and on the output it writes for the next step, and the caller passes the same slot for both. The four qualifiers were removed in commit 6346b1e. The three-pair measurement above is from the version with the qualifiers (HF07). The final version is bit-exact in its kernel test on both cards and was +0.73% and +0.47% in three pairs per card, measured with wide verification on (CAND-03); with the published narrow flag it has one held-out pair (+0.69%) until `gpu/hf17`.
- **Limits:** The no-hang argument rests on resource counts, not a CUDA guarantee, and `can_hc_pair` needs at least 72 SMs (report `kernels.md`). The isolated timing is slower than the two launches (KN-02).

### [23 · Width rule with a constant](patches/23-k-w8mass.patch)

The shipped rule takes 8 rows when mass(nodes 4–7) > 0.19 × (1 + mass(nodes 1–3)). Extra rows pay when they return more tokens per millisecond than the session average, and that bar does not depend on the mass of nodes 1–3. With `HF_W8_MASS=x` a sized round takes 8 rows when mass(nodes 4–7) > x.

- **Files and functions:** `models/common/dflash2_kernels.cu` (the width decision of the selector kernel, `policy19`).
- **Switches:** `HF_W8_MASS`, a number above 0 and below 1; unset keeps the shipped ratio. A malformed value is rejected at the first drafted round, not at startup.
- **Series:** `fable23` only (the candidate series plus this patch). Not in `lab`: the `lab` series has a second decision site, added by patch 25, that this patch does not change.
- **Status:** forecast only (WID-01, WID-02): offline on logged rounds, 0.33 gives +0.4 to +0.6% on the 60 chats with an interval that reaches zero at the higher 8-row price, and the text is unchanged because the emitted text does not depend on tree shape. GPU confirm: `gpu/hf17`.
- **Test:** none on CPU (CUDA only). GPU: `gpu/hf17` (identical answers, tokens per round 2.10 against 2.07 expected).

### [24 · Expert rows quantised once](patches/24-k-upfix.patch)

The mix step writes the INT8 rows the expert gate/up kernel needs, so they are quantised once per layer. Applies after patch 22.

- **Files and functions:** `moe/up.cu` (`up_packed`, `can_up_packed`), `moe.h`; `dense/s8tc.cu`, `s8tc_tiles.cuh`, `gemv.cu` (`can_emit_expert_pack`), `dense.h`; `qwen4/forward.cpp` (`up_fix_on`, `run_hc_mix`, `run_moe_and_combine`).
- **Switches:** `HF_K_UPFIX=1` on; anything else off (default). Unset reaches the original launches (report `kernels.md`); ledger ID for identity of the unset build: not established.
- **Status:** neutral: about +0.1%, not distinguishable from zero (KN-03).
- **Test:** `l0` `kernels_uppack` (equal in every case, KN-02). GPU check: `gpu/hf04` blocks 05–06, `gpu/hf06`.
- **Limits:** isolated packed rows were 0–8% faster with many distinct experts (KN-02); this did not show end to end.

### [25 · Zero Entropy sampling experiment](patches/25-ze.patch)

After arXiv 2612.25280v1. Replaces the sampled draw with an exponential race keyed by request seed, output position and token id, and can let the drafter rank tree nodes with the same draws. Same sampling law as today, different text for the same seed. The approximate MZE variant is not implemented.

- **Files and functions:** new `core/hfze.h`, `head/ze.cuh`, `head/race.{cu,h}`; `qwen4/spec.cpp` (all sampled paths); `common/dflash2_kernels.cu` (`set_ze_round`, `ze_rank_lane`, `selector_tree`), `dflash2.cpp`; `head/select.cu`, `radix.cu`, `head_device.cuh`; `core/hftrace.h`, `engine/live.cpp`. `HFDIST` replay: `tools/roundlog.py --ze-replay`.
- **Switches** (default first; a bad value or combination stops the start):
  - `HF_SAMPLER`: `cdf` (today's draw), `race`. `race` is Qwen4 only.
  - `HF_ZE_RANK`: `0`; `1` chooses tree nodes with the shared draws (needs `race`).
  - `HF_ZE_BETA`: `0.25`; 0.001 to 1000; exponent in the ranking.
  - `HF_ZE_QTEMP`: `request` (request temperature on drafter scores), `none`, or 0.05 to 20.
  - `HF_ZE_SCORER`: `raw` (4-or-8 rule uses the ordinary tree's scores), `ze` (uses race path scores; needs `HF_ZE_RANK=1`).
  - `HF_WIDTH`: unset (adaptive), `4`, `8`; fixes rows of sampled tree rounds, with either sampler.
  - `HF_ROUND_DIST`: `0`; `1` dumps root and drafter distributions and turns round logging on.
- **Unset behaviour:** sampler and selector kernels compile to the same PTX as before (commit c416825). Host code takes some extra branches (report `ze.md`). A GPU output comparison against the build without the patch: not established.
- **Status:** measured loss (ZE-10). At equal verification width and identical text (10,547 chat tokens in every arm) Zero Entropy ranking gave fewer tokens per round than ordinary ranking in every setting: fixed 4 rows 1.876–1.955 against 1.996, fixed 8 rows 2.124 against 2.305, adaptive 1.926–2.015 against 2.069. The `race` sampler itself is exact and neutral for acceptance. Stays in the `lab` profile only.
- **Test:** CPU `ze`, `hftrace` (extended); `l0` `kernels_race`, plus the existing `kernels_head_sample`. GPU check: `gpu/hf09a` blocks 00–05. The race kernel matched the host reference on both cards (ZE-03); tree shape and ranking left the text unchanged on 60 of 60 chats and 39 of 39 greedy requests, and 90 of 92 other sampled requests (ZE-07). CPU: 265,410 synthetic tokens equal target-only decoding (ZE-02).
- **Limits:** the no-drafter and tree paths give different logits, so exactness against target-only decoding cannot be shown by text identity on the model (PATH-01; measured with switches off; which path is more faithful is not known). Why it loses here (ZE-05, ZE-06, ZE-11): the target is sharp (top probability 0.87 on average) and the learned drafter scores are acceptance probabilities, not the target's distribution; with a perfect drafter the bound is +8 points of first-token hits at one candidate. `HF_ZE_SCORER=ze` picks 8 rows almost always (ZE-12). The approximate MZE rule is not implemented (MZE-01). Speed of `race` against `cdf` with ordinary ranking: not measured in a balanced design.

### [26 · Request HyperConnection weights early](patches/26-k-warmhc.patch)

Extra blocks of the preceding combine kernel issue L2 prefetches for the next HyperConnection weights.

- **Files and functions:** new `common/warm.{h,cuh}` (`warm_l2`); `qwen4/kernels.cu`, `kernels.h` (`hc_post_combine_warm`); `qwen4/forward.cpp` (`warm_hc`, `run_moe_and_combine`, `run_layer`).
- **Switches:** `HF_K_WARMHC`: `1` requests the down weights; `2` down and up weights. Unset or anything else is off.
- **Unset behaviour:** existing kernels compile to identical code (report `kernels.md`). Ledger ID: not established.
- **Status:** measured loss (KN-05): `=1` −0.85% and −0.78% of round time on the two cards, `=2` −0.47% and −0.44%, one screening block per card.
- **Test:** `l0` `kernels_warmhc` (bit comparison and cold-weight timing). GPU check: `gpu/hf11` (kernel test bit-exact on both cards, 24 arms with answers identical to the reference).
- **Limits:** `2` requests 3.98 MB into a 6 MB L2, so lines may be evicted before use (report).

### [27 · Request the next kernel's weights from the pair](patches/27-k-warmnext.patch)

Idle blocks of the patch 22 pair kernel prefetch what the following kernel reads.

- **Files and functions:** `dense/s8tc.cu` (`s8tc_hc_pair`), `dense.h`; `qwen4/forward.cpp` (`warm_next_level`, `warm_strip_heads`, `run_hc_mix`, `run_layer`).
- **Switches:** `HF_K_WARMNEXT`: `1` router weights; `2` also the first tiles of the projection strips. Unset or anything else is off. Needs `HF_K_HCPAIR=1`.
- **Unset behaviour:** identical instructions, though the pair variants are renamed (report). Ledger ID: not established.
- **Status:** not confirmed (KN-05): `=1` −0.06% and −0.17%; `=2` +0.32% and +0.20%, inside the control's drift.
- **Test:** `l0` `kernels_warmnext`. GPU check: `gpu/hf11` (kernel test bit-exact on both cards, 24 arms with answers identical to the reference).
- **Limits:** the requests compete with the mix's own weight loads (report).

### [28 · Request recurrent state early](patches/28-k-warmrec.patch)

Extra blocks of the tree convolution prefetch the recurrent state used by the next step.

- **Files and functions:** `gdn/conv1d.cu` (`conv1d_silu_deferred`), `gdn.h`; `qwen4/forward.cpp` (`warm_rec_on`, `run_gdn_layer`).
- **Switches:** `HF_K_WARMREC=1` on; anything else off (default).
- **Unset behaviour:** existing kernels compile to identical code (report). Ledger ID: not established.
- **Status:** neutral (KN-05): +0.16% and +0.11%, inside the control's drift.
- **Test:** `l0` `kernels_warmrec`. GPU check: `gpu/hf11` (kernel test bit-exact on both cards, 24 arms with answers identical to the reference).
- **Limits, 26–28:** `prefetch.global.L2` semantics on this card were not confirmed (dropped requests, bytes per request). The savings in the report are estimates.

### [29 · Logit dump for the plain path](patches/29-plain-dist.patch)

Diagnostic for PATH-01: the no-drafter path and the tree path give different text for the same greedy request in about a third of requests. With `HF_ROUND_DIST=1` the plain path and greedy tree rounds now also log the top-k ids and logits of each position. `tools/pathdiff.py PLAIN_LOG TREE_LOG` aligns two logs and reports the logit difference per position.

- **Switches:** none new; extends `HF_ROUND_DIST=1` of patch 25. With it unset, all 7,865 GPU kernels equal those of the build without the patch (report `path.md`).
- **Status:** diagnostic. Cause by code reading (PATH-02): the routed-expert down projection uses BF16 running sums on the one-row path and INT8 activations with exact sums in tree rounds. GPU bisect (PATH-04): plain against tree parts in 153 of 193 requests; plain with all four probes of patch 32 on the tree kernels is bit-identical at 6,785 of 6,834 compared positions. Each of the four components alone changes most sampled replies. No arithmetic variant is shown to be the more exact.
- **Test:** CPU `hftrace` (extended); `tools/test_pathdiff.py`, `tools/test_roundlog.py`.

### [30 · Faster exact prompt encoder](patches/30-swarm57-prompt-cache.patch)

Optional shortcuts in prompt encoding and template rendering. In no profile.

- **Files and functions:** `text/tokenizer.{cpp,h}` (`Qwen2Scanner`, `encode_ordinary_qwen2`), `chat.{cpp,h}` (`encode_prompt`, `render`), `jinja.{cpp,h}`, `third_party/llama-jinja/jinja/runtime.{cpp,h}` (`try_append_in_place`).
- **Switches:** `SEPPIA_FAST_PROMPT`: `1`, `true`, `on`, `yes` (also upper case) or a non-zero integer turns it on. Default off. Identity of the unset build with the unpatched one: not established.
- **Status:** measured win on CPU encoding only, not adopted (TOK-06): cold encoding 3.7–4.7x faster with identical ids, saving 9.5 ms cold at 143K tokens and 0.03 ms on a warm 10K append.
- **Test:** no CPU test added. `tools/replay/build.sh swarm57` builds a host harness on patches 01–04 plus 30. GPU check: none.
- **Limits:** conflicts with patch 14 in `text/chat.*`, `jinja.*` and `tokenizer.h` (report `robust.md`).

### [31 · Wide rounds in the dense range only](patches/31-wide-dense-only.patch)

Fallback for patch 10: wide rounds may only write positions below the index budget (2,048 by default). Apply on top of patch 10. In no profile.

- **Files and functions:** `include/seppia/draft.h` (`set_wide_position_limit`), `common/suffix.h` (`wide_tokens_below`), `common/dflash2.cpp`, `qwen4/spec.cpp` (`run_spec_decode`).
- **Switches:** none. **Not** identical: wide rounds stop at the limit.
- **Status:** unmeasured (FIX-03).
- **Test:** CPU `draft_suffix` (three checks added). GPU check: none.
- **Limits:** gives up wide verification beyond 2,048, which patch 10 made correct on the tested tasks (WD-06). Whether it applies on top of the current `fable` or `lab` series: not established.

### [32 · Kernel probes for the path bisect](patches/32-path-probe.patch)

Experimental, in no profile; apply on top of the `lab` series. `HF_P_DOWN=tree|plain|mma`, `HF_P_UP=tree|plain`, `HF_P_ATTN=tree`, `HF_P_NATIVE=tree` make one path use the other's kernel for one component (`mma` is a BF16 tensor-core kernel present in the source but unused). Not timed. One kernel in a file the patch does not touch compiles differently with it, so compare arms of one binary only (report `path.md`).

### [33 · Pruned output head](patches/33-k-pruned-head.patch)

A measured loss, in no recommended profile; build it with the `head33` profile. With `SEPPIA_PRUNED_HEAD=1`, decode rounds score the vocabulary through a three-plane pruned scan of the INT8 output head (BF16 activations) and rescore the survivors, instead of the full matrix product. With the switch unset the binary answers exactly as the fable series does (190 of 190 on the chat set).

- **Result:** 15% slower on both cards in a screening run of two pairs per card (219 and 222 tok/s against 257 and 260; `gpu/hf27`). 87 of 190 answers equal the control's; different replies were expected, because this arm rescores with BF16 instead of INT8 activations, so they say nothing about the exactness of the scan. The engine's own `PRUNEDHEAD` counters show why it is not faster: per row about a quarter of the 248,320 tokens survive (55,000–64,000), the union over a launch's rows reaches about 242,000 at the third plane, and about 105,000 are rescored per launch.
- **Measured on** series 01 02 03 04 10 11 12 13 14 15 22 23 33 (before patch 16 joined the series). The patch applies without offsets on the `head33` series; that series itself was not run.
- **What would change the verdict:** a bound that leaves a few thousand tokens per row, not tens of thousands, and a top-k comparison test at the logit level before any timing.

### Profiles (`tools/build.sh`)

| Profile | Patch series |
|---|---|
| stock | none |
| replay | 01 02 |
| tune28 | 01 02 04 |
| daily | 01 02 03 04 |
| fable | 01 02 03 04 10 11 12 13 14 15 16 22 |
| fable23 | the fable series, then 23 (the width-rule switch: faster by 0.4% but it changes replies, so it is not in fable) |
| head33 | the fable23 series, then 33 (the pruned output head: a large loss in a screening run) |
| lab | the fable series, then 21 24 25 26 27 28 29 |

**Build identity.** `REPRO=1` maps the source path out of the binary; `REPRO=2` also builds under a fixed mount path (needs bubblewrap) and prints an id, the sha256 without the symbol table. Neither gives one hash for one source: the CUDA compiler returns one of at least three results for `src/kernels/gdn/prefill.cu` from run to run (three different results in four compiles of the same command), and every CUDA object carries the compiler's temporary file name in its symbol table. Check a rebuilt binary by behaviour: the replies of the chat set and of the held-out set must equal the recorded ones. Six separately built binaries of this series gave identical replies.

### Running the fable profile (`tools/serve.py`)

`python3 tools/serve.py fable --gpu GPU-…` starts the candidate with the published flags and one extra environment switch, `HF_K_HCPAIR=1` (patch 22). With these flags its answers were identical to the published `daily` build on a held-out 180-chat set (180 of 180) and in 219 of 220 comparable requests of the graded screens; the one difference is the malformed tool-history request that patch 11 now answers (CAND-04, CAND-06, REV3-01). Speed: +0.69% in one held-out pair with these flags; +0.73% and +0.47% in three mirrored pairs on each of two RTX 3090 cards with wide verification on (CAND-03), where the 60-chat answers were identical in all six candidate arms. Three pairs per card with the narrow flag on the final binary: `gpu/hf17`.

`--wide` (fable only) leaves out `--draft-tokens 7`, so a suffix match of 15 to 127 tokens is verified in one round. Measured: 1.9 times the speed on file-copy and file-edit replies (one pair of cards), 1.79–1.83 times inside tool-call arguments that copy text, 0.90–0.91 times when every fourth line of a tool argument changes, no change on chat (WD-07, WD-11, WD-12, REV3-04). On the copy, edit and tool-call sets built for it every temperature 0 reply equals the no-drafter reference apart from one line the model itself gets wrong. It is off by default because replies can differ from the default profile for the same request: 5 of 180 held-out sampled replies, and 5 of 92 temperature 0 requests of the graded screens (two of them tool calls whose argument order changed), where one more check fails repeatably on the default seed (19 against 18); over four seeds the totals are 96 against 93 failed checks (CAND-04, CAND-05, CAND-06). `serve.py` refuses `--wide` for every other profile and for any build whose source lacks patch 15's change: before patch 10 the same flag change gave wrong text beyond 2,048 tokens of context (WIDE-04).

### Patch number ranges

| Range | Meaning |
|---|---|
| 1x | Candidate profile (`fable`) |
| 2x | Lab candidates, default off (`lab`) |
| 3x | Experimental, in no profile |

### Not established when this was written

- A GPU check for patches 12 and 14 beyond the identity of default answers.
- Evidence from a GPU run that the build with a 2x switch unset equals the build without that patch, other than identical answers in the runs cited.
- Whether patch 31 still applies on top of the current series.
- Function lists were read from diff hunks and may omit small edits.
