# What changed in Seppia

For the **275 W Lane134 experiments**, use the [build and replay guide](LANE134.md) and [nine-profile scorecard](SCORECARD.md).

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
