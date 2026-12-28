# Can the Qwen4 trainer reproduce Seppia before fine-tuning?

**Decision on December 28, 2026 — pause the proof pilot.** We matched several kernels on fixed inputs. We could not make the full trainer reliably reproduce the inference engine's first-token distributions. No Riemann-8K examples were used to update the model. The results below measure implementation compatibility. They do not establish a gain in reasoning, context, throughput or accuracy.

## Why this experiment

[WaltonFuture and collaborators](https://github.com/waltonfuture/Riemann-8K) report gains from [Lean-checked proof demonstrations](https://arxiv.org/abs/2612.32252) on a different model. We wanted to know whether a small adapter trained on the same packed Qwen4 weights used for inference would transfer. A difference already present before training would confound a before-and-after comparison.

The [pinned split](https://huggingface.co/datasets/WaltonFuture/Riemann-8K-SFT/tree/847019cf6c9fa077fb42225fb71547b48bc4b92c) had 8,058 demonstrations. With our tokenizer and template the median complete example was 17,047 tokens and the 95th percentile was 57,837. Only three fit 1,024 tokens and 73 fit 2,048. Training on just the shortest examples would introduce strong selection bias. Formal checking covers the proof under its stated assumptions. Treat accompanying reasoning prose separately.

## Setup and gate

- [Qwen4-35B-A3B UD-IQ4_XS](LANE134.md), one 24 GiB RTX 3090 Founders Edition at 310 W on Linux, SM86, CUDA 13.5. [Seppia v0.8.5](https://github.com/sfumato-ai/seppia/tree/v0.8.5) and the [32-row control](SM86.md) from commit `37a39a013e037168bbc2fc3fb5974848607d8f86`. Direct decoding, four available slots, one active request, no prompt reuse.
- [Unsloth](https://github.com/unslothai/unsloth/tree/30ccad76b9c075b56ecde5e4d0094a2d73b0c748), [Unsloth Zoo](https://github.com/unslothai/unsloth-zoo/tree/494c1174207db3adb471c2ca0ab654b6811177f4), Torch 2.14.0+cu130, Transformers 5.25.1, gguf 0.19.0 and Accelerate 1.12.0. Packed GGUF with reference dequantization where Triton was unavailable. Local adapters were required to handle packed experts.
- Six short synthetic prompts, with and without a fixed rank-eight adapter at the last attention output projection. Both paths use the same prompt token IDs. Lengths were 30, 30, 35, 32, 31 and 37. Reasoning off, temperature zero, maximum eight tokens. Native seed 33300, trainer seed 33351. The 12 comparisons are paired observations on six prompts.
- Require the same greedy token bytes and termination, the same ordered top five at the first token and at most 0.02 nats absolute log-probability error there. Also check eight additional first-token distributions, a zero-effect adapter, responsiveness to a nonzero adapter, finite nonzero gradients and exact reload. These are necessary checks before a pilot. They cannot establish long-sequence parity.

## What we learned

1. **Control the layout before testing LoRA.** A zero matrix can skip the adapter path altogether. Two nonzero factors with exactly cancelling columns exercised the real path. The original fold changed two of twelve ordered lists. Keeping the original tiled layout restored all twelve. A small random update folded into Q8 retained only 13.86% of its requested norm in one reconstruction. We kept the BF16 residual separate.
2. **Check boundaries one at a time.** Match input token IDs, embeddings, mixer precision, attention projections, recurrent state, expert inputs, expert outputs and the final head. A correct layer on supplied states can disagree in a free-running model. Replaying 40 layers with saved native inputs eliminated the router ID errors after switching to FP32 routing. Earlier state differences brought them back.
3. **Order matters.** Four interleaved accumulation groups reproduced 2,635,776 final attention projection values on captured inputs. On the first block, Q5_K QKV and gate projection, Q8 beta and alpha and the output projection matched. Reusing Seppia's recurrent kernels then matched 3,145,728 state entries. This validates the bridge on these shapes, not an independent implementation of the recurrence.
4. **Separate synthetic transfer from task gains.** A synthetic last-layer step using native logits and a surrogate gradient reduced mean held-out loss from 1.606126 to 1.583976 nats. Only 2/8 improved and the median worsened. An independent 32-question check produced identical answers, 27/32 strict in both arms. Median first token was 31 ms for each. Both arms were instrumented. These measurements cannot establish a speedup or zero overhead.
5. **Preserve failures.** An earlier one-token arithmetic smoke test scored 7/24 on Seppia and 9/24 on the untrained trainer. A separate baseline proof smoke test scored 0/4 strict across four suites. Removing an extra header allowed one proof to pass in a diagnostic. We kept the original score. Neither sample estimates broad ability.

## Final expert checks

We captured blocks 0 and 39 on six short prompts. Instrumentation retained 12/12 native messages, termination reasons and probability tables on the repeated controls. The [CUDA bridges and replay instructions](tools/parity/README.md) explain how to repeat the component comparisons with your own local inputs. No private traces, model weights, training data or runnable fine-tuning pipeline are included.

| Fixed-input comparison | Different values | Compared |
|---|---:|---:|
| Native quantized up activation after restoring slot order | 0 | 1,597,440 |
| Native down outputs before weighting | 0 | 6,389,760 |
| Chosen expert IDs | 0 | 3,120 |
| Independently recomputed routed result, FP32 router inputs | 1,054 | 798,720 |
| Independently recomputed routed result, BF16 inputs and FP32 scores | 1,012 | 798,720 |
| Shared expert | 0 | 798,720 |
| Shared gate | 0 | 390 |
| Fused residual with recorded branch outputs | 0 | 3,194,880 |
| Complete merge with recomputed branches and recorded inputs | 435 | 3,194,880 |

The BF16-input router still differed on 3,093 of 3,120 weights even though every selected ID matched. The two router choices were compared in separate runs. The full trainer uses the latter. The following CPU ablation holds both the native down values and recorded weights fixed, varying where rounding occurs. The mismatch counts are across 798,720 values.

| Rounding policy | Mismatches |
|---|---:|
| Weights and intermediate steps reduced to BF16 | 489,699 |
| Only products and sums reduced to BF16 | 470,123 |
| Only weights reduced to BF16 | 267,824 |
| Separate FP32 products and additions in slot order, one final BF16 cast | 0 |

Run the [CPU replay](tools/riemann_replay.py) to check the reduction separately. Counting differing elements does not measure the magnitude of the error. The full-model comparison below is the deciding test.

## Does the complete model agree?

LAST37 started from the prompt IDs and computed its own hidden states. Native captures supplied the comparison targets only. The final run combined the expert, reduction and residual changes. The comparison therefore measures their joint effect. It cannot attribute the change to any one kernel.

| Measure | FINAL36 before | LAST37 after |
|---|---:|---:|
| Exact short reply and termination | 8/12 | 10/12 |
| Same first-token top five in order | 0/12 | 2/12 |
| Full short-prompt agreement including 0.02-nat tolerance | 0/12 | 0/12 |
| Additional arithmetic prompts, same first token | 6/8 | 6/8 |
| Additional arithmetic prompts, full first-token agreement | 0/8 | 0/8 |
| Largest absolute log-probability difference on a shared top token, nats | 2.9963 | 3.1203 |
| Median block 0 output relative L2 error | 0.6281% | 0.0073% |
| Median block 39 output relative L2 error | 12.5440% | 16.3793% |
| Token-layer rows with a different set of eight experts | 2,693/7,800 | 2,791/7,800 |

Each arm of LAST37 matched five of six replies. All 12 termination reasons agreed. The arithmetic figures compare implementations, not correctness. State errors are ratios of the L2 norm of the difference to the native norm, summarized across the six prompts. There are 195 input positions across 40 blocks. Expert sets ignore slot order. State and routing observations are correlated across layers.

The first block improved substantially. By the final block, both the typical relative error and the number of divergent expert sets across the stack had increased. This is consistent with small differences compounding, although it does not isolate their cause. Synthetic reload succeeded. **The compatibility gate failed.** We stopped before long-sequence validation or proof fitting and kept the serving configuration unchanged. The diagnostic bridges are limited to 128 rows. Reopening this work would require a matched native forward path and independent gradient and long-sequence checks before any claim about proof training.

Across the four final runs the sampled peaks were 51°C core, 62°C hotspot and 70°C memory. The lowest free VRAM reading was 2,098 MiB. These were short compatibility checks with separate handbacks.

## Next question for swarms

Can workers solve more distinct tasks correctly per minute by avoiding duplicate work? [Jha et al., s³](https://arxiv.org/abs/2611.08615v2) studied trained agents on other models and tasks. We have not tested this proposal on Qwen4.

1. Start with two workers and checkable synthetic search tasks. Compare independent attempts, fixed partitions and an optional mailbox. Pair seeds, use the same verifier and match total token budgets including communication.
2. Keep the exact shared prefix stable. Append small messages at the tail. Require identical greedy replay with messaging disabled and check isolation, stale claims and wrong hints.
3. Compare uninterrupted decoding with 1,024-token scheduling slices before testing smaller slices. Count repeated work, cache restores, message tokens, wait time and p95 completion latency alongside aggregate tokens per second.
4. Advance to four and eight workers only if verified unique results per minute improve repeatedly without reducing accuracy or breaking isolation. Test shared documents separately from independent long histories.
