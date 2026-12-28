# Useful work per minute with two, four and eight Qwen4 agents

28 December 2026 · synthetic inference study · [Seppia FE configuration](SM86.md)

**Decision.** Use distinct assignments as the control for future retrieval work. Keep a separate record of failed attempts, since an unchecked loop can pick the same failed job indefinitely. We did not establish a general improvement in reasoning, model speed or quality. Nothing was deployed.

The [s³ paper by Jha et al.](https://arxiv.org/abs/2611.08615v2) motivated testing coordination. Here the host assigns work, verifies responses and handles messages. There is no learning and no claim of reproducing the paper. One agent means one concurrent client of a shared model. Results do not represent separate model replicas.

## Fixed number of calls

Each seed had 16 fragments in eight pairs. A call showed the model one page and asked it to return a seven-digit value. Only two exact fragments from the same pair earned a result. The selector kept the first correct result for each distinct job. Unseen and wrong answers earned zero. Both seeds together used 32 calls per condition, 4,288 prompt tokens and 256 completion tokens. These measurements include the prompt and the response, host scheduling and checking. They exclude server startup and warm-up.

| Agents | Selection | Correct calls | Duplicate calls | Complete pairs / 16 | Pairs/min | Team tok/s | Mean tok/s per agent | Median first content ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | Independent | 30/32 | 8 | 9 | 294 | 139.4 | 69.7 | 101 |
| 2 | Partition | 31/32 | 0 | 15 | 485 | 138.0 | 69.0 | 101 |
| 4 | Independent | 28/32 | 11 | 5 | 164 | 139.7 | 34.9 | 201 |
| 4 | Partition | 31/32 | 0 | 15 | 486 | 138.1 | 34.5 | 202 |
| 8 | Independent | 29/32 | 10 | 5 | 168 | 143.7 | 18.0 | 403 |
| 8 | Partition | 31/32 | 0 | 15 | 501 | 142.6 | 17.8 | 403 |

Each independent client sampled jobs without replacement locally. Other clients could receive the same job. Partitioning removed those collisions by construction. This is a scheduler comparison with an exact verifier. It is not evidence that the model became three times faster. For instance, the measured eight-worker partition run took 1.80 s against 1.78 s independently. The gain was in the number of completed pairs. Once assignments were distinct, eight agents beat two by only about 3% on this small task. Rates are extrapolations from short trials.

Giving each agent four calls instead changed both the available work and the budget. Partitioned teams completed 7/8, 15/16 and 30/32 pairs at widths 2, 4 and 8. The eight-agent partition yielded 62/64 exact fragments versus 63/64 independently. Different assignments expose different pages. Compare coverage alongside exact calls. These are not paired answers to identical questions.

**Negative control.** On an implicit three-level binary tree, clients were given an L/R path and eight leaves in left-to-right order. Fixed partitions got only 1/32 exact calls at every width and hit the 32-token cap 19/32 times each. Completion rate on this task would reward lengthy failed outputs. We kept the original cap and counted every failure. No general quality pass.

## Real evidence handoffs

One client selected a color from a shuffled directory. A different client had a private color-to-code page. The host validated the color and read a compact event into the recipient's tail. A failed first step could never earn credit. Compare synchronized delivery to asynchronous directed delivery and broadcast. Broadcast copied every event to each queue. Only the intended event reached each prompt. This tests queue and synchronization cost, not autonomous tool choice.

| Agents | Synchronized pairs/min | Directed pairs/min | Broadcast pairs/min | Exact pairs / 16 in that order |
|---:|---:|---:|---:|---|
| 2 | 477 | 478 | 483 | 14 / 14 / 14 |
| 4 | 496 | 457 | 499 | 14 / 13 / 14 |
| 8 | 543 | 492 | 553 | 15 / 14 / 15 |

Broadcast copied eight times as many events at eight workers. Its small overall lead reversed on the second four- and eight-agent seeds. Direct delivery lost a pair at both widths. Keep synchronized delivery as a reference.

## Pausing a stream

Each of two clients continued a different repetitive input for 1,280 tokens. The legacy endpoint exposed token strings, which we mapped individually to exact IDs using the pinned Qwen4 vocabulary. Ambiguous strings abort. No chat delimiter was added. Greedy only. Every sliced arm agreed on all 2,560 output IDs with the uninterrupted control.

| Slice | Wall seconds | Cached input / total prompt positions |
|---|---:|---:|
| Uninterrupted | 13.881 | 0 / 256 |
| 1,024 | 14.201 | 0 / 2,560 |
| 512 | 14.099 | 2,287 / 3,840 |
| 256 | 14.338 | 4,286 / 6,400 |

The first call bypassed cache, so every first resumption was cold. Wall times include log-probability serialization and stats checks at each boundary. This validates a narrow API continuation case. It does not validate a resident in-engine scheduler, preservation of sampling state, arbitrary tool interruptions or normal prose. The exposed stats did not quantify KV evictions or restored bytes. No speed win.

## Work reservations

The first board only announced a success. A worker that saw an unsolved job at the top of its list could choose it again after a failure. Recording every attempt helps with cross-round retries. A short-lived reservation also prevents two workers from starting the same job during one round. We replayed the same questions and budget, inserted one 25 ms delay per episode, rejected an early wrong event from another episode, and resent each result once. Reservation expiry and stale-owner rejection were additionally tested offline. No live ticket expired intentionally.

| Agents | Complete pairs, success only / all attempts / reserved | Duplicate calls in that order | Reserved pairs/min | Reserved team tok/s |
|---|---|---|---:|---:|
| 2 | 8 / 13 / 15 | 13 / 2 / 0 | 488 | 138.7 |
| 4 | 7 / 10 / 15 | 11 / 5 / 0 | 498 | 141.7 |
| 8 | 7 / 7 / 15 | 8 / 8 / 0 | 511 | 145.3 |

Reservations preserved the same 31/32 clue fragments as fixed assignments at all widths. In the eight-worker run both seeds improved over success-only sharing. The fixed-assignment control ran separately without the injected delay. Small timing differences between that control and reservations cannot establish a winner. Reservations also eliminated duplicate tree jobs but left the model at 1/32 exact tree responses. Do not count new assignments as correct answers.

## Reproduction notes

Use the existing [SM86](SM86.md) 32-row control at source revision `1756b57669ba09d1eeb4c95e4eb408e06ae3362f`, with the frozen [Lane134](LANE134.md) Qwen4-35B-A3B UD-IQ4_XS shards and hybrid DFlash2 drafter. One 24 GiB RTX 3090 Founders Edition on native Linux, 310 W unchanged, SM86, CUDA 13.5. Max batch four for two and four clients, eight for eight clients. Context pool 1,048,576 positions, resident window 139,264, INT8 KV, 1 device checkpoint plus 4 or 8 host entries, seven draft tokens, no vision, disk KV, graph capture or expert spill. Warm each fresh server with one unscored OK response. Synthetic loopback requests only. Never run model-generated text as a command.

The [allocation](tools/cooperate.py), [routing](tools/handover.py), [continuation](tools/slices.py), [claim](tools/claims.py) and [history](tools/swarm_history.py) modules are research clients. The repository does not ship the local service manager, temperature monitor or private traces. Run the offline tests first.

```bash
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

- Invoke the allocation client with `cooperate.run(n, check)`. Pass the number of concurrent clients and a callback that checks the reference server layout and live health. For handoffs and claims use the respective module's `run(arm, n, check)`. Each client writes to a fresh working directory. No automatic server startup. No retries of a failed run in the same directory.
- MAP and CLAIM use seeds 3912 and 3913, MAIL uses 4912 and 4913. Reverse condition order on the second seed. Seeds control different synthetic instances as well as assignment order, so two rounds are insufficient to estimate variability. Greedy chat, reasoning off and a 32-token cap. Cold short prompts, no prefix reuse. Exact match includes a natural stop. No retries removed. A missing fragment means the pair is incomplete.
- For SLICE use `slices.check_slices(table, 2, check, log)` with `table = slices.ranks(path)` from the pinned tiktoken vocabulary. For HISTORY use `swarm_history.run(arm, n, check)`. Sequence and history clients are separate from short-task measurements.
- Divide summed model-reported completion tokens by summed episode wall seconds. Mean per-worker throughput is that rate divided by width. Verified results per minute use the same denominator. Count queue time, overlapping work and stragglers once per episode. Exclude inter-episode checks and cooldowns. No sampling-based confidence interval or quality-equivalence claim.

For short-task results run `python3 -B tools/coop_summary.py /path/to/scores.jsonl` on each local file. Keep raw traces and run-specific output outside Git. Use an isolated check of the exact target keys in addition to the aggregate summary.

## Shared document versus independent histories

We froze disjoint assignments for the context screen. Each agent looked up a different record and included a private number in its reply. Next it had to preserve the record while changing only the private number. Synthetic seed 6912. One trial per width, shared then independent then bypass, with cooldowns outside the timer. Priming cost and the small acknowledgment are included in shared wall time. The bypass arm uses the same rendered messages as the shared arm, with caching disabled on both turns. It deliberately repeats more work than normal caching. This is an upper-bound comparison of avoidable prefill on this fixture. The independent pages have different contents, so their cold reads serve a separate purpose.

| Agents | Shared including prime | Independent | Shared correction wave | Independent correction wave | Median first content on shared correction | Shared correction team tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4.879 s | 9.002 s | 0.204 s | 0.287 s | 162 ms | 157.25 |
| 4 | 5.246 s | 18.334 s | 0.365 s | 0.473 s | 306 ms | 175.19 |
| 8 | 6.025 s | 36.986 s | 0.704 s | 0.863 s | 602 ms | 181.70 |

The shared page contained 31,887 tokens at priming. Branches reused at least 31,872 tokens and both sets of corrections reused at least 31,920 tokens. Each correction was only 16 generated tokens. The reported rate includes queueing and prompt processing for that wave. The fastest aggregate rate and fastest individual reaction occurred at different widths. Keep dynamic worker details at the end of a stable authorized prefix. Never substitute another worker's private history.

| Agents | Matched cache bypass | Reuse including prime | Speedup over bypass | Exact answers across all three conditions |
|---:|---:|---:|---:|---:|
| 2 | 17.045 s | 4.879 s | 3.49× | 12/12 |
| 4 | 34.301 s | 5.246 s | 6.54× | 24/24 |
| 8 | 69.134 s | 6.025 s | 11.48× | 48/48 |

All 84 scored answers matched. The three priming acknowledgments were correct and excluded from accuracy. We checked corresponding shared and forced-bypass prompt and answer hashes. No foreign worker markers appeared. Independent first reads had zero reuse. These ratios compare identical shared work against deliberately disabling all reuse, including reuse for corrections. They do not estimate a speedup over the default caching policy or on distinct histories. At eight clients the first shared read took 4.48 s, then lookups took 0.84 s and corrections 0.70 s. On independent pages those waves took 36.12 s and 0.86 s.

## Limits and decision

Thirteen separate server trials ran with the same 310 W power cap. Sampled peaks were 63°C core, 75°C hotspot and 90°C on the hottest memory chip. The smallest observed free GPU memory was 1,048 MiB. One continuation sample showed a software thermal flag in LACT while the hottest chip was 76°C and both NVIDIA thermal indicators were inactive. No temperature stop or GPU error occurred.

The duplicate reduction is useful for structured retrieval. The tree case failed and model-visible communication did not consistently beat synchronized delivery. There is no basis here for changing the serving defaults or starting team-reward training. The 32K results do not establish a repeatable coordination benefit at 4×256K or 8×128K. Those conditional extensions were held. Next isolate the tree prompt and completion budget, then compare normal cache behavior with explicit priming on unseen documents before spending time on longer histories.
