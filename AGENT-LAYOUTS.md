# Sharing one Qwen4 server across longer agent sessions

December 26, 2026 · One 24 GiB RTX 3090 Founders Edition at 310 W

We wanted to see how many agents could **keep their context between turns** on one GPU. We used the [same 20 GiB host cache and text-only model](FOUR-CLIENTS.md) for two more tests. The server held one model and generated one answer at a time. Clients kept their own transcripts. We sent at most four requests to the server at once and queued the others in the client. No Discord traffic or external tools were involved.

## Eight clients with 128K each

**40/40 exact replies, including 32/32 follow-ups with a warm prefix.** Each initial prompt contained 130,558 tokens, or 1,044,464 across eight histories. First text from a cold load took a median 18.67 seconds. All eight new edits finished in 4.28 seconds.

| Task | Total output | Group time | Combined tok/s | Median first text | Last first text |
|---|---:|---:|---:|---:|---:|
| Look up cached values | 192 | 1.518 s | 126.47 | 0.801 s | 1.455 s |
| Correct a value | 192 | 3.680 s | 52.17 | 1.780 s | 3.379 s |
| New Python tuple + mock arguments | 568 | 4.285 s | 132.56 | 2.060 s | 3.932 s |
| Repeat that edit | 568 | 2.017 s | 281.65 | 1.035 s | 1.901 s |
| **Four groups** | **1,520** | **11.500 s** | **132.18** | | |

Each client produced 190 tokens over those four groups, or **16.52 tok/s each over the same group clock**. The table below instead measures each client's own wait until the answer finished. Quicker positions in the queue yield higher numbers.

| Client tok/s | A | B | C | D | E | F | G | H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cached | 40.87 | 105.46 | 31.14 | 58.29 | 25.09 | 21.05 | 17.99 | 15.81 |
| Correction | 17.15 | 24.99 | 12.99 | 47.70 | 10.42 | 8.67 | 7.45 | 6.52 |
| New edit | 125.78 | 32.82 | 64.86 | 43.93 | 26.36 | 22.02 | 18.88 | 16.57 |
| Repeat | 243.73 | 89.71 | 68.52 | 134.73 | 55.39 | 46.50 | 39.89 | 35.22 |
| **Pooled** | **66.85** | **45.86** | **40.01** | **62.13** | **26.26** | **21.95** | **18.82** | **16.53** |

A through D entered the client pool first each round. Their internal order varied. E through H followed as slots opened. Worker H finished last in every group. This is a reason to rotate admission order when several agents become ready together. It also makes assigning a single speed to every agent misleading.

Peak observed temperatures were 61°C core, 73°C hotspot and 88°C hottest memory chip. Minimum reported free VRAM was 480 MiB. The same model was still loaded from the four-client trial, including its earlier allocations.

## Two 256K clients plus four 128K clients

**30/30 exact replies, 24/24 warm follow-ups.** A and B started with 261,647 tokens each. C through F started with 130,558 each. The initial histories totaled 1,045,526 input tokens. This gives two workers room for longer documents while the other four can handle narrower tasks.

| Task | Total output | Group time | Combined tok/s | Median first text | Last first text |
|---|---:|---:|---:|---:|---:|
| Look up cached values | 144 | 1.395 s | 103.23 | 0.825 s | 1.323 s |
| Correct a value | 144 | 3.423 s | 42.07 | 1.992 s | 3.122 s |
| New Python tuple + mock arguments | 426 | 3.848 s | 110.70 | 1.771 s | 3.489 s |
| Repeat that edit | 426 | 1.677 s | 254.09 | 0.963 s | 1.553 s |
| **Four groups** | **1,140** | **10.343 s** | **110.22** | | |

Each client contributed **18.37 tok/s** on the common group clock. The individual rates below include the wait only until that client's own reply finished.

| Client tok/s | A (256K) | B (256K) | C (128K) | D (128K) | E (128K) | F (128K) |
|---|---:|---:|---:|---:|---:|---:|
| Cached | 23.52 | 32.63 | 55.35 | 92.89 | 19.98 | 17.21 |
| Correction | 29.12 | 14.87 | 11.66 | 9.57 | 8.09 | 7.01 |
| New edit | 36.85 | 25.44 | 129.97 | 67.16 | 21.40 | 18.45 |
| Repeat | 97.81 | 185.88 | 74.01 | 59.85 | 49.60 | 42.36 |
| **Pooled** | **42.25** | **34.41** | **47.52** | **37.92** | **21.31** | **18.37** |

Peak temperatures were 63°C core, 74°C hotspot and 92°C hottest memory chip. Free VRAM dipped to 480 MiB. Both layouts displaced older state as the shared pool filled. No tested return, correction or edit needed a full rebuild.

**Which layout to try?** Eight 128K clients delivered the most combined output on this mix, 132.18 tok/s. Six mixed clients gave each client more output per second over the common clock and finished the group of new edits sooner, with two longer windows available. Neither test measures eight independent generation streams. Keep the full transcript for recovery if a future cache entry is evicted.

## How to read and reproduce these numbers

Each client has one request per group. Its rate is its output count divided by the time from **group start** through completion, including both client and server queues. Pooled client rates use the sum of that client's durations. Group throughput uses all completions divided by wall time. The four-group total excludes initial loads and pauses between groups. Do not sum the per-request rates. The four-client trial used the time of individual submission, with a 50 ms stagger for two groups.

We ran [the four-client test](FOUR-CLIENTS.md), then eight clients, then the mixed six on the same held server. The history namespace changed each time. Unrelated prior entries could be evicted. The client assigned individual context budgets on top of one 262,144-token server limit. With a four-request cap, later clients waited outside the engine. Increasing the server queue alone would still leave one active sequence.

To reconstruct the inputs, use the [offline generator](tools/four_clients.py) with `--layout eight` for A–H or `--layout mixed` for A–F. Run `python3 tools/test_four_clients.py` for the fixture checks. The examples below print hashes and a local request body respectively. Both run locally without contacting a model.

```bash
python3 tools/four_clients.py A edit --layout mixed
python3 tools/four_clients.py H correct --layout eight --body
```

1. Use the [same engine settings](FOUR-CLIENTS.md#reconstruct-the-workload) and no other traffic. For each layout send one cold `read` per client in alphabetical order, one at a time. Each request contains a full transcript, with records near 3%, 50% and 97% depth. Use a new client identity for each history.
2. For each of `read`, `correct`, `edit`, `edit` in that order, start a group timer, enqueue all clients alphabetically and use four HTTP workers. Start the next queued client as a worker finishes. Wait for every response before the next group. Cooldowns and calibration fall outside the group times. Seeds start at 8110 for A and increase by one per client.
3. Count visible output through the streaming API and record completion tokens, time to first text, total time, reused tokens and finish status. Compare the unmodified response bytes to the expected answer. Never run the Python or mock JSON.

These are one-pass measurements with repetitive input and short greedy answers. Task counts, order and inherited cache state differ. They establish retrieval and format behavior on this workload only. They cannot establish the maximum number of agents, the accuracy of long coding sessions, or the speed of simultaneous GPU generation.
