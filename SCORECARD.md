# Lane134 scorecard

December 26–27, 2026 · One ASUS Turbo RTX 3090 · 275 W · PCIe 4.0 ×16 · Ryzen 9 9950X · DDR5

[Rebuild and replay](LANE134.md) · [Download aggregate CSV](scorecard.csv) · [Trial notes and failed controls](LONG-CONTEXT.md)

## Completed long-context trials

Cold wall includes initial generation for the group. Warm rates include first text and exclude cold fill and cooldowns. Each worker generated 190 tokens over four warm requests. The worker column averages individual request rates pooled per worker. Aggregate divides all output tokens by the sum of group wall times. First text is the median request latency to the first nonempty content chunk in each phase.

| Profile | Trial | Agents × budget | Cold wall (s) | Cold first text (s) | Worker tok/s | Aggregate tok/s | Warm first text (ms) | Long exact | Short |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `solo256` | SOLO146 | 1 × 262,144 | 39.50 | 39.37 | 252.74 | **249.80** | 56.53 | 5/5 | 3/3 |
| `solo512` | SOLO147 | 1 × 524,288 | 120.82 | 120.70 | 235.46 | **230.52** | 69.28 | 5/5 | 3/3 |
| `solo1m` | LABEL149 | 1 × 1,048,576 | 387.50 | 387.32 | 176.95 | **171.83** | 90.19 | 5/5 | 3/3 |
| `solo2m` | SOLO152 | 1 × 2,097,152 | 1,207.23 | 1,207.09 | 166.16 | **156.97** | 140.01 | 5/5 | 3/3 |
| `solo3m` | SOLO153B | 1 × 3,145,728 | 2,954.59 | 2,954.26 | 105.86 | **96.95** | 216.45 | 5/5 | 3/3 |
| `pair1m` | PAIR150 | 2 × 1,048,576 | 760.46 | 574.93 | 115.15 | **219.19** | 142.01 | 10/10 | 6/6 |
| `quad512` | QUAD151 | 4 × 524,288 | 489.12 | 305.29 | 77.31 | **299.45** | 220.5 | 20/20 | 11/12 |
| `four` | FOUR145 | 4 × 262,144 | 162.49 | 102.00 | 91.29 | **357.63** | 183.24 | 20/20 | 11/12 |
| `eight` | CACHE134 | 8 × 131,072 | 137.58 | 77.99 | 54.25 | **428.91** | 318.02 | 40/40 | 24/24 |

All nine completed profiles passed exact long recall, correction and edits. FOUR145 and QUAD151 each failed one short Python syntax check. The short checks cover JSON, an AST edit and function structure. No generated code was executed. SOLO148 failed the numbered 1M edit and stopped early. LABEL149 used revised instructions and the same strict grader. SOLO153 stopped at planning. SOLO153B used fewer draft slots. [Original results](LONG-CONTEXT.md#original-numbered-instruction)

## Warm aggregate output by task (tok/s)

| Profile | Recall | Correction | New edit | Repeated edit |
|---|---:|---:|---:|---:|
| `solo256` | 178.84 | 149.88 | 267.09 | 354.19 |
| `solo512` | 168.87 | 114.19 | 257.95 | 361.01 |
| `solo1m` | 110.43 | 91.91 | 198.32 | 263.66 |
| `solo2m` | 118.0 | 70.97 | 180.42 | 257.89 |
| `solo3m` | 55.89 | 52.32 | 110.42 | 165.58 |
| `pair1m` | 161.86 | 140.5 | 223.61 | 308.38 |
| `quad512` | 232.24 | 197.11 | 306.76 | 398.98 |
| `four` | 269.15 | 219.12 | 371.49 | 501.95 |
| `eight` | 376.82 | 271.24 | 423.87 | 575.8 |

## Sampled resources

Minima are remaining capacity on the whole machine. Temperatures are observed peaks in °C. Sampling can miss short excursions.

| Profile | Free VRAM (MiB) | Available RAM (MiB) | Core | Hotspot | Hottest memory chip |
|---|---:|---:|---:|---:|---:|
| `solo256` | 1579 | 35921 | 61.0 | 74.0 | 66 |
| `solo512` | 1495 | 33558 | 66.0 | 78.0 | 76 |
| `solo1m` | 1343 | 28304 | 66.0 | 79.0 | 76 |
| `solo2m` | 903 | 17560 | 68.0 | 81.0 | 78 |
| `solo3m` | 349 | 8508 | 68.0 | 82.0 | 78 |
| `pair1m` | 903 | 16606 | 69.0 | 80.0 | 80 |
| `quad512` | 903 | 15375 | 69.0 | 81.0 | 80 |
| `four` | 1343 | 28436 | 69.0 | 80.0 | 80 |
| `eight` | 1033 | 28896 | 70.0 | 81.0 | 82 |

## How to interpret these numbers

The inputs are repetitive synthetic logs and the outputs are short. Only solo2m and solo3m exceed the model’s declared 1,048,576 positions per sequence. Treat those as extrapolation experiments. The 3M cold fill took about 49 minutes and left only 349 MiB of VRAM at the lowest sample. These tests do not establish general coding or long-document accuracy.

The [310 W short-prompt comparison](SWARM.md) used stock Seppia. It reached 1,117.12 tok/s with 43/48 checks at eight clients and 1,348.81 tok/s for four-client edits alone. [Tune28+](BENCHMARKS.md) covers earlier single-stream measurements. Keep these workloads separate.

Generated from [scorecard.csv](scorecard.csv) with `python3 tools/verify_lane.py --write`. The default command checks recipe fingerprints, counts, throughput arithmetic and this page. It cannot independently authenticate timings or regrade private responses.
