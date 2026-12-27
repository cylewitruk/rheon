# Metal LoRA updates with long full attention

These measurements predate [segmented training steps](https://github.com/cylewitruk/rheon/pull/613)
and the backward fixes for forward-dependent arithmetic. The [segmented
comparison](metal-segmented-attention.md) retests full attention through 32K.

At 16,384 tokens, the [narrow-head reduction](metal-narrow-attention.md) delivered 0.78×
the throughput of the original implementation. Giving each block more independent query
reductions raised that to 2.08×. Both timed pairs favored the larger blocks.

## End-to-end training

Each row compares a candidate with a fresh run of the original build before dot sharing.
Times are seconds per complete update in pair order. Each ratio is original time divided by
candidate time. The summary is the geometric mean of the two ratios. Rates use the mean update
time. Peak process RSS includes setup and verification. It is separate from the workspace sizes below.

| Full context and candidate | Original s | Candidate s | Paired speedups | Summary | Supervised tokens/s | Peak RSS MiB, original / candidate |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 16K · prior budget | 28.20 / 27.20 | 35.82 / 34.85 | 0.79× / 0.78× | 0.78× | 591 → 464 | 2,427 / 2,750 |
| 16K · scaled budget | 27.49 / 28.54 | 13.39 / 13.58 | 2.05× / 2.10× | 2.08× | 585 → 1,215 | 2,429 / 2,483 |
| 8K · scaled budget | 7.75 / 7.93 | 3.60 / 3.61 | 2.15× / 2.20× | 2.17× | 1,045 → 2,270 | 970 / 996 |
| 4K · scaled budget | 2.12 / 2.20 | 1.08 / 1.06 | 1.97× / 2.07× | 2.02× | 1,894 → 3,830 | 457 / 460 |

One Apple M4 Max with 64 GiB, macOS 27.2.1, Rust 1.100.1 in release. The
[four-layer synthetic model](metal-lora-step.md#workload-and-controls) has eight query heads,
two K/V heads and 32 channels per head. All 29 products train rank-16 adapters with f32 Adam.
One sequence occupies one chunk, with every token supervised and a causal window equal to
the sequence length. The timer covers `Trainer::update` through synchronization, including input
upload, forward, loss, backward and Adam. No checkpoint I/O, tracing or verification is timed.

Each length started after two GPU readings at or below 3% utilization. Each arm ran one untimed
trace, then one excluded warm-up on a fresh trainer and two timed updates, reversing arm order
for the second pair. Loss bits matched on each update. Adapter and Adam tensor hashes matched
after warm-up and after the final step. Each update traced 58 Adam launches. Two pairs give
directional evidence only. No 32K full-attention run or power measurement was made.

## Why the budget matters

With a fixed allowance of 2²⁰ cells per dot plane, doubling the span halves the number of
independent query reductions that fit. Each thread also has more keys to sum. At 16K, the
planner previously fit 23 rows for one K/V head at a time. The mean and dQ accounted for
about 85% of the time in a separate single-layer GPU profile. With 64 rows and both K/V heads,
backward launches per four-layer update fell from 28,520 to 5,120.

The following diagnostics use one 16K f32 attention backward call with the same head geometry.
The GPU timed each launch separately. Totals include all five passes. The second sweep reversed
the order. All dQ, dK and dV hashes matched. Times are seconds, with the mean and dQ columns
averaged over the two sweeps.

| Dot cells per plane | Rows × K/V heads | Launches | Total s, first / second | Mean pass s | dQ pass s | Scratch MiB |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1,048,576 | 23 × 1 | 7,130 | 8.20 / 8.26 | 2.73 | 4.28 | 15.5 |
| 2,097,152 | 39 × 1 | 4,210 | 5.36 / 5.39 | 1.61 | 2.56 | 23.5 |
| 4,194,304 | 32 × 2 | 2,560 | 3.58 / 3.65 | 0.61 | 1.88 | 40.0 |
| 8,388,608 | 64 × 2 | 1,280 | 2.42 / 2.43 | 0.31 | 0.99 | 72.0 |

For plain narrow-head reads requiring a score gradient, the planner now takes the larger of
the previous budget and 512 times the smaller of the query row count and key span, subject to
the dispatch limit. The 64-row limit remains. This trades more scratch for fewer passes
without storing a full attention matrix. Each sequence uses one workspace across its passes.
The measured build allocated a separate workspace for each layer. A later change shares one workspace across layers and updates on each GPU queue. The budget and arithmetic are the same. [Queue workspace measurements](metal-queue-workspace.md)

## Reproduction

The [earlier build chain](metal-narrow-attention.md#method) starts at `83ec9f6d953b`.
Original, prior and scaled executable SHA-256 prefixes are `178aaa5b4ec3`,
`d3ef85c3c5fa` and `5e2c1345a61f`. The measured planner
patch starts with `1180af17657e`. Raw paired blocks in table order start
with `4876d095dd74`, `773e005b3071`,
`2cf4cac2bb1e` and `6c328056913e`.
