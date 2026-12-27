# Sizing attention backward blocks on Metal

With 4,096 cached tokens and 32 query rows, widening the window from 1,024 to 1,025 keys
used to force a second block. The [shared planner](../../../crates/rheon-gpu-backward/src/attention.rs)
now fits the extra dots in the space the split would have used for partial sums.
At 1,025 the workspace falls from 10,423,200 to 2,100,224 f32 cells and attention launches from ten to five.
For larger reads, groups of whole K/V heads can reuse the same space. Each head keeps its reduction order.

## Comparison

The baseline is the [shared-dot implementation](attention-backward-metal.md), rebuilt with a byte-identical
measurement binary. Both arms use `83ec9f6d953b` plus the prerequisite, Vulkan LoRA, K/V projection and
shared-dot patches (SHA-256 prefixes `4ec0b0157542`, `18e21c4d20c2`, `b0952b67a27d`, `d17515f23d40`).
The new arm adds `74b306530134`. Both used the same harness (`1ceec16b9052`) in release with
Rust 1.100.1 on an Apple M4 Max with 64 GiB running macOS 27.2.1.

One causal sequence ends at the last cached token, with 32 query heads, eight K/V heads and 128 channels
unless marked. BF16 activations, f32 gradients, wide weighting, no sink or score transforms. Inputs use the
same scaled hashed seeds as the baseline. Cache segments hold up to 4,096 rows. Freed allocations are
released unless marked retained (1 GiB). Two readings of at most 3% GPU utilization precede each case.

Wall time includes batch creation, workspace allocation, cache joins and waiting for completion.
Inputs, saved normalization and destinations are already resident. A traced check and an excluded pilot
precede ten paired blocks alternating which arm starts. Each block takes the median of seven calls if
both pilots took under 15 ms, three under 100 ms and one otherwise. Times are medians of block medians.
Speedups use geometric means of paired old/new ratios with 95% Student intervals in log space.
The practical threshold is a 5% time saving. All three gradients matched byte for byte before and after timing.

## Results

| Cached | Queries | Window | Baseline ms | New ms | Speedup (95% interval) | Attention launches, old / new |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 4,096 | 32 | 1,023 | 6.407 | 6.373 | 1.01× (1.00–1.01) | 5 / 5 |
| 4,096 | 32 | 1,024 | 6.171 | 6.085 | 1.01× (1.00–1.02) | 5 / 5 |
| 4,096 | 32 | 1,025 | 9.123 | 6.379 | 1.43× (1.42–1.44) | 10 / 5 |
| 4,096 | 32 | 1,026 | 8.947 | 6.255 | 1.43× (1.41–1.44) | 10 / 5 |
| 4,096 | 32 | 1,088 | 9.026 | 6.366 | 1.42× (1.41–1.43) | 10 / 5 |
| 4,096 | 31 | 1,025 | 6.300 | 6.238 | 1.02× (1.00–1.03) | 5 / 5 |
| 4,096 | 33 | 1,025 | 9.211 | 6.515 | 1.41× (1.40–1.42) | 10 / 5 |
| 4,096 | 32 | 2,048 | 15.366 | 11.338 | 1.35× (1.34–1.36) | 10 / 5 |
| 4,096 | 32 | 2,049 | 20.067 | 12.031 | 1.68× (1.66–1.69) | 15 / 5 |
| 4,096 | 32 | full | 42.028 | 21.997 | 1.92× (1.91–1.92) | 20 / 5 |
| 4,096 | 40 | 4,095 | 54.940 | 27.303 | 2.02× (2.00–2.03) | 25 / 5 |
| 4,096 | 40 | full | 52.348 | 31.980 | 1.64× (1.63–1.65) | 25 / 10 |
| 4,096 | 64 | 2,520 | 39.342 | 25.842 | 1.52× (1.51–1.53) | 25 / 5 |
| 4,096 | 64 | 2,521 | 47.211 | 28.434 | 1.66× (1.65–1.67) | 30 / 10 |
| 4,096 | 64 | full | 82.961 | 43.385 | 1.91× (1.90–1.93) | 40 / 10 |
| 4,096 | 65 | full | 99.033 | 56.353 | 1.75× (1.75–1.76) | 45 / 20 |
| 4,096 | 128 | full | 163.450 | 99.454 | 1.64× (1.64–1.65) | 80 / 30 |
| 4,096 | 64 | full (30/5 heads) | 79.687 | 49.555 | 1.60× (1.59–1.62) | 40 / 15 |
| 1,024 | 1,024 | full | 89.809 | 90.879 | 0.99× (0.99–1.00) | 160 / 160 |
| 1,054 | 1,054 | full | 99.886 | 98.783 | 1.01× (1.00–1.02) | 170 / 170 |
| 1,055 | 1,055 | full | 99.881 | 100.026 | 1.00× (0.99–1.00) | 175 / 175 |
| 1,100 | 1,100 | full | 109.067 | 109.349 | 1.00× (0.99–1.00) | 190 / 190 |
| 1,152 | 1,152 | full | 119.122 | 119.895 | 0.97× (0.90–1.03) | 210 / 180 |
| 1,200 | 1,200 | full | 132.497 | 130.462 | 1.02× (1.01–1.02) | 225 / 190 |
| 32,768 | 32 | full | 347.319 | 176.611 | 1.97× (1.95–1.98) | 20 / 5 |
| 4,096 | 4,096 | 128 | 97.762 | 97.247 | 1.00× (1.00–1.01) | 320 / 320 |
| 4,096 | 4,096 | 8 | 17.587 | 17.284 | 1.01× (1.01–1.02) | 320 / 320 |
| 4,096 | 32 | 1,024 (retained) | 5.951 | 5.922 | 1.00× (0.99–1.02) | 5 / 5 |
| 4,096 | 32 | 1,025 (retained) | 8.369 | 6.196 | 1.35× (1.34–1.36) | 10 / 5 |
| 4,096 | 32 | full (retained) | 41.514 | 21.367 | 1.93× (1.92–1.94) | 20 / 5 |
| 16,384 | 32 | full | 173.974 | 88.405 | 1.97× (1.95–1.98) | 20 / 5 |
| 32,768 | 32 | 128 | 9.734 | 8.808 | 1.10× (1.07–1.13) | 5 / 5 |
| 32,768 | 32 | 4,096 | 36.137 | 35.498 | 1.02× (1.00–1.04) | 5 / 5 |
| 32 | 1 | full | 0.735 | 0.733 | 1.01× (0.99–1.03) | 5 / 5 |
| 4,096 | 32 | 1,025 (f32) | 9.194 | 6.392 | 1.44× (1.43–1.45) | 10 / 5 |
| 4,096 | 32 | 1,025 (32/1 heads) | 8.115 | 6.441 | 1.26× (1.26–1.27) | 10 / 5 |

Widening the window from 1,024 to 1,025 keys increased median time by 4.8%, down from
47.8% on the baseline. At 2,049 keys, 32 rows now take one pass instead of three.
Retaining freed buffers preserves the benefit.

## Remaining boundaries

When partial sums remain, a smaller grid can outweigh a small reduction in passes.
An exploratory run (patch `911536c1ccd9`) saved one of 35 passes at 1,055 rows but took
104.91 ms against 100.00 ms. Saving two of 38 at 1,100 rows took 112.80 ms against 108.67 ms.
The planner now targets at least 10% fewer passes for these splits. This is a heuristic from Metal.
Removing the partial sums entirely can still win on a tie. Query-only gradients have no K/V
partial sums to reuse and keep the row-only budget.

Splits still cost time. With 40 queries, widening the window from 4,095 to 4,096 keys needs
a second head group and costs 17% more. With 64 queries the same transition at 2,520 to 2,521
keys costs 10%. Going from 64 to 65 rows at full visibility adds partial sums and takes
30% longer. All three upper endpoints still beat the baseline.

The 32,768-token results cover the final 32 rows. Both sliding windows there and both
4,096-query windows keep the original schedule. Timing differences on those controls cannot
be attributed to block sizing. The 1,152-row result is inconclusive. One new-arm sample
took 159.5 ms and is included in the interval. Peak process RSS includes setup and verification and stayed
within 1.8 MiB of the baseline.
[Metal LoRA updates](metal-lora-step.md) measure whole steps separately. CUDA and Vulkan performance remain unmeasured here.

Raw paired-block SHA-256 prefixes are `1a5b8a324fe04d` for the comparison and
`1e320e4c541fb3` for the exploratory run.
