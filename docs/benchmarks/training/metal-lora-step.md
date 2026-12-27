# End-to-end LoRA updates on Metal

These measurements predate [segmented training steps](https://github.com/cylewitruk/rheon/pull/613)
and the backward fixes for forward-dependent arithmetic. The [segmented
comparison](metal-segmented-attention.md) starts with the same backward approach.

At 8,192 tokens, the same attention-backward changes doubled LoRA throughput with a 1,024-token window but cut it almost in half with full attention. At 32,768 tokens with a 128-token window, throughput rose from 1,442 to 7,987 tokens/s (5.54×). These runs use 32-channel heads.

The [follow-up measurements](metal-narrow-attention.md) isolate the query reductions and retest the full-attention cases.

## Workload and controls

The [stacked LoRA fixture](stacked-terms.md) supplies the synthetic model, weights and token pattern.
Four dense layers have width 256, feed width 768 and a vocabulary of 512. All 29 products train
rank-16 LoRA terms, scale 2, with rounded addition, stacked A projections and retained intermediates.
Weights, activations, terms, gradients and Adam moments are f32. Cross-entropy supervises every token.
Adam uses rate 0.001, betas 0.9 and 0.999 and epsilon 10⁻⁸.

The main model has eight query and two K/V heads of width 32. A second layout has two query heads
and one K/V head of width 128. This changes both head count and K/V projection size. A benchmark-only
decoder description wires the existing `Window` source into the Llama-style spec. A window as long
as the sequence gives full causal attention. The production Llama loader is unchanged.

All arms start at `83ec9f6d953b` with the same GPU backward, Vulkan LoRA and K/V projection
patches (SHA-256 prefixes `4ec0b0157542`, `18e21c4d20c2`, `b0952b67a27d`).

- **Before** recomputes attention dots in each gradient tile.
- **Dots** adds [dot sharing and intermediate key spans](attention-backward-metal.md) (`d17515f23d40`).
- **Blocks** also adds [row and head grouping](attention-block-sizing-metal.md) (`1b68fe6ba533`).

## Results

Each row is one complete update of one sequence unless marked. Chunking splits the sequence inside
the update, with one optimizer step after all chunks. The same tokens are used across builds.
Comparisons are within rows. Changing chunk length can change gradient rounding.

| Supervised tokens · attention | Before ms | Dots ms | Blocks ms | Before → blocks tok/s | Both changes (95% interval) | Block sizing alone (95% interval) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2 × 256 · full | 136.9 | 87.0 | 86.3 | 3,739 → 5,932 | 1.59× (1.57–1.60) | 1.01× (1.00–1.01) |
| 1,024 · full | 259.0 | 182.9 | 182.5 | 3,953 → 5,611 | 1.42× (1.41–1.43) | 1.00× (1.00–1.01) |
| 2,048 · full | 638.5 | 494.5 | 492.6 | 3,207 → 4,157 | 1.30× (1.28–1.31) | 1.00× (1.00–1.01) |
| 4,096 · full | 2,136.7 | 2,353.2 | 2,346.2 | 1,917 → 1,746 | 0.91× (0.87–0.94) | 1.00× (0.99–1.01) |
| 8,192 · full | 7,361.8 | 15,601.5 | 14,401.7 | 1,113 → 569 | 0.51× (0.51–0.52) | 1.08× (1.08–1.09) |
| 4,096 · full · chunks of 64 | 11,357.9 | 3,234.6 | 3,183.9 | 361 → 1,286 | 3.57× (3.56–3.58) | 1.02× (1.01–1.02) |
| 4,096 · window 8 | 623.3 | 327.7 | 328.5 | 6,572 → 12,469 | 1.90× (1.84–1.96) | 1.00× (0.96–1.04) |
| 4,096 · window 128 | 656.7 | 506.1 | 518.2 | 6,237 → 7,905 | 1.28× (1.20–1.35) | 1.01× (0.93–1.08) |
| 8,192 · window 128 | 2,521.2 | 1,066.7 | 1,118.9 | 3,249 → 7,321 | 2.25× (2.07–2.44) | 0.98× (0.89–1.07) |
| 32,768 · window 128 | 22,718.9 | 4,102.6 | 4,102.5 | 1,442 → 7,987 | 5.54× (5.53–5.55) | 1.00× (1.00–1.00) |
| 8,192 · window 1,024 | 3,841.2 | 1,884.2 | 1,900.0 | 2,133 → 4,312 | 2.01× (1.88–2.14) | 1.00× (0.97–1.03) |
| 4,096 · full · 128 channels | 5,103.7 | 1,372.8 | 1,378.4 | 803 → 2,972 | 3.69× (3.62–3.75) | 0.99× (0.98–1.00) |
| 4,096 · window 128 · 128 channels | 585.6 | 413.0 | 411.5 | 6,994 → 9,954 | 1.41× (1.38–1.44) | 1.00× (0.97–1.03) |

At 4,096 tokens, full attention delivered 0.91× baseline throughput with 32-channel heads and 3.69× with 128-channel heads. A wider head has more eight-channel tiles that can share a dot product. The control also changes head count and K/V projection sizes, so it cannot assign the difference to head width alone.

At 8,192 tokens with full attention, sharing dots and skipping untouched keys increased the median update from 7.36 to 15.60 seconds. Rebalancing blocks recovered 8.5% in throughput against that implementation, bringing the median to 14.40 seconds. The backward attention trace has 16, 10,240 and 8,440 launches respectively. The trace establishes how much work was split across grids. It cannot separate launch overhead, parallelism and scratch traffic.

With a 128-token window at 32,768 tokens, both optimized builds issued 10,240 attention backward launches. The gain comes from the shared-dot and key-range changes together. Block sizing made no measurable difference.

At 4,096 tokens, 64-row chunks on the main model benefited substantially (3.57×). They still delivered 1,286 tokens/s versus 1,746 for one chunk on the final build. Chunk size changes the amount of planning and submission work, the memory footprint and the numerical reduction order.

## Timing ranges and dispatches

Minimum to maximum of the six timed updates. Counts are attention backward launches per update.

| Workload | Before ms | Dots ms | Blocks ms | Launches before / dots / blocks | Peak RSS MiB before / dots / blocks |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 2 × 256 · full | 136.7–137.2 | 86.5–87.3 | 85.8–87.1 | 32 / 160 / 160 | 78.6 / 79.5 / 79.2 |
| 1,024 · full | 258.2–261.3 | 182.4–183.1 | 182.0–182.9 | 16 / 320 / 320 | 135.8 / 138.8 / 140.2 |
| 2,048 · full | 632.4–644.0 | 492.4–496.4 | 491.1–495.0 | 16 / 640 / 640 | 233.4 / 239.4 / 239.6 |
| 4,096 · full | 2,025.4–2,253.4 | 2,351.3–2,358.1 | 2,343.8–2,387.0 | 16 / 2,560 / 2,560 | 446.2 / 483.3 / 472.5 |
| 8,192 · full | 7,292.9–7,432.5 | 15,561.1–15,684.1 | 14,377.5–14,420.8 | 16 / 10,240 / 8,440 | 970.0 / 1,078.2 / 1,061.4 |
| 4,096 · full · chunks of 64 | 11,336.1–11,373.5 | 3,228.9–3,240.7 | 3,171.4–3,186.6 | 1,024 / 1,920 / 1,860 | 237.6 / 237.0 / 248.2 |
| 4,096 · window 8 | 566.1–637.4 | 293.1–341.7 | 296.5–341.9 | 16 / 1,280 / 1,280 | 377.8 / 391.1 / 401.6 |
| 4,096 · window 128 | 638.7–711.2 | 504.3–562.5 | 503.2–537.3 | 16 / 1,280 / 1,280 | 377.8 / 390.9 / 401.6 |
| 8,192 · window 128 | 2,440.2–2,591.5 | 1,046.0–1,170.1 | 1,041.7–1,199.7 | 16 / 2,560 / 2,560 | 698.5 / 724.6 / 735.5 |
| 32,768 · window 128 | 22,663.3–22,781.5 | 4,092.0–4,111.4 | 4,099.1–4,108.0 | 16 / 10,240 / 10,240 | 2,622.6 / 2,741.1 / 2,740.7 |
| 8,192 · window 1,024 | 3,551.1–3,987.9 | 1,848.9–1,912.1 | 1,805.9–1,986.7 | 16 / 2,560 / 2,560 | 709.1 / 722.7 / 735.5 |
| 4,096 · full · 128 channels | 4,973.1–5,196.5 | 1,371.2–1,376.5 | 1,376.9–1,416.3 | 16 / 1,280 / 1,280 | 475.9 / 475.9 / 489.2 |
| 4,096 · window 128 · 128 channels | 578.5–591.0 | 407.3–425.1 | 409.0–430.4 | 16 / 1,280 / 1,280 | 397.0 / 411.8 / 411.6 |

## Measurement

One Apple M4 Max, 64 GiB, macOS 27.2.1, Rust 1.100.1 in release. Synthetic weights and tokens are
resident. Each timer starts before `Trainer::update` and includes planning, token and target upload,
forward, loss, backward, Adam and publication after host synchronization. No checkpoint I/O,
model construction, tracing or verification is timed. No power samples were taken.

Each case starts after two readings at or below 3% GPU utilization. Each build uses a separate process.
An untimed traced update verifies launches and the first loss and state. An ordinary trainer then runs
one excluded warm-up and six consecutive updates. All six build orders occur once. Each comparison
pairs the same update number and uses the geometric mean of time ratios, with a two-sided 95% Student
interval in log space. Times are medians. Throughput is supervised tokens divided by median time.
The practical threshold is a 5% time saving. Intervals are per comparison.

Loss bits match on every update. All adapter and Adam moment tensor hashes match after warm-up and
after the last step. Each traced update launches Adam 58 times. Non-attention launch counts agree.
Peak RSS includes setup and verification and is not a measure of Metal scratch alone.

The headline attention-only comparisons used different model dimensions, BF16 inputs and sometimes just
the final 32 queries. A 32,768-token training sequence here supervises all 32,768 rows.
These measurements do not establish throughput on a pretrained checkpoint, another backend or a different
training precision.

Raw paired blocks by SHA-256 prefix in run order are `fa8fbb558d319e`, `f708d6e6671687`, `0ed8f43f1e020b`, `eea3a9d105139c`.
