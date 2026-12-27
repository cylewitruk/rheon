# Long attention reads with narrow heads on Metal

These measurements predate [segmented training steps](https://github.com/cylewitruk/rheon/pull/613)
and the backward fixes for forward-dependent arithmetic. The [segmented
comparison](metal-segmented-attention.md) retests the combined changes.

At 8,192 tokens, a full LoRA update fell from 14,241.2 to 6,202.7 ms.
Median throughput rose from 575 to 1,321 supervised tokens/s. Across paired updates, the new
build delivered 2.27× the throughput of the previous build and 1.17× that of the build before dot sharing.

The [16K follow-up](metal-long-attention.md) measures where the fixed dot budget slows the
same reductions and tests sizing the workspace with the context.

## What changed

Long reads leave few query rows in each block. At 8,192 tokens, a separate diagnostic run
on the previous build spent 0.88 s on the mean and 2.21 s on dQ out of 3.44 s for one
attention backward. This was one f32 causal read with eight query heads, two K/V heads and
32 channels. Each launch was timed separately, so these GPU times only locate the bottleneck.

For a block spanning at least 1,024 keys, with key width at most 32 and no score transforms,
each dQ thread now accumulates one channel. The mean and dQ loops process eight consecutive keys
at a time, adding terms to one accumulator in source order. They reuse the shared dots and
the same scratch. The tradeoff is up to eight times as many weight evaluations in dQ.
CUDA divides in double precision. Hardware timings are still needed for CUDA and Vulkan.

## Complete updates

The [four-layer synthetic model](metal-lora-step.md#workload-and-controls) trains rank-16 adapters
on 29 products with f32 Adam. The main layout has eight query heads and two K/V heads of width 32.
The wide control has two query heads and one K/V head of width 128. One update supervises one full sequence,
including when processed in chunks. Columns give median milliseconds per update and paired
throughput ratios with 95% intervals. Blocks is the previous build with shared dots and row
and head grouping. New adds the specialized mean and query reductions.

| Full causal tokens | Before dots ms | Blocks ms | New ms | New vs blocks | New vs before dots | New tokens/s |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,048 | 633.0 | 493.7 | 381.8 | 1.29× (1.28–1.30) | 1.66× (1.64–1.68) | 5,364 |
| 4,096 | 2,162.2 | 2,346.9 | 1,287.3 | 1.81× (1.80–1.83) | 1.67× (1.64–1.69) | 3,182 |
| 8,192 | 7,345.6 | 14,241.2 | 6,202.7 | 2.27× (2.19–2.34) | 1.17× (1.11–1.22) | 1,321 |

| Control | Blocks ms | New ms | New vs blocks | New tokens/s |
| ---- | ---- | ---- | ---- | ---- |
| 8,192 · window 1,024 | 1,810.7 | 1,324.8 | 1.37× (1.36–1.37) | 6,184 |
| 8,192 · window 128 | 1,015.6 | 1,016.9 | 1.00× (0.99–1.01) | 8,056 |
| 32,768 · window 128 | 4,100.2 | 4,097.5 | 1.00× (1.00–1.01) | 7,997 |
| 4,096 · full · chunks of 64 | 3,217.3 | 2,255.1 | 1.43× (1.42–1.44) | 1,816 |
| 4,096 · full · 128 channels | 1,386.9 | 1,402.0 | 0.99× (0.97–1.00) | 2,921 |
| 4,096 · window 128 · 128 channels | 408.9 | 409.8 | 1.00× (0.99–1.00) | 9,996 |

The 1,024-token window reaches the new path. The 128-token windows and 128-channel heads
exercise the general path. Chunked full reads use the new path once a block spans enough keys.

## Timing ranges and process memory

Each entry gives the minimum and maximum milliseconds per update, followed by peak process RSS
in MiB. RSS includes setup and verification. The old build ran only for the full narrow-head comparisons.

| Tokens · read | Before dots ms / MiB | Blocks ms / MiB | New ms / MiB |
| ---- | ---- | ---- | ---- |
| 2,048 · full | 626.9–643.6 / 277.1 | 490.3–494.0 / 239.5 | 380.5–383.0 / 239.3 |
| 4,096 · full | 2,111.5–2,189.2 / 445.1 | 2,343.7–2,368.7 / 484.3 | 1,286.0–1,328.3 / 489.2 |
| 8,192 · full | 7,138.4–7,473.9 / 971.2 | 14,226.2–14,288.9 / 1,161.0 | 6,194.0–6,717.2 / 1,071.5 |
| 8,192 · window 1,024 | — | 1,807.5–1,821.7 / 725.4 | 1,320.3–1,340.1 / 736.0 |
| 8,192 · window 128 | — | 1,010.0–1,024.3 / 723.7 | 1,010.6–1,020.8 / 724.8 |
| 32,768 · window 128 | — | 4,093.4–4,114.6 / 2,741.4 | 4,082.9–4,115.5 / 2,741.4 |
| 4,096 · chunks of 64 | — | 3,204.9–3,273.9 / 249.0 | 2,245.4–2,289.6 / 249.2 |
| 4,096 · full · 128 channels | — | 1,374.0–1,401.4 / 477.8 | 1,385.1–1,440.0 / 489.0 |
| 4,096 · window 128 · 128 channels | — | 407.4–413.0 / 410.1 | 409.2–414.1 / 410.2 |

## Method

Apple M4 Max, 64 GiB, macOS 27.2.1, Rust 1.100.1 in release. The
[earlier builds](metal-lora-step.md#workload-and-controls) start at `83ec9f6d953b`.
Before dots and Blocks reuse the exact executables from that comparison. The new executable
adds the query reduction change (measurement patch SHA-256 prefix `1cbf03c63c3d`).
All builds were timed again. The 32-channel executable hashes in table order start with
`178aaa5b4ec3`, `b8eb88ae5e6b` and `d3ef85c3c5fa`. The 128-channel pair starts with
`20ea927d9464` and `ed1833c90d33`.

Each case began after two GPU utilization readings at or below 3%. Separate resident processes
ran an untimed trace, then a fresh trainer ran one excluded warm-up and six measured updates.
All six orders ran once for three builds. Two-build controls alternated order three times each.
The timer covers `Trainer::update` through synchronization, including input upload, forward,
loss, backward and Adam. Setup, tracing, verification and checkpoint I/O are excluded. Power was not sampled.
Ratios are geometric means of paired times at the same update number. Intervals use a
two-sided Student t interval on log ratios. A 5% time change is the practical threshold.

Loss bits matched at every step. All adapter and optimizer tensor hashes matched after warm-up
and after the last update. Blocks and New used the same number of attention backward launches, including
2,560 at 4K and 8,440 at 8K full attention. All traces recorded 58 Adam launches.
Raw sample SHA-256 prefixes for full reads, controls and wide heads are
`9f0c4a8a088657`, `d8ad4539aeaaab` and `95eb0edccc546b`.
