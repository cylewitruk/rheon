# Metal LoRA updates with segmented training

An Apple M4 Max with 64 GiB and macOS 27.2.1 ran the
[four-layer synthetic Llama](metal-lora-step.md#workload-and-controls) with Rust
1.100.1 in release.
The model uses eight query heads, two K/V heads and 32 channels per head.
Adapting all 29 products uses rank-16 terms, f32 activations, gradients and Adam.
One sequence supervises every token and uses a causal window as long as the
sequence. The benchmark uses the existing windowed attention source with the
same fixture wiring in all three builds.

All arms use the same [segmented training steps](https://github.com/cylewitruk/rheon/pull/613)
and forward-dependent gradient arithmetic. The original arm uses the shared GPU
backward kernels. The scaled arm adds projection elision, shared attention dots
and scaled blocks. The queue arm is an experimental comparison that adds a persistent workspace
to the scaled arm.

The scaled arm delivered 1.78–2.01× the original throughput in the four
full-attention shapes and 5.15× in the 64-row control. The scratch increment's
paired ratios span 0.993–1.003× across the five shapes.

## Complete updates

Each arm ran one excluded warm-up and two timed updates in a persistent worker.
The second block reversed the order of the first. Time covers a synchronized
`Trainer::update` including forward, loss, backward and Adam. Times below show
the median and range of two observations. A throughput ratio shows the
geometric mean of the paired time ratios followed by both observations.

| Tokens / chunk rows | Original s | Scaled s | Experimental queue s | Original → scaled throughput | Original → queue throughput | Scaled → queue throughput |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 4,096 / 4,096 | 1.835 (1.830–1.839) | 1.032 (1.032–1.033) | 1.032 (1.032–1.032) | 1.777× (1.783×, 1.771×) | 1.778× (1.782×, 1.773×) | 1.000× (1.000×, 1.001×) |
| 4,096 / 64 | 10.014 (10.007–10.020) | 1.943 (1.930–1.956) | 1.947 (1.925–1.968) | 5.154× (5.191×, 5.117×) | 5.145× (5.206×, 5.084×) | 0.998× (1.003×, 0.993×) |
| 8,192 / 8,192 | 6.654 (6.654–6.654) | 3.455 (3.452–3.458) | 3.459 (3.458–3.461) | 1.926× (1.924×, 1.928×) | 1.923× (1.924×, 1.922×) | 0.999× (1.000×, 0.997×) |
| 16,384 / 16,384 | 25.605 (25.605–25.605) | 12.852 (12.846–12.857) | 12.860 (12.859–12.862) | 1.992× (1.993×, 1.991×) | 1.991× (1.991×, 1.991×) | 0.999× (0.999×, 1.000×) |
| 32,768 / 32,768 | 100.669 (100.357–100.980) | 50.200 (50.054–50.346) | 50.264 (50.071–50.458) | 2.005× (2.006×, 2.005×) | 2.003× (2.001×, 2.004×) | 0.999× (0.998×, 1.000×) |

## Peak and retained memory

Separate processes each ran two complete updates. The diagnostic sampled Metal
allocated bytes at buffer allocations and used Darwin process accounting for
lifetime physical footprint and peak RSS. The footprint after update two is an
immediate checkpoint. The last column gives peak RSS from the uninstrumented
timing workers. Each cell lists original / scaled / queue. All memory is in MiB.

| Tokens / chunk rows | Peak physical footprint | Sampled peak Metal allocation | Diagnostic peak RSS | Footprint just after update two | Timing-worker peak RSS |
| ---- | ---- | ---- | ---- | ---- | ---- |
| 4,096 / 4,096 | 518.8 / 549.8 / 549.5 | 310.9 / 324.8 / 324.8 | 227.5 / 229.1 / 228.8 | 209.1 / 226.6 / 244.3 | 227.1 / 230.7 / 230.5 |
| 4,096 / 64 | 335.1 / 358.5 / 361.1 | 118.0 / 125.8 / 126.7 | 151.5 / 151.0 / 152.6 | 229.3 / 249.4 / 259.4 | 146.5 / 148.4 / 148.4 |
| 8,192 / 8,192 | 899.6 / 914.8 / 905.7 | 637.8 / 665.6 / 665.6 | 451.7 / 458.8 / 458.7 | 213.8 / 293.1 / 291.0 | 451.7 / 536.0 / 456.3 |
| 16,384 / 16,384 | 1,741.2 / 1,773.8 / 1,819.8 | 1,393.5 / 1,449.2 / 1,449.2 | 1,119.9 / 1,133.9 / 1,134.1 | 395.7 / 673.9 / 655.0 | 1,120.3 / 1,134.0 / 1,133.6 |
| 32,768 / 32,768 | 3,980.5 / 3,926.5 / 4,053.4 | 3,313.0 / 3,424.3 / 3,424.3 | 3,442.8 / 3,356.4 / 3,465.7 | 1,649.1 / 1,837.3 / 1,772.6 | 3,474.8 / 3,465.3 / 3,467.8 |

The workspace requests below count allocator calls on update one and update two.
The retained workspace is the queue's largest request. The 64-row control
reaches a larger request later in the backward, growing from 8.00 to 8.75 MiB.
Every shape uses the retained workspace throughout its second update.

| Tokens / chunk rows | Original allocations, first / second | Scaled allocations, first / second | Queue allocations, first / second | Queue retained MiB |
| ---- | ---- | ---- | ---- | ---- |
| 4,096 / 4,096 | 4 / 4 | 4 / 4 | 1 / 0 | 18.00 |
| 4,096 / 64 | 256 / 256 | 256 / 256 | 2 / 0 | 8.75 |
| 8,192 / 8,192 | 4 / 4 | 4 / 4 | 1 / 0 | 36.00 |
| 16,384 / 16,384 | 4 / 4 | 4 / 4 | 1 / 0 | 72.00 |
| 32,768 / 32,768 | 4 / 4 | 4 / 4 | 1 / 0 | 144.00 |

The full-length runs put attention in batches 12, 14, 16 and 18. The 64-row
control also places another batch between every pair of attention batches.
The trainer can have one segment running and the next recording. Therefore
only one temporary attention workspace needs to be live at a time even in the
scaled arm. The queue retains its workspace between backward segments, through
Adam and into subsequent forwards. The earlier unsegmented measurement grouped
all four temporaries in one batch.

The sampled Metal allocation peak is equal between scaled and queue at all
four full lengths. At 32K immediately after update two their Metal allocations
are 16.9 and 160.9 MiB, reflecting the persistent 144 MiB workspace. The
Darwin lifetime peaks are 3,926.5 and 4,053.4 MiB. The diagnostic had reached
both peaks by the completion of update two, before its final state check and
teardown. It records checkpoints and lifetime highs, with no breakdown by
phase or by allocation. Metal resource size, process footprint and resident
size are different counters for this unified-memory system.

## Arithmetic and launches

Loss bits matched on every update. Adapter and Adam tensor hashes matched after
both diagnostic updates, across the timed warm-up and first measured update,
and after the final measured update. The scaled and queue traces have the same
per-batch launch maps, including 58 Adam launches per update.

The earlier unsegmented run used three committed batches per full update and
129 for the 64-row control. Forward-dependent RMS backward now uses the
forward reduction to recover the inverse, adding eight `rms_flat` calls per
full update and 512 in the control. The segmented run also has eight and 512
more `rms_single_row` calls respectively. The old and new loss bits match for
the first two updates at every shape. The adapter and Adam hashes differ
across those two revisions. The equality above compares the three arms of
this revision.

| Tokens / chunk rows | Committed batches per update | Attention backward batches per update | Attention backward launches, original / scaled / queue |
| ---- | ---- | ---- | ---- |
| 4,096 / 4,096 | 19 | 4 | 16 / 1,280 / 1,280 |
| 4,096 / 64 | 1153 | 256 | 1,024 / 1,860 / 1,860 |
| 8,192 / 8,192 | 19 | 4 | 16 / 2,560 / 2,560 |
| 16,384 / 16,384 | 19 | 4 | 16 / 5,120 / 5,120 |
| 32,768 / 32,768 | 19 | 4 | 16 / 10,240 / 10,240 |

## Reproduction

The original source starts from main `4e5b1bddffab` with shared GPU backward.
The scaled and queue builds also include Vulkan training on the
forward qualification stack at `70102dceea0b`.
Shared GPU backward starts with SHA-256 `3a51d67eb515`.
Vulkan training starts with SHA-256 `eb7e4a45a4e7`.
Scaled planner starts with SHA-256 `c6a08e42b931`.
Persistent workspace starts with SHA-256 `c7d0c08c3666`.
The timing workers start with `99f7d8679a06` / `dda2ea5124f9` / `97c4cb969773` in table order.
The paired blocks start with `d33339a9f435` and the diagnostic
summary with `ee1f484939f2`.
