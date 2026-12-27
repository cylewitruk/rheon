# LoRA's `A`s stacked, and `x · Aᵀ` kept for the backward

**What was measured.** One LoRA update of a made-up Llama on the CPU in three arms, the same model, terms and data: terms run one by
one (`LowRank`, the baseline); the terms of products that read the same rows (queries, keys and values; gate and up) run as one product
of their `A`s, nothing kept (`Stacked<LowRank>`); and the same with each `h = x · Aᵀ` kept by the forward for the backward. The loss is
the same in all three; that records and moments are too, bitwise, is tested on a smaller model over two updates
(`rheon-arch-llama/tests/train.rs`), as the timed runs drop theirs.

**The workload.** An update of two sequences of 256 rows each, of a made-up Llama of 4 layers, 256 values a row, 768 between, 8 query
heads and 2 of keys and values, 512 tokens, in `f32`, with a term of rank 16 on each of its 29 products, all trained, Adam. On the CPU of
an Apple silicon host (its chip wasn't noted), in release; no revision was noted, it came with
[#66](https://github.com/cylewitruk/rheon/pull/66).

- **Time:** nine rounds after one untimed update of each arm, each round every arm once, the first a round after the last's
  (`rheon-arch-llama/tests/stacked_measure.rs`).
- **Heap:** one update after a warming one, by a counting allocator, which the timing doesn't run under (`stacked_heap.rs`).
- **Low-rank operations:** of the untimed update, as the CPU counts them on the encoding thread.

| Arm | Median update | Fastest | Slowest | Peak heap above a warmed baseline | `x · Aᵀ` made whole, stacked calls (of `A`s), from `h`, in a backward | `h` kept and taken |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| Terms one by one (`LowRank`) | 1393.8 ms | 1388.4 ms | 1397.3 ms | 92.92 MiB | 100, 0 (0), 0, 58 | 0 |
| `Stacked<LowRank>`, nothing kept | 1394.7 ms | 1386.5 ms | 1396.9 ms | 93.24 MiB | 60, 16 (40), 40, 58 | 0 |
| `Stacked<LowRank>`, `h` kept | 1367.5 ms | 1360.6 ms | 1370.9 ms | 92.92 MiB | 20, 16 (40), 80, 18 | 40 |

- **Stacking alone changes nothing measurable on the CPU:** one product for a group's `A`s is the same work in one pass. What it saves in
  launches is a GPU's, and [not measured](https://github.com/cylewitruk/rheon/issues/328): only the CPU has the kernels.
- **Keeping `h` makes an update 1.9% faster** (the median, the arms' ranges apart) at the same peak, as each kept `h` stands for two `x ·
  Aᵀ`: the forward made again, and the backward's.

The [Metal update comparison](metal-lora-step.md) uses the stacked, kept form throughout and varies the attention backward implementation.

## Forward and backward as steps of their own

**What was measured.** The same three arms and workload, by the trainer of `4b20dbb`, which encoded a sequence's forward and backward into
one step, and by the one that replaced it, which submits the forward first and then the backward, freezing the cache rows it wrote (one
chunk a sequence). Runs of the two alternated, old, new, new, old, on an Apple M4 Max (64 GB) with other work on the host, in release, on
2026-12-25. The loss and the low-rank operations are the same in all. The times are from just before the new trainer stopped allocating
gradients of kept rows that a single chunk never uses; its heap is from after.

| Arm | One step: median update, two runs | Two steps: median update, two runs | One step: peak heap | Two steps: peak heap |
| ---- | ---- | ---- | ---- | ---- |
| Terms one by one (`LowRank`) | 532.5, 537.0 ms | 529.9, 532.3 ms | 97.15 MiB | 71.78 MiB |
| `Stacked<LowRank>`, nothing kept | 531.4, 535.5 ms | 529.9, 533.5 ms | 97.48 MiB | 71.78 MiB |
| `Stacked<LowRank>`, `h` kept | 503.8, 510.2 ms | 502.7, 506.1 ms | 97.15 MiB | 71.79 MiB |

The time is the same within what two runs of one trainer differ by. The peak falls by a quarter: the forward's step has ended before the
backward's scratch is allocated.

## A step in segments

**What was measured.** The same update's peak heap, of the arm with `h` kept, by the trainer of `2fe14ec`, which records a chunk's forward
and its backward as one batch each, and by the one that replaced it, on top of `2fe14ec`. That one cuts both into segments of a part (a
mixer or a feed), two in memory at once; keeps only what a backward reads; makes each part's input again from its streams; and adds
partials in the first one's memory. With the workload's 4 layers, and with 12. By the counting allocator (`stacked_heap.rs`), on an
Apple M4 Max (64 GB), in release, on 2026-12-26. *Kept* counts the row buffers (256 KiB each) that a chunk's forward gives its backward.
The arms between are the new trainer with one choice changed, for the measurement alone.

| Trainer | Kept, 4 and 12 layers | Peak heap, 4 layers | Peak heap, 12 layers |
| ---- | ---- | ---- | ---- |
| Before: one batch each way, all kept | 26, 74 | 71.79 MiB | 203.54 MiB |
| New, but one batch each way | 10, 26 | 69.27 MiB | 194.97 MiB |
| New, but all kept | 26, 74 | 27.57 MiB | 46.30 MiB |
| New, but inputs kept | 17, 49 | 25.81 MiB | 40.52 MiB |
| **New** | 10, 26 | 24.56 MiB | 35.24 MiB |
| New, but one segment at once | 10, 26 | 19.56 MiB | 30.24 MiB |
| New, but three at once | 10, 26 | 33.90 MiB | 44.57 MiB |
| New, but segments of two parts (the head with the last feed, in a backward) | 10, 26 | 38.85 MiB | 49.53 MiB |

A batch holds its scratch from when it is recorded until it has run, so with one batch every layer's was in memory together: most of the
peak, and it grew with the layers.

**The bytes are the same.** The loss, every gradient and the records after two Adam updates are those of `2fe14ec`, for the crate's
`plain_f32` Llama with every term trained and for its model with a shared declaration, each whole and in chunks of three rows.

**Time.** The same update, by the trainer of `83ec9f6` (as `2fe14ec`'s, but for a test) and by the new one, in runs that alternate, each of
nine rounds (`stacked_measure.rs`), on the same host and day. Other work held one or two cores throughout, so read differences of a
percent or two as such. Each number is a run's median.

| Layers, arm | Before | New |
| ---- | ---- | ---- |
| 4, `h` kept | 496.9, 505.9, 511.0, 510.2 ms | 507.7, 510.4, 528.8, 516.4 ms |
| 4, terms one by one | 523.0, 533.6, 544.7, 533.5 ms | 531.2, 537.4, 548.4, 544.0 ms |
| 12, `h` kept | 1526.2, 1523.0 ms | 1515.8, 1508.6 ms |
| 12, terms one by one | 1588.6, 1602.0 ms | 1588.5, 1593.8 ms |

With 4 layers the new trainer is 1 to 2% slower, by the medians and by the fastest rounds alike; with 12 it is as fast or a little faster.
**Not measured:** any GPU.
