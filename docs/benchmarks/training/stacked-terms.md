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
