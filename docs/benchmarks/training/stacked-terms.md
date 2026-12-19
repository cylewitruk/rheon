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
