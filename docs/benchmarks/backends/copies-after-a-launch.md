# Copies after a launch

**What was measured.** How Metal's `CopyRows` copies rows of whole words right after a launch in the same batch: by blits, each a
step of its own that ends the launches' encoder (`blits`, kept), or by a kernel in that encoder (`kernels`). The cases are
[`bench/copies.toml`](../../../bench/copies.toml) and `bench/copies-decode.toml` as it was at
[`ae13f29`](https://github.com/cylewitruk/rheon/blob/ae13f29/bench/copies-decode.toml), with the whole op's arms:

- **Moves:** `Backend::move_rows` of a buffer's rows of 1,024 bytes (a latent of 512 `bf16`) into another, as a growing cache moves.
- **Join:** 512 rows of 8,192 bytes (4,096 `bf16`) of two buffers beside each other, a copy for each row of each (1,024 copies), as a
  draft's join copies.
- Each right after a small launch they don't read, and alone, where both arms blit (a control).
- **Ranked decode:** one row of GLM-5's latent attention layer at GLM-5.3-Flash's sizes, made-up `bf16` weights, `topk` 2,048 in blocks
  of 4, by shared parts and by the backend's one op (which copies by its own kernel either way, an A/A control); its caches in segments
  of 4,096 rows with the step's rows apart, or in one memory with the step's rows right behind.

Measured on an Apple M4 Pro (48 GB), at `49a09f2` with the change that added this record, before it kept blits and without its fix
to the whole op's ranking: `kernels` as it was, copying by a kernel right after a launch, and `blits` the same with that choice
removed, kernel copies' bounded views kept; arithmetic profiles native and replay. Six paired blocks a pair, arms alternating, 20
warm-up and 50 timed samples a block, the GPU kept awake and 1 GiB of freed memory kept, with controls that let the GPU sleep.
Ratio: the time of `kernels` over that of `blits`, its estimate and 95% interval. Every engine gave the same bytes: the checker asks
the copies' every byte from their inputs, and the decode's every byte from the engine checked first.

| Case | After a launch | Alone (control) |
| ---- | ---- | ---- |
| Move, 4,096 rows (4.2 MB) | 1.13 (0.88 to 1.44) | 1.08 (0.95 to 1.23) |
| Move, 16,384 rows (16.8 MB) | 1.31 (1.25 to 1.36) | 0.96 (0.85 to 1.08) |
| Move, 65,536 rows (67 MB) | 1.34 (1.33 to 1.34) | 1.00 (0.99 to 1.01) |
| Move, 128,000 rows (131 MB) | 1.36 (1.36 to 1.37) | 1.00 (1.00 to 1.00) |
| Join, 512 rows (1,024 copies) | 3.89 (3.60 to 4.20) | 0.98 (0.90 to 1.07) |

| Ranked decode by parts | Native | Replay |
| ---- | ---- | ---- |
| Segments, history 32,768 | 1.19 (1.18 to 1.20) | 1.06 (1.02 to 1.11) |
| Segments, history 128,000 | 1.13 (1.13 to 1.13) | 1.15 (1.15 to 1.16) |
| One memory, history 32,768 | 1.12 (1.03 to 1.21) | 1.03 (1.01 to 1.05) |
| One memory, history 128,000 | 1.01 (1.00 to 1.01) | 1.02 (1.00 to 1.04) |

- **Blits are kept:** after a launch every estimate with the GPU kept awake favours them, by a third on moves of 16 MB and more and
  almost four times on the join; the smallest move and the ranked decode in one memory at 128,000 are within noise.
- **The controls agree:** alone, both arms blit and come out at about 1.00; the whole op's decode, which copies by its own kernel in
  both builds, came out at 1.00 to 1.02.
- **Noise:** the A/A pairs' upper ends reached 1.28 (kernels against kernels, a move of 4,096 rows alone), so the smallest move's
  ratio isn't conclusive.
- **Not measured:** a join whose copies read the launch before them, as a draft's join does; DeepSeek-V4.1's grouped copies; other
  GPUs.

Raw results: `copies-r1`.
