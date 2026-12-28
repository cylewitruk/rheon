# Several outputs at once on the CPU

**What was measured.** The CPU backend now computes eight outputs of a matrix product at a time
([`arithmetic::dots`](../../design/backends.md#cpu-backend)). This record compares it with the previous build, which computed one
output at a time. Both builds add each output's terms in the same order, so the results are bitwise identical, except for NaN
payloads, which Rust doesn't specify.

**Setup.** An Apple M4 Pro (48 GB) on AC power, macOS 27.3, rustc 1.100.1, release builds. The new build and the previous one
(`a6a0504`) ran alternately. No other work ran on the machine, but a system update process used up to one of its 14 cores. The weights
are made up, activations are `bf16`, and products use `Stored` weights.

## One product

One input row through `Linear::matmul` on one thread, timed from recording the command until the host's wait returns. Each cell is
the range of the medians of three runs, in milliseconds. A run timed 60 calls, or 400 for the 512 × 512 matrices. The speedup
compares the middle of the three runs. The output bytes were identical in all six runs.

| Matrix, outputs × inputs | Before | After | Speedup |
| ---- | ----: | ----: | ----: |
| `f32`, 512 × 512 | 0.099 to 0.140 | 0.033 to 0.044 | 3.1× |
| `f32`, 2,048 × 4,096 | 4.09 to 4.19 | 0.76 to 0.78 | 5.4× |
| `f32`, 4,096 × 2,048 | 3.94 to 4.00 | 0.80 to 0.83 | 4.8× |
| 4 bits, groups of 64, 512 × 512 | 0.244 to 0.259 | 0.051 to 0.056 | 4.9× |
| 4 bits, 2,048 × 4,096 | 7.86 to 8.09 | 1.26 to 1.33 | 6.1× |
| 4 bits, 4,096 × 2,048 | 7.88 to 8.71 | 1.24 to 1.37 | 6.4× |
| 8 bits, 512 × 512 | 0.318 to 0.342 | 0.045 to 0.046 | 7.0× |
| 8 bits, 2,048 × 4,096 | 10.35 to 10.62 | 1.54 to 1.80 | 6.6× |
| 8 bits, 4,096 × 2,048 | 10.51 to 10.68 | 1.20 to 1.37 | 8.7× |

Matrices with 4 and 8 bits gain more because their values are now also unpacked byte by byte instead of through a bit stream.

## One layer's routed experts

The `routed-experts` benchmark in `bench`, run with `engine cpu`. At this revision a single row ran on one core, and eight rows on
several. Each row picks 8 of 16 experts. The experts are
4,096 × 2,048, 4-bit in groups of 64, and all loaded. The builds ran in six paired blocks, each with 12 timed calls after 3 warm-up
calls. Times are milliseconds per call. The ratio is the new time divided by the previous one, with its interval over the blocks. The
last column compares the previous build with itself, to show the noise.

| Rows | Before | After | Ratio | Noise |
| ---- | ----: | ----: | ---- | ---- |
| 1 | 182.5 | 33.9 | 0.186 (0.185 to 0.186) | 1.000 (0.996 to 1.003) |
| 8 | 393.1 | 75.0 | 0.191 (0.191 to 0.191) | 1.000 (0.999 to 1.000) |

The benchmark keeps three outputs per case. They are bitwise identical between the builds.

## Small shapes

The function alone on one core, including the allocation of its result. Each cell shows nanoseconds per call, before → after, as the
median of nine runs. Small calls cost 9 to 18 ns more. The new code is faster from about 8 rows of 64 values, or 4 rows of 128.

| Rows | 8 values | 64 values | 128 values | 1,024 values |
| ---- | ----: | ----: | ----: | ----: |
| 1 | 13 → 22 | 17 → 29 | 29 → 45 | 416 → 428 |
| 4 | 15 → 24 | 39 → 48 | 102 → 85 | 1,658 → 607 |
| 8 | 20 → 32 | 74 → 64 | 201 → 104 | 3,311 → 671 |
| 32 | 58 → 76 | 291 → 201 | 801 → 354 | 13,249 → 2,661 |

One step of a recurrent head (`delta_step`), whose state is a square matrix, is slower for small states and faster from a width of
about 64:

| Width | Before | After |
| ---- | ----: | ----: |
| 3 | 16 ns | 45 ns |
| 16 | 87 ns | 135 ns |
| 64 | 1,980 ns | 955 ns |
| 128 | 10,307 ns | 3,433 ns |

## Not measured

- Other processors, including x86-64 ([#447](https://github.com/cylewitruk/rheon/issues/447)).
- Attention, whose scores use the same function.
- A whole model's time per token.
