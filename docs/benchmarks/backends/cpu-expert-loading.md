# Loading experts on the CPU

**What was measured.** A layer of experts on the CPU backend, with two ways of loading them. Before, a command first decoded each
matrix of an expert to `f32` on one core, or copied it if it was affine, and then computed the products. Now the products read the
expert's record where it is, and each thread decodes only the rows it needs ([design](../../design/backends.md#cpu-backend)). The
results are bitwise identical.

**Setup.** An Apple M4 Pro (48 GB, 14 cores) on AC power, macOS 27.3.1, rustc 1.100.1, release builds. The previous build is
`b426506a`. The builds ran alternately, three times each, on an otherwise idle machine. A layer has 8 experts, all in memory, and every
row picks all 8. The weights are made up and activations are `bf16`. Affine weights have groups of 64 with `bf16` scales, and products
use `Stored` weights.

## Large experts

Experts of 4,096 × 2,048. Milliseconds per layer: the middle of the three runs, each the median of 6 calls. Every run
was within 6% of the middle one.

| Weights | 1 row | 2 rows | 8 rows | 32 rows |
| ---- | ----: | ----: | ----: | ----: |
| 4-bit affine | 6.6 → 5.1 | 11.2 → 7.6 | 35.0 → 24.0 | 126 → 88 |
| 8-bit affine | 8.5 → 5.5 | 13.3 → 8.0 | 39.5 → 24.3 | 138 → 88 |
| `bf16` | 28.0 → 5.0 | 31.0 → 7.1 | 50.1 → 19.8 | 119 → 72 |
| `f32` | 31.4 → 5.7 | 34.8 → 7.6 | 53.7 → 20.2 | 123 → 73 |
| FP8, a scale per 128 × 128 block | 260 → 23.3 | 275 → 23.6 | 376 → 29.1 | 756 → 86 |
| FP8, a scale per 32 values, inputs rounded | 255 → 13.3 | 257 → 14.7 | 276 → 30.3 | 354 → 99 |
| FP4, a scale per 32 values, inputs rounded | 229 → 12.8 | 230 → 14.3 | 251 → 29.4 | 328 → 98 |

Three changes contribute, which weren't measured apart in these runs:

- **Decoding on every core,** a few rows at a time, instead of the whole matrix on one core. It matters most with few rows.
- **Faster decoding of small floats.** Decoding one FP8 matrix of 2,048 × 4,096 took 9 ms on one core before.
- **Rows of inputs that use the same expert share the decoded rows.** Affine weights are unpacked once for up to 16 rows of inputs.
  Before, they were unpacked again for each.

## Small and short experts

Experts of 512 × 256 took between 0.15 and 1.0 times as long as before. No case was slower.

Experts of 4,096 × 64 have two matrices with only 64 outputs, which are hard to divide between cores. They took between 0.6 and 1.0
times as long, except for 2 rows with affine weights. These are **slower**: 1.28 → 1.47 ms with 4 bits, and 1.28 → 1.45 ms with 8 bits.
FP8 and FP4 weights weren't part of these runs.

## How the sizes were chosen

- **Rows of inputs that share decoded rows:** at most 16. With 32 rows and large experts, 16 took 6 to 26% less time than 8. With small
  experts it took up to 6% more.
- **Multiplications per tile:** 2^19, by giving a tile fewer than 64 outputs when rows of inputs share it. With always 64 outputs,
  experts of 4,096 × 64 with `bf16` weights and 32 rows were slower than before (7.2 → 8.9 ms). 2^20 and 2^21 were slower than 2^19 for
  the same experts with 8 rows, and at most 5% faster for the others.

## Not measured

- Other processors, including x86-64.
- A whole model's time per token.
- Products with affine matrices outside experts. Their rows of inputs share the unpacked rows too.
- Backward passes, and experts with palettes or escapes. Backward passes and escaped matrices still decode whole matrices on one core.
- Memory bandwidth and power use.
