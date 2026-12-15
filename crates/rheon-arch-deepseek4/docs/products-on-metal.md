# Products in blocks of floats on Metal

**What was measured.** Products with matrices of small floats, each alone at the sizes of DeepSeek-V4.1's checkpoint with
made-up weights: FP8 (E4M3 with an E8M0 scale a run of 32 of a row) and FP4 (E2M1, the same), the input rounded to FP8 in blocks
of 32. The kind `fp-product` of `bench/` (`bench/src/fp.rs`), `bf16` activations: which of two forms is faster, what MLX's
kernels take beside them, and the grouped output in one call against copies.

Each sample is elapsed time on the host, from the call to completion, the output's allocation, the packing and encoding
included. A case's number is the geometric mean of 6 blocks' ratios of medians of 100 samples. A form was chosen where the whole
95% interval was past `1/0.95`; an interval across the bound was run again with 24 blocks. Decode is one row and four
independent rows; prompts are 64 and 512.

One Apple silicon host; its chip wasn't noted, nor the revision: it came with [#77](https://github.com/cylewitruk/rheon/pull/77)
(`1f0c8e7`), timed on that change's tree before the fused form was removed. The packed form's kernels then checked the inputs'
codes for NaN too, which the final build doesn't; without that check prompts measured 1 to 2% faster.

Its cases are in [`bench/fp.toml`](../../../bench/fp.toml) and, for the grouped output,
[`bench/fp-grouped.toml`](../../../bench/fp-grouped.toml), every engine keeping the GPU awake and 1 GiB of freed memory. The fused
form and the scales carried in the operands are gone, so they compare what is left, by elapsed time: the packed form with MLX's,
and the grouped call with the copies. The GPU's time of a kernel alone takes the engines' `times` and `apart` words.

## The input packed first, or rounded as it is read

Time of the form that rounds each block of the input as it reads it (*fused*) over that of the form kept (*packed*): a pass that
packs the input into codes and scales, then a product that reads those. The 56 cases are the model's projections and, where the
sweep crossed their sizes, others (marked).

| Case `[out, in]`, weights | 1 row | 4 rows | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| `wq_a` 1280 × 5120, FP8 | 1.24 | 1.44 | 1.87 | 2.19 |
| `wkv` 512 × 5120, FP8 | 1.22 | 1.64 | 1.73 | 1.88 |
| `wq_b` 32768 × 1280, FP8 | 1.31 | 1.38 | 2.19 | 2.31 |
| the index's `wq_b` 4096 × 1280, FP8 | 1.20 * | 1.39 | 1.72 | 2.14 |
| `wo_b` 5120 × 8192, FP8 | 1.30 | 1.40 | 2.35 | 2.44 |
| shared expert 2304 × 5120, FP8 | 1.30 | 1.48 | 2.10 | 2.33 |
| another size, 5120 × 5120, FP8 | 1.28 | 1.41 | 2.19 | 2.41 |
| another size, 2304 × 2304, FP8 | 1.21 | 1.44 | 1.84 | 2.16 |
| shared expert 5120 × 2304, FP8 | 1.27 | 1.45 | 2.03 | 2.29 |
| n-grams' `wkv` 25600 × 6144, FP8 | 1.11 | 1.26 | 2.44 | 2.49 |
| expert 2304 × 5120, FP4 | 1.37 | 1.75 | 2.10 | 2.33 |
| another size, 5120 × 5120, FP4 | 1.35 | 1.68 | 2.20 | 2.42 |
| another size, 2304 × 2304, FP4 | 1.13 * | 1.60 | 1.81 | 2.18 |
| expert 5120 × 2304, FP4 | 1.32 | 1.64 | 2.05 | 2.30 |

\* Across the bar with 6 blocks; these are of 24 (1.15 to 1.25, and 1.09 to 1.18).

Packed was kept in every case, and the fused form removed.

## Beside it, never chosen

- **MLX's products** (0.32.4's `fp_qmv`, `fp_qmm_t`), after a rounding pass, took 0.64 to 0.99 of the packed form's time: 0.85
  to 0.99 for one row, 0.64 to 0.84 for four, 0.72 to 0.88 for 64 and 512. They add otherwise than the format (`fp_qmm_t`
  dequantizes the weights to `T` first; `fp_qmv` scales each lane's partial sums), so they stay a diagnostic. Four decoded rows
  are where they are furthest ahead.
- **The scales carried in the operands,** one chain a lane, took 0.95 to 1.06. It overflows where the format's arithmetic
  doesn't (the edge fixture), and was removed.
- **GPU time of the product kernel alone,** MLX's against the packed form's, a block of 50 samples: the same for decode of the
  larger matrices; for 64 rows about 0.79 (the n-grams' `wkv`: the packed form's 4.0 ms, MLX's 3.2).
- **Where the tiled form's time went there,** as first built: leaving out the staging of tiles (reading codes and scales,
  decoding, writing) took 78% of its time off, leaving out the products 42%. Reading each run's codes ahead then took 8% off; a
  tile stored by columns, contiguous runs a lane and tiles of 64 rows didn't help.
- **The decode form's first build,** tiles of the SIMD groups' matrices with 7 of 8 rows padding, was 4 to 6 times slower than
  the vector form.

## The grouped output

`wo_a`, 8 groups of 1024 × 4096 in FP8, from the interleaved heads to the interleaved outputs: one grouped call
(`GroupedLinear`) over each group's rows copied out, its product, and the products copied together.

| | 1 row | 4 rows | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| The grouped call's time over the copies' | 0.57 | 0.66 | 0.44 | 0.49 |

The model takes the grouped call.

## Launches, copies and scratch

| | Launches | Copies | Scratch |
| ---- | ---- | ---- | ---- |
| A plain product | One packs its input, one computes | None | `rows · (in + in / 32)` bytes |
| Experts' products of one shape | One packs a stage (gate and up together), and one a form that takes their rows, up to two | None | As above |
| The grouped call | One packs, and one a form | None | As above |
| The copies' way | A packing and a product a group: 16 for eight groups | `groups + 1` calls, a command a row of each | Each group's rows and products too: `rows · (in + out)` values a group |

## What the GPU computes

On the GPU of the first measurements, a SIMD group's 8 × 8 `float` multiply-add equals a chain of multiply-adds over `k` from
the accumulator, in order, bit for bit: 3.84 million values of three spreads; a tree, the reverse order and pairs miss. Tiles
are taken only on a GPU that a probe finds so ([which kernel](../../../docs/design/backends.md#which-kernel)).

**Not measured:** experts gathered as a route picks them, rows with repeated and distinct experts. Their sizes are timed here as
plain products, and their launches counted ([open](../../../docs/plans/37-deepseek-v41.md#not-yet-measured-or-shown)).
