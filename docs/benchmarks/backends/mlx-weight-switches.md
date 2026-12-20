# When MLX rounds a product's weights

**What was measured.** From how many rows MLX's quantized products use weights rounded to the product's type first
(`WeightArithmetic::Rounded`) instead of as stored (`Stored`), by kind of product. MLX 0.32.4 on an Apple M4 Max (64 GB), random
tables, groups of 64, `bf16` activations. A product's weights count as rounded, or stored, when at least 99.7% of its values equal
exact sums with those weights; with the other weights, 50 to 67% do. These were MLX's own runs: no revision of rheon ran. The table
came into the design with [#2](https://github.com/cylewitruk/rheon/pull/2) (`3f561b1`).

GLM-5's replays could be given limits from this table (product limits, optional: no ordinary replay set them) that chose their
weights by a prompt chunk's rows, until they were retired: replays now use stored weights everywhere ([numbers](../../design/numbers.md#arithmetic)).

| Product | Weights are rounded from | Measured on |
| ---- | ---- | ---- |
| Forward, both widths ≤ 2048 | 13 rows | two per-head shapes, 4-bit |
| Forward, both ≤ 4096, one > 2048 | 15 rows | eight shapes at 4 bits, three at 8 |
| Forward, a width > 4096 | 13 rows | seven shapes, 4-bit |
| Transposed | 4 rows | six shapes and two per-head at 4 bits, one at 8 |
| Gathered, one row a pick, sorted | 4 picks per stacked expert | stacks of 4 and 8, 4-bit |
| Gathered, one row a pick, unsorted | never, up to 64 picks | the same |
| Gathered, several rows an expert | the forward rows above | the same |

- Forward products were compared on their first 512 outputs. "Unsorted" means that the call said so; the picks were the same, in
  order. MLX's code also asks for 16 sorted picks in all; the stacks measured can't tell that limit from the other.
- MLX splits some forward products of many rows along their inputs, and adds calls of 2 to 12 rows in another order than one row. Each
  changes under 0.1% of values; the weights stay the same.
- One exception to the table: transposed calls under 4 rows with at least 1,024 inputs match neither kind of weight as a single sum.
  MLX adds them in 8 parts up to 8,192 inputs and in 32 above, rounding each part to `bf16`; how it adds the parts depends on the
  shape. GLM-5 had no such product.
- Not measured: other chips, other group sizes, real weights.
