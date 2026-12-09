# Shared reads

On Metal a dense forward product of several rows runs MLX's `gemv` with each row as a batch of its own, so every row reads the whole
matrix again. This plan replaces it with rheon's own kernel, `gemv_rows`, built from the same template: each weight is read once for a
tile of rows, and every row keeps the lanes, loop, reductions and final cast that `gemv` gives it alone. The bytes are `gemv`'s; only
the time changes.

## Why: measured

**What was measured.** A prototype outside the engine (not in this repository; step 1 rebuilds its oracle in rheon's tests), on rheon
`48eacfe`'s assembled kernel source and real Qwen4-35B-A3B experts in `bf16` (revision `849378c8`): eight layers
spread over the model, eight experts each, rotated so that no sample reads the previous one's weights. One layer's experts as the
engine launches them: gate and up for each expert from its own rows, a barrier where the activation runs, then down, in one concurrent
encoder. Products ran rheon's own assembled `gemv<bfloat16_t, 4, 1, 1, 32, 4, 4>` source with rheon's compile options; the prototype's
`gemv_rows` kept that template's lanes, loop and sums with an accumulator per row, in tiles of up to 8 rows. Every output of every arm
was compared with `gemv`'s, each first filled with a byte of its own: equal for all 10,496 routed experts at 1, 2 and 16 rows.

**Columns:** the median GPU time of the command buffer over four processes (spread at most 1.6%), µs, for today's `gemv` and for
`gemv_rows`, on two Apple silicon hosts with 64 and 48 GB.

| Rows an expert | 64 GB: `gemv` | 64 GB: `gemv_rows` | 48 GB: `gemv` | 48 GB: `gemv_rows` |
| ----: | ----: | ----: | ----: | ----: |
| 1 | 108 | 108 | 204 | 202 |
| 2 | 109 | 108 | 203 | 203 |
| 4 | 120 | 109 | 221 | 205 |
| 8 | 174 | 113 | 329 | 208 |
| 16 | 321 | 133 | 543 | 255 |

- **Equal at one and two rows,** faster from four: 59% less time at 16 rows on the 64 GB host, 53% on the 48 GB one.
- **Tiles of 8** were the best tried: at 16 rows on the 48 GB host, tiles of 4, 8 and 16 took 304, 254 and 303 µs.
- **Fast math changes nothing here.** The same prototype kernels compiled with fast math and fast functions, against rheon's safe
  math and precise functions, alternating in each of two processes on the 48 GB host: `gemv`, shared plain and shared escaped
  reads took 0.998 to 1.003 times as long at 1 to 16 rows, and gave the same bytes, all 6,094,848 output values of each.
- Prompt chunks give experts many rows each (16 on average for a chunk of 512 with 8 of 256 experts picked), and dense layers all the
  chunk's rows. Not measured: the engine end to end (step 3).

## The kernel

- **A port of MLX's `GEMVKernel`** (its MIT notice kept, marked as modified), with an accumulator per row of a tile and the weights
  loaded once per tile. For each row it keeps: the template `Shape::launch` picks (`bm` and `bn` from the logical product,
  `Size::together`; `tm` from the physical outputs), each lane's columns and outputs, the input loop and its tail, the shuffle tree over
  the SIMD group's columns, the threadgroup sum across SIMD groups where there are several (`bn = 8`: in order, with scratch of its own
  for each row of the tile and a barrier that every thread reaches), the final cast, and rheon's patch to the output tail (one writer per
  output). Contraction as `gemv` is compiled.
- **Every template** `Shape::launch` picks for a forward product: `[bm, bn, sm, sn] ∈ {[1,1,8,4], [1,8,1,32], [4,1,1,32], [8,1,1,32]}`,
  `tm ∈ {1, 4}`, `tn = 4`, `f32` and `bf16` (the types Metal's products take); partial output tiles and partial row tiles.
- **Where.** Every forward dense product of three rows or more that runs `gemv` today on a stored matrix (stored by outputs): `dense_product`
  for experts' records and host matrices, and the residual's projection by outputs, which launches `gemv` itself. Products that sum in
  transposed order (`gemv_t`), biased ones, and a computed matrix's products (attention's, whose selector `backends.md` documents apart,
  one output included) keep their kernels. One and two rows keep `gemv`: per launch, on the shapes decoding runs, `gemv_rows` was up to
  2.5% slower there (an expert's gate at two rows, the output head at two), and `gemv` with a batch per row as fast as a shared read.
- **Tiles are a launch's, not arithmetic.** A tile of up to 8 rows shares each read; a row's bytes don't depend on its tile. The design's
  rule that the declared arithmetic picks a kernel holds: `backends.md`'s dense row becomes "Dense forward: `gemv_rows`, with the one-row
  `gemv` arithmetic its logical shape picks; rows may share a read of the weights. Dense transposed: `gemv_t`."
- **What it claims.** `ExactLinear<Dense>` and `ExactMoe` for `Dense`, as before, now shown against `gemv` itself on the same inputs.

## Order

| | What | Shows |
| ---- | ---- | ---- |
| 1 | `gemv_rows`, and `gemv` kept as a test oracle | For every template above and each type: 1 to 33 rows, outputs not a multiple of the tile, inputs with a tail, one output, a slice of a stacked matrix whose `together` differs from its outputs; bitwise equal to `gemv` with a batch per row, outputs filled with a byte of their own first. Through host matrices, gathered and picked experts' records, and the residual's projection. Run on both host classes |
| 2 | Dispatch: every forward dense product | Every model fixture on Metal gives the bytes it gave before (the `bf16` and `f32` made-up models of each family with Metal tests); then every `bf16` matrix of Qwen4's checkpoint as stored (each expert's `gate_up_proj` and `down_proj`), at 1, 2 and 16 rows, against `gemv`. Gate and up, the halves of `gate_up_proj` that dispatch takes, get the same template from `Shape::launch` as the whole (`[4,1,1,32]`, `tm = 4` for 512 and 1,024 outputs of 2,048 inputs), and an output's bytes don't depend on the others' |
| 3 | Measured | Below |

## Measuring

As the [measuring skill](../../.agents/skills/bench-protocol/SKILL.md) says, against the build before it, alternating, the same token
ids in every run.

- **Workloads.** Qwen4-35B-A3B in `bf16` through the ready-made engine: one host at its tuning (38 GiB on the 64 GB host, 24 GiB on the
  48 GB one), and two hosts with every expert preloaded; the 33-token prompt with 512 tokens and the 2,266-token prompt; and the 24 mixed
  prompts. A dense model where one runs on Metal from a checkpoint.
- **Reported.** Prompt tokens a second, decode ms a token over a fixed window, time to the first token cold, the rows each expert
  served per prompt chunk.
- **Deciding.** Paired runs against the control, as differences of elapsed time (this build's minus the control's): it stays if, on
  every workload, the upper bound of the difference's 95% interval is at most 1% of the control's time, beyond the drift between the
  control's runs, and prompts gain; an interval that crosses the 1% limit is inconclusive and is run again, and one wholly above it is a regression. Otherwise it stays only where it gains, by shape,
  and a workload held out from that choice confirms it.

## Measured

Qwen4-35B-A3B in `bf16` through the ready-made engine at each setup's tuning, its layer that guesses on, against the build before it
(control), alternating, the same ids in every pair. Decode: the 33-token prompt, 512 tokens, ms a token after the first eight rounds.
Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is this build's minus the control's, the mean over
pairs as a share of the control's median, with its 95% interval.

**Prompts**, with `gemv_rows` at every row count (the build before the cutoff below):

| Setup | Control | Difference |
| ---- | ----: | ----: |
| 48 GB host alone, 24 GiB, copies on two disks, file cache purged each run | 23.11 s | −12.5% (−13.6 to −11.5), 4 pairs |
| 64 GB host alone, 38 GiB | 13.98 s | −9.3% (−12.7 to −6.0), 4 pairs |
| Two hosts, every expert preloaded (33 and 31 GiB, split 52/48) | 6.19 s | −24.5% (−24.7 to −24.4), 4 pairs |

**Decode**, with `gemv` below three rows (this build), a discarded warm-up run of each build first:

| Setup | Control | Difference |
| ---- | ----: | ----: |
| 48 GB host alone, as above | 54.3 ms | +0.29% (−0.34 to +0.93), 16 pairs |
| Two hosts, as above | 21.3 ms | +0.12% (−0.37 to +0.61), 8 pairs |

- **Decode keeps `gemv` below three rows.** With `gemv_rows` at every row count, two hosts' decode was +0.73% (+0.43 to +1.04, 6
  pairs), wholly slower; the 48 GB host's +0.22% (−0.44 to +0.88, 18 pairs) and the 64 GB host's +0.37% (−0.40 to +1.15, 6 pairs, its
  file cache not purged). Decoding runs one or two rows a product (two with a guess to check).
- **Prompts with the cutoff,** where experts with one or two picks in a chunk run `gemv` again: on the 48 GB host, this build's prompt
  took 19.42 s against the control's 23.11, −16.0% (−16.3 to −15.6), 4 pairs after a warm-up run of each build (−12.5% before the
  cutoff, in other runs).
- **Not measured:** with the cutoff, the 64 GB host and two hosts' prompts and the 64 GB host's decode; the 24 mixed prompts; a dense
  model from a checkpoint.

## Not in this plan

- **Dense experts routed on the device:** [plan 39](39-escaped-experts.md), where every expert of a layer can be held on one host.
- **Tiled products of many rows** (`steel_gemm`) for prompts: another arithmetic, whose sums depend on the tile, under
  [numbers](../design/numbers.md); not decided here.
