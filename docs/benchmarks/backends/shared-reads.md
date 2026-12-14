# Shared reads: dense products of several rows

**What was measured.** Dense forward products of several rows on Metal, as [`gemv_rows`](../../design/backends.md#which-kernel)
does them (each weight read once for a tile of up to 8 rows) against MLX's `gemv` with each row a batch of its own, which reads
the matrix again for every row: first a layer's experts alone, then Qwen4-35B-A3B in `bf16` through the engine.

## Before building

A prototype outside the engine (not in this repository), on rheon `48eacfe`'s assembled kernel source and real Qwen4-35B-A3B
experts in `bf16` (revision `849378c8`): eight layers spread over the model, eight experts each, rotated so that no sample reads
the previous one's weights. One layer's experts as the engine launches them: gate and up for each expert from its own rows, a
barrier where the activation runs, then down, in one concurrent encoder. Products ran rheon's own assembled `gemv<bfloat16_t, 4,
1, 1, 32, 4, 4>` source with rheon's compile options; the prototype's `gemv_rows` kept that template's lanes, loop and sums with
an accumulator per row, in tiles of up to 8 rows. Every output of every arm was compared with `gemv`'s, each first filled with a
byte of its own: equal for all 10,496 routed experts at 1, 2 and 16 rows.

**Columns:** the median GPU time of the command buffer over four processes (spread at most 1.6%), µs, for `gemv` as it was and for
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
- Prompt chunks give experts many rows each (16 on average for a chunk of 512 with 8 of 256 experts picked), and dense layers all
  the chunk's rows.

Per launch, on the shapes decoding runs, `gemv_rows` was up to 2.5% slower at one and two rows (an expert's gate at two rows, the
output head at two), and `gemv` with a batch per row as fast as a shared read. So one and two rows keep `gemv` (the ignored test
`shared_reads_time_like_gemv_for_few_rows`).

## Through the engine

Qwen4-35B-A3B in `bf16` through the ready-made engine at each setup's tuning, its layer that guesses on, against the build before
it (control), alternating, the same ids in every pair. Decode: the 33-token prompt, 512 tokens, ms a token after the first eight
rounds. Prompt: the 2,266-token prompt after a one-token warm-up, seconds. A difference is this build's minus the control's, the
mean over pairs as a share of the control's median, with its 95% interval. The build is
[#68](https://github.com/cylewitruk/rheon/pull/68)'s.

**Prompts**, with `gemv_rows` at every row count (the build before `gemv` was kept below three rows):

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
  pairs), wholly slower; the 48 GB host's +0.22% (−0.44 to +0.88, 18 pairs) and the 64 GB host's +0.37% (−0.40 to +1.15, 6 pairs,
  its file cache not purged). Decoding runs one or two rows a product (two with a guess to check).
- **Prompts with the cutoff,** where experts with one or two picks in a chunk run `gemv` again: on the 48 GB host, this build's
  prompt took 19.42 s against the control's 23.11, −16.0% (−16.3 to −15.6), 4 pairs after a warm-up run of each build (−12.5%
  before the cutoff, in other runs).
- **Not measured:** with the cutoff, the 64 GB host and two hosts' prompts and the 64 GB host's decode; the 24 mixed prompts; a
  dense model from a checkpoint.

**The same bytes.** Every `bf16` matrix of Qwen4's checkpoint gave `gemv`'s bytes at 1, 2 and 16 rows, on both host classes (the
ignored test `shared_reads_give_gemvs_bytes_for_a_checkpoint`).
