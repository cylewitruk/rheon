# Qwen4's picks on the shared pieces

**What was measured.** Qwen4's picks on Metal after they moved from a kernel sequence of their own (`PickBlocks`) onto pieces
that DeepSeek-V4.1 shares (`RectifiedScores`, `PickBest`, `ExpandBlocks`, put together by `rheon-mixers`' `pick_places`): the
new time over the old, for the same made-up keys, the picks checked. The scan benchmark's harness (`bench/scan.toml`), built as
two executables from the code before the move (`7467d47`) and after.

The 95% interval of 6 blocks of 100 samples each, 12 or 24 where 6 left it across the 5% bar; an interval wholly above `1/0.95`
would have been a slowdown, to fix before landing. An Apple silicon host, its chip not noted; it came with
[#74](https://github.com/cylewitruk/rheon/pull/74) (`2b21384`).

| Index | Calls | New time over old |
| ---- | ---- | ---- |
| The checkpoint's, 4 heads of 128 | Decode, and batches of four, that rank by counting (2,051 and 3,071 places) | 0.82 to 0.89 |
| | The same from 3,075 to 131,072 places, contiguous and grown keys | The same; the largest upper end 1.050 (one row at 32,768 places, grown keys) |
| | Below the budget (2,047) | The same |
| The dense default's, 16 heads of 256 | One row | The same, or 0.83 by counting |
| | Four rows | 0.44 to 0.66 |
| Which wasn't noted | Prompts of 64 rows | 0.29 to 0.61 |
| | A decoded row beside other sequences | The same, or 0.91 beside four rows at 8,000 |

- **A first build was slower,** 10 to 20% decoding past the budget, from scanning a row's ids for `UNPICKED` with one thread,
  and 4% counting at 768 places, from placing each kept id by counting those before it. Scanning with the row's threads and
  placing by a SIMD prefix sum removed both.
- A host with more GPU cores measured alike the build before its scores were grouped by 64 rows.
- **The bytes are the same:** on the CPU and the GPU of two hosts, the mixer's picks for six indexes, ties, NaN and both zeros,
  and Qwen4's logits, as recorded from the code before the move (`crates/rheon-backend-metal/tests/fixtures/recorded`). So are
  GLM-5's, whose pooled index keys moved onto `PoolGated` in the same change: its made-up model's logits in both profiles, `f32`
  and `bf16`, dense and 4-bit, and each fixture layer's output and kept state. The GPU's bytes are held only on the kind of GPU
  they were recorded on, as another kind's `exp` rounds otherwise.

The cutoff between counting and a threshold moved since, for calls of up to 16 rows ([the
index](../../rheon-arch-deepseek4/benchmarks/index-on-metal.md#forms)).
