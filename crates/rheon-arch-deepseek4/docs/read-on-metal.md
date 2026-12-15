# The read on Metal

**What was measured.** DeepSeek-V4.1's read alone: 64 query heads of 512 on one key-value head, keys and values the same rows, a
window of 128 rows and 512 entries picked at scattered places, in one softmax with a sink, `bf16`. The kind `picked-read` of
`bench/` (`bench/src/read.rs`); every result finite, and a sample of each call's rows and heads checked against the definition of its weighting in
`f64`, allowed a `bf16` step and `2^-16` of the head's largest value. *`Wide`* weighs picks as
rheon's other reads do, *`Blocks`* as the authors' kernel does, in blocks of 64 with weights rounded to `bf16`.

Each sample is elapsed time on the host, from the call to completion: the output's allocation, a cut cache's joining and the
scratch included. A case's number is the geometric mean of 6 blocks' ratios of medians of 50 samples. Calls are decode of 1 row
and of 4 sequences of a row, and prompts of 64 and 512 rows of one sequence. *Entries* is how many the sequence holds; *grown*
caches are in segments of 4,096 rows, others in one buffer.

One Apple silicon host; its chip wasn't noted, nor the revision: it came with [#80](https://github.com/cylewitruk/rheon/pull/80)
(`2c3cf4b`).

Its cases are in [`bench/read-wide.toml`](../../../bench/read-wide.toml) and
[`bench/read-blocks.toml`](../../../bench/read-blocks.toml), every engine keeping the GPU awake and 1 GiB of freed memory.

## `Wide`

Time of the forms chosen over the kernel that reads one source (leaves of 32 merged as a tree). In brackets, the chosen forms'
time.

| `Wide`, entries | 1 row | 4 sequences | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| 1,024 | 1.28 (0.40 ms) | 0.95 | 0.46 | 0.43 |
| 16,384 | 1.29 (0.40 ms) | 0.95 | 0.54 | 0.48 (29.8 ms) |
| 131,072 | 1.34 (0.40 ms) | 0.96 | 0.57 | 0.51 |
| 16,384, grown | 1.12 | – | 0.56 | – |
| 131,072, grown | 1.03 (4.5 ms) | – | 0.72 | – |

## `Blocks`

Time of the forms chosen over one threadgroup a head reading all its channels (*by head*).

| `Blocks`, entries | 1 row | 4 sequences | 64 rows | 512 rows |
| ---- | ---- | ---- | ---- | ---- |
| the window alone | 0.80 (0.21 ms) | 0.59 | 0.19 | 0.14 |
| 1,024 | 0.71 (0.39 ms) | 0.28 | 0.14 | 0.13 |
| 16,384 | 0.70 (0.39 ms) | 0.25 (0.61 ms) | 0.16 (4.0 ms) | 0.14 (28.3 ms) |
| 131,072 | 0.70 (0.39 ms) | 0.24 | 0.16 | 0.14 (30.0 ms) |

The window alone is one source, which `Wide` reads by the tree as before. Every interval is past a bound (0.95 or `1/0.95`) but
those of `Wide` for 4 sequences (0.92 to 0.98: faster, not known whether by enough) and of one row of grown 131,072 entries
(1.02 to 1.03: no difference worth anything).

## What the forms showed

- By head reads every key once a head: 2.0 to 3.6 times the tree's time, more if its channels are split. 8 heads together read
  each key once for them, and are 4 to 7 times faster than by head.
- A prompt's scores made once beat making them in each split from 8 rows of a sequence. Decode wants the call's rows split, not
  each sequence's.
- One decoded row read `Wide` is 1.3 times the tree's time: 8 threadgroups a row, 32 split.
- **How far `Blocks` is from its definition** at these sizes: about 2 · 10^-4 of its values are more than a `bf16` step from it,
  as a score added in another order rounds a weight the other way. With `Wide`'s weights, 0.12 of them are. The bench's bound,
  10^-3 of the sampled values, was frozen on draws of their own. One such value can be up to 2^8 steps off beside an output near zero, so the most
  steps isn't the measure.

## Launches, copies and scratch

A launch a sequence, two with scores once. The scores' scratch is `rows · heads · (slots + blocks + 2)` floats, 85 MB for 512
rows. A cache cut into segments is joined by a copy each call, once where keys and values are the same rows: 128 MB a sequence
at 131,072 entries, 4.4 ms of a decoded row.

**Not measured:** `Blocks` over grown caches; `Wide` over them for 4 sequences and 512 rows
([open](../../../docs/plans/37-deepseek-v41.md#not-yet-measured-or-shown)).
