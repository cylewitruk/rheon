# Qwen4's mixer and index on Metal

**What was measured.** Two parts of Qwen4 alone on Metal, at the open checkpoint's sizes with made-up weights: the mixer of its four
streams (`bench/mix.toml`) and the scan of its index, which scores pooled keys and picks each row's blocks (`bench/scan.toml`).
Elapsed is the whole call from the host, until it knows the result is there; GPU times come from diagnostic runs of their own, and a
launch's from runs with each launch in a command buffer of its own, so the launches' times needn't add up to a buffer's. Engines kept
the GPU awake and 1 GiB of freed memory. Results were checked against exact answers in `f64`; for the scan a swap is allowed only
between blocks within 10^-3 of the cut.

An Apple silicon laptop GPU of 40 cores, `bf16`. Revision `b1b8ddb`, a commit of
[#23](https://github.com/cylewitruk/rheon/pull/23)'s branch that isn't in `main`'s history, plus the change that added the
benchmark; the threshold's times came later in that branch.

## The mixer

Four streams of 2,048 at rank 256: its two large matrices are 8 MiB in `bf16`, `inject` 64 KiB. The median of 160 calls after 160,
6 blocks. Every result was within 0.0065 of the exact answer, relative to its largest value.

| Rows | Elapsed | GPU, one buffer | Norm | `down`, `inject` | `up`, gate, mean | Weights a GPU µs (low + up) |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 1 | 106.5 µs | 24.9 µs | 7.0 | 9.0 | 10.8 | 427 KB |
| 4 | 121.5 | 31.4 | 5.7 | 11.7 | 17.5 | |
| 9 | 163.5 | 68.5 | 5.4 | 28.7 | 34.4 | |
| 16 | 181.1 | 83.0 | 5.7 | 29.6 | 48.8 | |
| 512 | 2,377 | 2,220 | 28.6 | 921 | 1,280 | |

- With a different mixer each call, from 640 MiB (past the system cache), one row takes 27.8 µs on the GPU (`down` 12.0, `up` 11.8).
- Elapsed is the GPU's time plus about 80 µs of the host's: the call's buffers and recording, which recur per mixer, and committing
  and the wait, which a model's step pays once.
- Rows cost more as a tile's products grow: `up` reads its 4 MiB once per tile of 8 rows, so 512 rows read it 64 times (1.28 ms). Many
  rows may want tiled matrix products (`simdgroup` matrices), not measured against these. The backend's dense path wasn't timed as a
  baseline.
- The norm's 5.4 to 7 µs is four threadgroups' latency, not bandwidth.
- Since then, dense products of three rows or more [share their reads](../../../docs/design/backends.md#which-kernel); the mixer has kernels of
  its own and wasn't timed against them.

**Other forms,** checked byte for byte against each other and timed: three launches (the norm; `down` and `inject`; `up` with the
gate and the mean), two (each threadgroup of `down` norming its rows itself), and one (a threadgroup per tile of channels computing
all of the low-rank values itself, with no grid-wide barrier; a tile of every channel is one threadgroup per row). Three launches were
fastest in every case, so the others were removed: two launches took 1.10 to 1.42 times its time; one launch 1.37 to 9.5 times with a
threadgroup per tile of rows, 4.0 to 15 times with tiles of 64 channels.

## The scan

An index of 4 query heads, 128 wide, a budget of 2,048 rows in blocks of 4. The median of 100 calls after 100, 6 blocks; the
download of the checkpoint ran, throttled, during part of it. Every result as the exact scores choose, no swaps.

**Ranking by counting,** each block against up to 1,024 others, then merging:

| Rows seen | Rows | Elapsed | GPU | Scores | `rank_blocks` | `merge_blocks` | Picks placed |
| ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 2,048 (all) | 1 | 87.6 µs | 11.0 µs | | | | 11.0 |
| 2,052 | 1 | 180.6 | 74.2 | 7.7 | 35.3 | | 28.3 |
| 4,096 | 1 | 252.5 | 153.2 | 7.6 | 117.7 | | 28.5 |
| 32,768 | 1 | 285.3 | 173.3 | 14.6 | 117.9 | 14.2 | 28.1 |
| 131,072 | 1 | 344.3 | 230.3 | 40.4 | 133.5 | 29.6 | 28.0 |
| 1,048,576 | 1 | 1,272 | 1,113 | 282.4 | 633.9 | 146.0 | 28.4 |
| 1,048,576 | 4 | 4,160 | 3,965 | 1,063 | 2,548 | 579 | 112.6 |

- Past the budget, ranking is most of the scan: `rank_blocks` compares each block with up to 1,024 others (O(blocks · 1,024)), and
  merging takes `log2(blocks / 1,024)` passes. A selection by threshold (below) reads the scores a few times instead.
- Scoring 64 MiB of pooled keys at the longest takes 282 µs (about 240 GB/s of pooled keys, as the kernel names them; it reads a
  key once per row and head, from the cache after the first). In segments of 64 blocks, each twice the one before, a launch each:
  370 µs at the longest, 101 against 40 at 131,072. Then, `Rows` kept a segment per step, so serial decoding would have left one
  per completed block; now [rows grow in place](../../../docs/design/backends.md#what-every-backend-provides), and a sequence's keys are
  one memory.
- Rows of a check are ranked and placed one after another (4 rows, 4 times one); scoring them together isn't cheaper per row yet.
- A whole model at a context of 1,048,576 would pay about 11 ms a token for the scans of its 10 attention layers, as measured, with
  pooled keys in one segment or few.

**Ranking by a threshold** (a radix select over the scores' bits, then the ids above it), which replaced it past 768 blocks seen (since then, past
1,024 for a call of up to 16 rows).
GPU time of the scan, measured as above, all checked right; below 768 blocks its nine launches cost more than counting does:

| Context, rows | Counting | Threshold | As built, by blocks seen |
| ---- | ---- | ---- | ---- |
| 2,051, 1 | 75 µs | 145 µs | 76 µs |
| 4,096, 1 | 153 µs | 123 µs | 123 µs |
| 131,072, 1 | 230 µs | 159 µs | 159 µs |
| 131,072, 4 | 658 µs | 279 µs | 279 µs |
| 1,048,575, 1 | 1.11 ms | 0.48 ms | 0.48 ms |
| 1,048,575, 4 | 3.96 ms | 1.31 ms | 1.31 ms |

The 10 attention layers of a whole model then pay about 4.8 ms a token for their scans at a context of a million rows, in one segment.

The settings sweep contexts of 2,047, 2,051, 4,096, 32,768, 131,072 and 1,048,575 rows, after which a call's own rows come. The first
table names some by the rows seen with the first row (2,048, 2,052, 1,048,576), the second by the context.

A later change of how picks are found, and its times, has [a record of its own](picks-on-shared-pieces.md).
